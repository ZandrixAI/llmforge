"""Weights keep their checkpoint storage dtype (no float32 upcast).

Synthetic checkpoints only, no downloads: a tiny Granite MoE and a
tiny dense Llama saved as bf16/fp16/float32, loaded resident and
(for Granite) streamed, checking parameter dtypes, streaming byte
accounting at stored-dtype bytes, and budget validation against
the bf16 trunk size.
"""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _granite_config():
    return {
        "model_type": "granitemoe",
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "intermediate_size": 16,
        "num_attention_heads": 4,
        "rms_norm_eps": 1e-6,
        "vocab_size": 97,
        "logits_scaling": 6.0,
        "attention_multiplier": 0.015625,
        "embedding_multiplier": 12.0,
        "residual_multiplier": 0.22,
        "max_position_embeddings": 512,
        "num_key_value_heads": 2,
        "attention_bias": False,
        "rope_theta": 1500000.0,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "tie_word_embeddings": True,
    }


def _write_granite_checkpoint(tmp, dtype):
    import torch
    from safetensors.torch import save_file

    from llmforge.models.granitemoe import Model, ModelArgs

    torch.manual_seed(0)
    args = ModelArgs.from_dict(_granite_config())
    reference = Model(args).eval()
    weights = {k: v.clone() for k, v in reference.state_dict().items()}
    for layer in range(args.num_hidden_layers):
        prefix = f"model.layers.{layer}.block_sparse_moe"
        gate = weights.pop(f"{prefix}.switch_mlp.gate_proj.weight")
        up = weights.pop(f"{prefix}.switch_mlp.up_proj.weight")
        weights[f"{prefix}.input_linear.weight"] = torch.cat([gate, up], dim=1)
        weights[f"{prefix}.output_linear.weight"] = weights.pop(
            f"{prefix}.switch_mlp.down_proj.weight"
        )
    weights = {k: v.to(dtype).contiguous() for k, v in weights.items()}
    Path(tmp, "config.json").write_text(json.dumps(_granite_config()))
    save_file(weights, str(Path(tmp) / "model.safetensors"))
    return weights


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestResidentStorageDtype(unittest.TestCase):
    def test_bf16_fp16_f32_checkpoints_keep_dtype(self):
        import torch

        from llmforge.utils import load_model

        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            with tempfile.TemporaryDirectory() as tmp:
                _write_granite_checkpoint(tmp, dtype)
                model, _ = load_model(Path(tmp))
                dtypes = {p.dtype for p in model.parameters()}
                self.assertEqual(dtypes, {dtype}, f"checkpoint dtype {dtype}")
                with torch.no_grad():
                    logits = model(torch.randint(0, 97, (1, 5)))
                self.assertEqual(logits.dtype, dtype)
                self.assertTrue(torch.isfinite(logits.float()).all())

    def test_dense_bf16_forward(self):
        import torch
        from safetensors.torch import save_file

        from llmforge.models.llama import Model, ModelArgs
        from llmforge.utils import load_model

        config = {
            "model_type": "llama",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "vocab_size": 97,
            "tie_word_embeddings": True,
        }
        torch.manual_seed(0)
        reference = Model(ModelArgs.from_dict(config)).eval()
        weights = {
            k: v.to(torch.bfloat16).contiguous()
            for k, v in reference.state_dict().items()
        }
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "config.json").write_text(json.dumps(config))
            save_file(weights, str(Path(tmp) / "model.safetensors"))
            model, _ = load_model(Path(tmp))
            self.assertEqual(
                {p.dtype for p in model.parameters()}, {torch.bfloat16}
            )
            with torch.no_grad():
                logits = model(torch.randint(0, 97, (1, 5)))
            self.assertEqual(logits.dtype, torch.bfloat16)
            self.assertTrue(torch.isfinite(logits.float()).all())


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestStreamingStorageDtype(unittest.TestCase):
    def test_bf16_accounting_and_match_resident(self):
        import torch

        from llmforge.streaming_loader import load_streaming_model
        from llmforge.utils import load_model

        with tempfile.TemporaryDirectory() as tmp:
            weights = _write_granite_checkpoint(tmp, torch.bfloat16)
            expert_keys = {
                k for k in weights if "input_linear" in k or "output_linear" in k
            }
            trunk_stored = sum(
                v.numel() * 2 for k, v in weights.items() if k not in expert_keys
            )
            expert_stored = sum(
                weights[k].numel() * 2 for k in expert_keys
            )
            inputs = torch.randint(0, 97, (1, 7))
            resident, _ = load_model(Path(tmp))
            with torch.no_grad():
                expected = resident(inputs)
            model, _ = load_streaming_model(tmp, memory_budget=8.0)
            self.assertEqual(
                {p.dtype for p in model.parameters()}, {torch.bfloat16}
            )
            with torch.no_grad():
                y = model(inputs)
            # Same dtype both paths: greedy choice must match exactly.
            self.assertEqual(
                int(y[0, -1].argmax()), int(expected[0, -1].argmax())
            )
            self.assertTrue(
                torch.allclose(y.float(), expected.float(), atol=0.1, rtol=0.1)
            )
            stats = model.streaming_stats()
            self.assertEqual(stats["dtype"], "bfloat16")
            self.assertEqual(stats["trunk_bytes"], trunk_stored)
            self.assertEqual(stats["total_expert_bytes"], expert_stored)
            # One expert: (2*16*32 + 32*16) params at 2 bytes.
            self.assertEqual(stats["per_expert_bytes"], (2 * 16 * 32 + 32 * 16) * 2)
            self.assertEqual(stats["current_bytes"] % stats["per_expert_bytes"], 0)

    def test_budget_validation_uses_bf16_trunk(self):
        # Trunk here is a few KB in bf16; the 256 MiB reserve
        # dominates, so a budget just above the reserve must pass
        # and one below it must fail naming the minimum.
        from llmforge.streaming_loader import load_streaming_model
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            _write_granite_checkpoint(tmp, torch.bfloat16)
            model, _ = load_streaming_model(tmp, memory_budget=0.26)
            self.assertLess(model.streaming_stats()["trunk_bytes"], 1024**2)
            with self.assertRaises(ValueError) as ctx:
                load_streaming_model(tmp, memory_budget=0.2)
            self.assertIn("at least", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
