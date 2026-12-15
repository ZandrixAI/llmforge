"""Regression tests for the Granite MoE model and SwitchGLU routing.

No downloads: a tiny synthetic granitemoe checkpoint (fused
``input_linear``/``output_linear`` expert tensors, as in the real
ibm-granite checkpoints) is built in memory, run through
``Model.sanitize`` and loaded with ``load_state_dict``, then compared
against a naive per-expert reference.

The SwitchGLU shape checks cover both the plain path and the sorted
path (``indices.numel() >= 64``). The PyTorch port originally kept the
mlx-lm unsqueeze/matmul shape juggling, which broadcast into extra
dimensions under torch semantics and made every SwitchGLU MoE model
fail or produce wrongly-shaped output.
"""

import importlib.util
import unittest

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("requires torch")

import torch
import torch.nn.functional as F

from llmforge.models.granitemoe import Model, ModelArgs
from llmforge.models.switch_layers import SwitchGLU, SwitchMLP


def _naive_switch_glu(module, x, indices):
    batch, seq, top_k = indices.shape
    out = torch.empty(batch, seq, top_k, x.shape[-1])
    for b in range(batch):
        for t in range(seq):
            for k in range(top_k):
                expert = int(indices[b, t, k])
                gate = F.linear(
                    x[b, t],
                    module.gate_proj.weight[expert],
                    None
                    if module.gate_proj.bias is None
                    else module.gate_proj.bias[expert],
                )
                up = F.linear(
                    x[b, t],
                    module.up_proj.weight[expert],
                    None
                    if module.up_proj.bias is None
                    else module.up_proj.bias[expert],
                )
                hidden = F.silu(gate) * up
                out[b, t, k] = F.linear(
                    hidden,
                    module.down_proj.weight[expert],
                    None
                    if module.down_proj.bias is None
                    else module.down_proj.bias[expert],
                )
    return out


class TestSwitchLayers(unittest.TestCase):
    def test_switch_glu_matches_naive_reference(self):
        torch.manual_seed(0)
        for bias in (False, True):
            module = SwitchGLU(16, 32, 4, bias=bias).eval()
            # (1, 5) stays on the plain path; the others cross the
            # 64-routed-token threshold into the sorted path.
            for batch, seq, top_k in [(1, 5, 2), (1, 40, 2), (3, 17, 3)]:
                x = torch.randn(batch, seq, 16)
                indices = torch.randint(0, 4, (batch, seq, top_k))
                with torch.no_grad():
                    y = module(x, indices)
                self.assertEqual(y.shape, (batch, seq, top_k, 16))
                expected = _naive_switch_glu(module, x, indices)
                self.assertTrue(
                    torch.allclose(y, expected, atol=1e-5),
                    f"bias={bias} shape={(batch, seq, top_k)}",
                )

    def test_switch_mlp_sorted_path_shape(self):
        torch.manual_seed(0)
        module = SwitchMLP(16, 32, 4, bias=True).eval()
        x = torch.randn(2, 40, 16)
        indices = torch.randint(0, 4, (2, 40, 2))
        with torch.no_grad():
            y = module(x, indices)
        self.assertEqual(y.shape, (2, 40, 2, 16))


def _tiny_args():
    return ModelArgs(
        model_type="granitemoe",
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=16,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=97,
        logits_scaling=6.0,
        attention_multiplier=0.015625,
        embedding_multiplier=12.0,
        residual_multiplier=0.22,
        max_position_embeddings=512,
        num_key_value_heads=2,
        attention_bias=False,
        rope_theta=1500000.0,
        num_local_experts=4,
        num_experts_per_tok=2,
        tie_word_embeddings=True,
    )


class TestGraniteMoeSanitize(unittest.TestCase):
    def test_fused_expert_checkpoint_round_trip(self):
        torch.manual_seed(0)
        args = _tiny_args()
        reference = Model(args).eval()

        # Rebuild a checkpoint in the real Granite layout: experts fused
        # into input_linear (gate and up concatenated) and output_linear.
        weights = {}
        for name, tensor in reference.state_dict().items():
            weights[name] = tensor.clone()
        for layer in range(args.num_hidden_layers):
            prefix = f"model.layers.{layer}.block_sparse_moe"
            gate = weights.pop(f"{prefix}.switch_mlp.gate_proj.weight")
            up = weights.pop(f"{prefix}.switch_mlp.up_proj.weight")
            weights[f"{prefix}.input_linear.weight"] = torch.cat(
                [gate, up], dim=1
            )
            weights[f"{prefix}.output_linear.weight"] = weights.pop(
                f"{prefix}.switch_mlp.down_proj.weight"
            )
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"].clone()

        loaded = Model(args).eval()
        sanitized = loaded.sanitize(weights)
        self.assertNotIn("lm_head.weight", sanitized)
        loaded.load_state_dict(sanitized, strict=True)

        # Long enough that tokens * top_k crosses the sorted-path
        # threshold inside every MoE layer.
        inputs = torch.randint(0, args.vocab_size, (1, 40))
        with torch.no_grad():
            expected = reference(inputs)
            actual = loaded(inputs)
        self.assertEqual(actual.shape, (1, 40, args.vocab_size))
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
