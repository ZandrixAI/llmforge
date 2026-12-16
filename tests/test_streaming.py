"""Tests for the streaming load path (memory_budget).

No downloads: synthetic safetensors checkpoints in temp dirs, tiny
synthetic Granite/OLMoE MoE and dense Qwen2/Qwen3 checkpoints
streamed vs resident, and dispatch checks with mocks. The real-model
runs live in tests/test_streaming_granite.py,
tests/test_streaming_olmoe.py and tests/test_streaming_qwen.py
(script-style, run directly).
"""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from llmforge.expert_cache import ExpertCache, validate_budgets, validate_gb

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestValidateGb(unittest.TestCase):
    def test_float_and_int_gb(self):
        self.assertEqual(validate_gb("memory_budget", 8.0), 8 * 1024**3)
        self.assertEqual(validate_gb("memory_budget", 8), 8 * 1024**3)
        self.assertEqual(validate_gb("memory_budget", 0.5), 512 * 1024**2)

    def test_string_rejected_with_float_example(self):
        with self.assertRaises(TypeError) as ctx:
            validate_gb("memory_budget", "8GB")
        self.assertIn("memory_budget=8.0", str(ctx.exception))

    def test_bool_and_bad_values_rejected(self):
        with self.assertRaises(TypeError):
            validate_gb("memory_budget", True)
        for bad in (0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                validate_gb("memory_budget", bad)

    def test_pair_rules(self):
        budget, cache = validate_budgets(8.0, 2.0)
        self.assertEqual((budget, cache), (8 * 1024**3, 2 * 1024**3))
        with self.assertRaises(ValueError):
            validate_budgets(2.0, 8.0)  # cache exceeds budget
        with self.assertRaises(ValueError):
            validate_budgets(None, 2.0)  # cache without budget


class TestExpertCache(unittest.TestCase):
    def test_lru_eviction_by_bytes(self):
        cache = ExpertCache(max_bytes=100)
        loads = []

        def loader_for(name, size):
            def load():
                loads.append(name)
                return name, size, size

            return load

        self.assertEqual(cache.get("a", loader_for("a", 60)), "a")
        self.assertEqual(cache.get("b", loader_for("b", 60)), "b")  # evicts a
        self.assertEqual(cache.get("b", loader_for("b", 60)), "b")  # hit
        self.assertEqual(cache.get("a", loader_for("a", 60)), "a")  # miss again
        stats = cache.stats()
        self.assertEqual(stats["hits"] + stats["misses"], stats["fetches"])
        self.assertEqual((stats["hits"], stats["misses"]), (1, 3))
        self.assertEqual(stats["evictions"], 2)
        self.assertLessEqual(stats["current_bytes"], 100)
        self.assertEqual(loads, ["a", "b", "a"])

    def test_prefetch_counts_as_miss_on_first_demand(self):
        cache = ExpertCache(max_bytes=100)
        load = lambda: ("a", 60, 60)
        cache.get("a", load, count=False)  # prefetch load
        self.assertEqual(cache.get("a", load), "a")  # first demand: miss
        self.assertEqual(cache.get("a", load), "a")  # still resident: hit
        stats = cache.stats()
        self.assertEqual((stats["hits"], stats["misses"]), (1, 1))
        self.assertEqual(stats["bytes_read"], 60)

    def test_oversized_entry_returned_uncached(self):
        cache = ExpertCache(max_bytes=10)
        value = cache.get("big", lambda: ("big", 50, 50))
        self.assertEqual(value, "big")
        self.assertEqual(cache.stats()["entries"], 0)
        self.assertEqual(cache.stats()["current_bytes"], 0)


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestWeightStore(unittest.TestCase):
    def test_get_and_slice(self):
        import torch
        from safetensors.torch import save_file

        from llmforge.weight_store import WeightStore

        with tempfile.TemporaryDirectory() as tmp:
            stacked = torch.arange(24, dtype=torch.float32).reshape(4, 3, 2)
            save_file(
                {"stacked": stacked, "plain": torch.ones(5)},
                str(Path(tmp) / "model.safetensors"),
            )
            with WeightStore(tmp) as store:
                self.assertIn("stacked", store)
                self.assertEqual(store.shape("stacked"), (4, 3, 2))
                self.assertTrue(torch.equal(store.get("stacked"), stacked))
                self.assertTrue(torch.equal(store.get_slice("stacked", 2), stacked[2]))
                self.assertEqual(store.stored_bytes("stacked"), 24 * 4)
                with self.assertRaises(IndexError):
                    store.get_slice("stacked", 4)


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestStreamingSwitchGLU(unittest.TestCase):
    def test_matches_resident_at_tiny_and_huge_cache(self):
        import torch

        from llmforge.expert_cache import ExpertCache
        from llmforge.models.streaming_switch import StreamingSwitchGLU
        from llmforge.models.switch_layers import SwitchGLU

        torch.manual_seed(0)
        resident = SwitchGLU(16, 32, 4, bias=False).eval()
        x = torch.randn(2, 9, 16)
        indices = torch.randint(0, 4, (2, 9, 2))
        with torch.no_grad():
            expected = resident(x, indices)
        for max_bytes in (1, 10**9):  # nothing fits vs everything fits
            cache = ExpertCache(max_bytes=max_bytes)

            def provider(expert_id, cache=cache):
                def load():
                    weights = (
                        resident.gate_proj.weight[expert_id],
                        resident.up_proj.weight[expert_id],
                        resident.down_proj.weight[expert_id],
                    )
                    size = sum(w.numel() * w.element_size() for w in weights)
                    return weights, size, size

                return cache.get(expert_id, load)

            streamed = StreamingSwitchGLU(16, 32, 4, provider).eval()
            with torch.no_grad():
                y = streamed(x, indices)
            self.assertTrue(torch.equal(y, expected), f"max_bytes={max_bytes}")
            stats = cache.stats()
            self.assertEqual(stats["hits"] + stats["misses"], stats["fetches"])

    def test_training_raises(self):
        import torch

        from llmforge.models.streaming_switch import StreamingSwitchGLU

        module = StreamingSwitchGLU(8, 8, 2, lambda e: None)
        module.train()
        with self.assertRaises(RuntimeError):
            module(torch.randn(1, 2, 8), torch.zeros(1, 2, 1, dtype=torch.long))


def _tiny_granite_checkpoint(tmp):
    """Write a tiny synthetic Granite MoE checkpoint; return (args, reference)."""
    import torch
    from safetensors.torch import save_file

    from llmforge.models.granitemoe import Model, ModelArgs

    torch.manual_seed(0)
    args = ModelArgs(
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
    config = {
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
    Path(tmp, "config.json").write_text(json.dumps(config))
    save_file(weights, str(Path(tmp) / "model.safetensors"))
    return args, reference


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestStreamingLoaderSynthetic(unittest.TestCase):
    def test_streamed_matches_resident_two_budgets(self):
        import torch

        from llmforge.streaming_loader import load_streaming_model

        with tempfile.TemporaryDirectory() as tmp:
            _, reference = _tiny_granite_checkpoint(tmp)
            inputs = torch.randint(0, 97, (1, 7))
            with torch.no_grad():
                expected = reference(inputs)
            # Tiny budget: cache holds a single expert, forcing evictions.
            # Trunk is a few KB here; reserve dominates the minimum.
            for budget, cache_gb in ((8.0, None), (0.26, 0.00001)):
                model, _ = load_streaming_model(
                    tmp, memory_budget=budget, expert_cache=cache_gb
                )
                with torch.no_grad():
                    y = model(inputs)
                self.assertTrue(torch.equal(y, expected), f"budget={budget}")
                stats = model.streaming_stats()
                self.assertEqual(stats["hits"] + stats["misses"], stats["fetches"])
                if cache_gb is not None:
                    self.assertGreater(stats["evictions"], 0)

    def test_budget_too_small_errors(self):
        from llmforge.streaming_loader import load_streaming_model

        with tempfile.TemporaryDirectory() as tmp:
            _tiny_granite_checkpoint(tmp)
            with self.assertRaises(ValueError):
                load_streaming_model(tmp, memory_budget=0.01)

    def test_unsupported_model_errors_no_fallback(self):
        from safetensors.torch import save_file
        import torch

        from llmforge.streaming_loader import load_streaming_model

        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "config.json").write_text(
                json.dumps({"model_type": "llama", "hidden_size": 8})
            )
            save_file({"w": torch.ones(2)}, str(Path(tmp) / "model.safetensors"))
            with self.assertRaises(ValueError) as ctx:
                load_streaming_model(tmp, memory_budget=8.0)
            self.assertIn("granitemoe", str(ctx.exception))
            self.assertIn("olmoe", str(ctx.exception))
            self.assertIn("qwen3", str(ctx.exception))


def _tiny_olmoe_checkpoint(tmp, drop_expert=False, mlp_bias=False):
    """Write a tiny synthetic OLMoE checkpoint (separate experts)."""
    import torch
    from safetensors.torch import save_file

    from llmforge.models.olmoe import Model, ModelArgs

    torch.manual_seed(0)
    args = ModelArgs(
        model_type="olmoe",
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=16,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=97,
        num_experts=4,
        num_experts_per_tok=2,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    reference = Model(args).eval()
    weights = {k: v.clone() for k, v in reference.state_dict().items()}
    for layer in range(args.num_hidden_layers):
        prefix = f"model.layers.{layer}.mlp"
        for proj in ("gate_proj", "up_proj", "down_proj"):
            stacked = weights.pop(f"{prefix}.switch_mlp.{proj}.weight")
            for expert in range(args.num_experts):
                if drop_expert and layer == 0 and expert == 0 and proj == "gate_proj":
                    continue
                weights[f"{prefix}.experts.{expert}.{proj}.weight"] = (
                    stacked[expert].contiguous()
                )
    config = {
        "model_type": "olmoe",
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "intermediate_size": 16,
        "num_attention_heads": 4,
        "rms_norm_eps": 1e-6,
        "vocab_size": 97,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "num_key_value_heads": 2,
        "tie_word_embeddings": False,
        "mlp_bias": mlp_bias,
    }
    Path(tmp, "config.json").write_text(json.dumps(config))
    save_file(weights, str(Path(tmp) / "model.safetensors"))
    return args, reference


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestStreamingOlmoeSynthetic(unittest.TestCase):
    def test_streamed_matches_resident_two_budgets(self):
        import torch

        from llmforge.streaming_loader import load_streaming_model

        with tempfile.TemporaryDirectory() as tmp:
            _, reference = _tiny_olmoe_checkpoint(tmp)
            inputs = torch.randint(0, 97, (1, 7))
            with torch.no_grad():
                expected = reference(inputs)
            for budget, cache_gb in ((8.0, None), (0.26, 0.00001)):
                model, _ = load_streaming_model(
                    tmp, memory_budget=budget, expert_cache=cache_gb
                )
                with torch.no_grad():
                    y = model(inputs)
                self.assertTrue(torch.equal(y, expected), f"budget={budget}")
                stats = model.streaming_stats()
                self.assertEqual(stats["expert_layout"], "olmoe-separate")
                self.assertEqual(stats["hits"] + stats["misses"], stats["fetches"])
                if cache_gb is not None:
                    self.assertGreater(stats["evictions"], 0)

    def test_missing_expert_layout_errors(self):
        from llmforge.streaming_loader import load_streaming_model

        with tempfile.TemporaryDirectory() as tmp:
            _tiny_olmoe_checkpoint(tmp, drop_expert=True)
            with self.assertRaises(ValueError) as ctx:
                load_streaming_model(tmp, memory_budget=8.0)
            self.assertIn("experts.0.gate_proj.weight", str(ctx.exception))

    def test_mlp_bias_errors(self):
        from llmforge.streaming_loader import load_streaming_model

        with tempfile.TemporaryDirectory() as tmp:
            _tiny_olmoe_checkpoint(tmp, mlp_bias=True)
            with self.assertRaises(ValueError) as ctx:
                load_streaming_model(tmp, memory_budget=8.0)
            self.assertIn("mlp_bias", str(ctx.exception))

    def test_router_picks_largest_weights(self):
        import torch

        from llmforge.models.olmoe import ModelArgs, OlmoeSparseMoeBlock

        args = ModelArgs(
            model_type="olmoe", hidden_size=8, num_hidden_layers=1,
            intermediate_size=4, num_attention_heads=2, rms_norm_eps=1e-6,
            vocab_size=16, num_experts=4, num_experts_per_tok=2,
        )
        block = OlmoeSparseMoeBlock(args).eval()
        with torch.no_grad():
            block.gate.weight.zero_()
            block.gate.weight[2, 0] = 10.0  # expert 2 wins for x0 > 0
            block.gate.weight[1, 0] = 5.0   # expert 1 second
            seen = {}
            original = block.switch_mlp.forward

            def spy(x, indices):
                seen["indices"] = indices.clone()
                return original(x, indices)

            block.switch_mlp.forward = spy
            block(torch.ones(1, 1, 8))
        self.assertEqual(sorted(seen["indices"][0].tolist()), [1, 2])

    def test_config_without_rms_norm_eps(self):
        # Real HF OLMoE configs omit rms_norm_eps entirely.
        from llmforge.models.olmoe import ModelArgs

        args = ModelArgs.from_dict({
            "model_type": "olmoe", "hidden_size": 8,
            "num_hidden_layers": 1, "intermediate_size": 4,
            "num_attention_heads": 2, "vocab_size": 16,
            "num_experts": 4, "num_experts_per_tok": 2,
        })
        self.assertEqual(args.rms_norm_eps, 1e-5)



def _tiny_qwen_checkpoint(tmp, model_type="qwen3", tie=True, drop=None,
                          extra=False):
    """Write a tiny synthetic dense Qwen checkpoint; return reference."""
    import torch
    from safetensors.torch import save_file

    torch.manual_seed(0)
    if model_type == "qwen3":
        from llmforge.models.qwen3 import Model, ModelArgs

        args = ModelArgs(
            model_type="qwen3", hidden_size=64, num_hidden_layers=4,
            intermediate_size=128, num_attention_heads=4, rms_norm_eps=1e-6,
            vocab_size=211, num_key_value_heads=2,
            max_position_embeddings=512, rope_theta=1000000.0, head_dim=16,
            tie_word_embeddings=tie,
        )
        config = {
            "model_type": "qwen3", "hidden_size": 64, "num_hidden_layers": 4,
            "intermediate_size": 128, "num_attention_heads": 4,
            "rms_norm_eps": 1e-6, "vocab_size": 211, "num_key_value_heads": 2,
            "max_position_embeddings": 512, "rope_theta": 1000000.0,
            "head_dim": 16, "tie_word_embeddings": tie,
        }
    else:
        from llmforge.models.qwen2 import Model, ModelArgs

        args = ModelArgs(
            model_type="qwen2", hidden_size=64, num_hidden_layers=4,
            intermediate_size=128, num_attention_heads=4, rms_norm_eps=1e-6,
            vocab_size=211, num_key_value_heads=2,
            max_position_embeddings=512, rope_theta=1000000.0,
            tie_word_embeddings=tie,
        )
        config = {
            "model_type": "qwen2", "hidden_size": 64, "num_hidden_layers": 4,
            "intermediate_size": 128, "num_attention_heads": 4,
            "rms_norm_eps": 1e-6, "vocab_size": 211, "num_key_value_heads": 2,
            "max_position_embeddings": 512, "rope_theta": 1000000.0,
            "tie_word_embeddings": tie,
        }
    reference = Model(args).eval()
    weights = {k: v.clone() for k, v in reference.state_dict().items()}
    if model_type == "qwen2":
        # Real qwen2 checkpoints carry rotary inv_freq buffers that the
        # resident sanitize() drops; streaming must account for them.
        for layer in range(args.num_hidden_layers):
            weights[f"model.layers.{layer}.self_attn.rotary_emb.inv_freq"] = (
                torch.ones(8)
            )
    if tie:
        # Real tied checkpoints may still carry a duplicate lm_head.
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"].clone()
    if drop:
        weights.pop(drop)
    if extra:
        weights["model.layers.0.mlp.experts.0.gate_proj.weight"] = torch.ones(2, 2)
    Path(tmp, "config.json").write_text(json.dumps(config))
    save_file(weights, str(Path(tmp) / "model.safetensors"))
    return reference


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestStreamingDenseQwenSynthetic(unittest.TestCase):
    def _check_matches(self, model_type, tie):
        import torch

        from llmforge.streaming_loader import load_streaming_model

        with tempfile.TemporaryDirectory() as tmp:
            reference = _tiny_qwen_checkpoint(tmp, model_type, tie=tie)
            inputs = torch.randint(0, 211, (1, 9))
            with torch.no_grad():
                expected = reference(inputs)
            # Large budget (every layer cached, prefetch on) and a
            # one-layer cache (every layer re-read, evictions forced).
            for budget, cache_gb in ((8.0, None), (0.26, 0.0002)):
                model, _ = load_streaming_model(
                    tmp, memory_budget=budget, expert_cache=cache_gb
                )
                model = model.to("cpu")  # trunk only; must not raise
                with torch.no_grad():
                    y = model(inputs)
                    y2 = model(inputs)
                self.assertTrue(torch.equal(y, expected), f"budget={budget}")
                self.assertTrue(torch.equal(y2, expected), f"budget={budget}")
                stats = model.streaming_stats()
                self.assertEqual(stats["mode"], "dense-layer")
                self.assertEqual(stats["model_type"], model_type)
                self.assertEqual(stats["num_layers"], 4)
                self.assertEqual(stats["hits"] + stats["misses"],
                                 stats["fetches"])
                self.assertLessEqual(stats["current_bytes"],
                                     stats["max_bytes"])
                if cache_gb is not None:
                    self.assertGreater(stats["evictions"], 0)
                    self.assertFalse(stats["prefetch"])
                else:
                    self.assertTrue(stats["prefetch"])
                # Streamed layers are not resident parameters.
                names = {n for n, _ in model.named_parameters()}
                self.assertFalse(any(".layers." in n for n in names))

    def test_qwen3_tied_matches_resident(self):
        self._check_matches("qwen3", tie=True)

    def test_qwen3_untied_matches_resident(self):
        self._check_matches("qwen3", tie=False)

    def test_qwen2_matches_resident(self):
        self._check_matches("qwen2", tie=True)

    def test_greedy_ids_match_resident_with_kv_cache(self):
        import torch

        from llmforge.generate import generate_step
        from llmforge.models.cache import make_prompt_cache
        from llmforge.streaming_loader import load_streaming_model

        with tempfile.TemporaryDirectory() as tmp:
            reference = _tiny_qwen_checkpoint(tmp, "qwen3")
            prompt = torch.tensor([3, 17, 42])
            with torch.no_grad():
                expected = [t for t, _ in generate_step(
                    prompt, reference, max_tokens=12,
                    prompt_cache=make_prompt_cache(reference),
                )]
            model, _ = load_streaming_model(
                tmp, memory_budget=0.26, expert_cache=0.0002
            )
            with torch.no_grad():
                got = [t for t, _ in generate_step(
                    prompt, model, max_tokens=12,
                    prompt_cache=make_prompt_cache(model),
                )]
            self.assertEqual(got, expected)

    def test_budget_too_small_errors(self):
        from llmforge.streaming_loader import load_streaming_model

        with tempfile.TemporaryDirectory() as tmp:
            _tiny_qwen_checkpoint(tmp, "qwen3")
            with self.assertRaises(ValueError) as ctx:
                load_streaming_model(tmp, memory_budget=0.01)
            self.assertIn("too small", str(ctx.exception))
            self.assertIn("at least", str(ctx.exception))

    def test_missing_layer_tensor_errors(self):
        from llmforge.streaming_loader import load_streaming_model

        with tempfile.TemporaryDirectory() as tmp:
            _tiny_qwen_checkpoint(
                tmp, "qwen3", drop="model.layers.1.mlp.gate_proj.weight"
            )
            with self.assertRaises(ValueError) as ctx:
                load_streaming_model(tmp, memory_budget=8.0)
            self.assertIn("gate_proj", str(ctx.exception))

    def test_unexpected_tensor_errors(self):
        from llmforge.streaming_loader import load_streaming_model

        with tempfile.TemporaryDirectory() as tmp:
            _tiny_qwen_checkpoint(tmp, "qwen3", extra=True)
            with self.assertRaises(ValueError) as ctx:
                load_streaming_model(tmp, memory_budget=8.0)
            self.assertIn("not accounted", str(ctx.exception))


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestDispatch(unittest.TestCase):
    def test_default_uses_existing_load_model(self):
        from llmforge import utils

        with (
            mock.patch.object(utils, "_download", return_value=Path("/tmp/x")),
            mock.patch.object(
                utils, "load_model", return_value=("model", {"eos_token_id": 1})
            ) as load_model,
            mock.patch.object(utils, "load_tokenizer", return_value="tok"),
        ):
            model, tok = utils.load("some/model")
        self.assertEqual((model, tok), ("model", "tok"))
        load_model.assert_called_once()

    def test_memory_budget_dispatches_to_streaming(self):
        from llmforge import streaming_loader, utils

        with mock.patch.object(
            streaming_loader, "load_streaming", return_value=("m", "t")
        ) as load_streaming:
            result = utils.load("some/model", memory_budget=8.0)
        self.assertEqual(result, ("m", "t"))
        self.assertEqual(load_streaming.call_args.kwargs["memory_budget"], 8.0)

    def test_string_budget_rejected_before_download(self):
        from llmforge import utils

        with mock.patch.object(utils, "_download") as download:
            with self.assertRaises(TypeError):
                utils.load("some/model", memory_budget="8GB")
        download.assert_not_called()

    def test_engine_combo_errors_before_download(self):
        from llmforge.base_engine import BaseEngine

        for kwargs in (
            {"bits": 4},
            {"offload": True},
            {"tensor_parallel": True},
        ):
            with self.assertRaises((ValueError, RuntimeError), msg=str(kwargs)):
                BaseEngine(
                    "some/model", memory_budget=8.0, device="cpu", **kwargs
                )



@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestDeviceStreaming(unittest.TestCase):
    """device= chooses where calculation happens and where streamed
    weights are cached. This VM has no GPU/MPS/TPU, so placement is
    proven with a fake device (torch "meta") driven through the real
    loader, and unavailable-device errors are exercised for real.
    CUDA/MPS/TPU runtime behavior stays unverified on hardware."""

    def test_resolve_cpu_and_unknown(self):
        import torch

        from llmforge.streaming_loader import resolve_streaming_device

        self.assertEqual(resolve_streaming_device(None), ("cpu", torch.device("cpu")))
        self.assertEqual(
            resolve_streaming_device("cpu"), ("cpu", torch.device("cpu"))
        )
        with self.assertRaises(ValueError):
            resolve_streaming_device("gpu")
        with self.assertRaises(TypeError):
            resolve_streaming_device(0)

    def test_unavailable_devices_error_no_fallback(self):
        import torch

        from llmforge.streaming_loader import resolve_streaming_device

        if not torch.cuda.is_available():
            with self.assertRaises(RuntimeError) as ctx:
                resolve_streaming_device("cuda")
            self.assertIn("refusing to fall back", str(ctx.exception))
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            with self.assertRaises(RuntimeError) as ctx:
                resolve_streaming_device("mps")
            self.assertIn("refusing to fall back", str(ctx.exception))
        if importlib.util.find_spec("torch_xla") is None:
            with self.assertRaises(RuntimeError) as ctx:
                resolve_streaming_device("tpu")
            self.assertIn("refusing to fall back", str(ctx.exception))

    def test_engine_cuda_unavailable_errors_before_download(self):
        import torch

        if torch.cuda.is_available():
            self.skipTest("CUDA present; error path not exercisable")
        from llmforge import utils
        from llmforge.base_engine import BaseEngine

        with mock.patch.object(utils, "_download") as download:
            with self.assertRaises(RuntimeError):
                BaseEngine("some/model", device="cuda", memory_budget=8.0)
            with self.assertRaises(RuntimeError):
                utils.load("some/model", memory_budget=8.0, device="cuda")
        download.assert_not_called()

    def test_place_moves_tensor_to_requested_device(self):
        import torch

        from llmforge.streaming_loader import _place

        cpu = torch.ones(3)
        self.assertIs(_place(cpu, torch.device("cpu")), cpu)  # identity
        placed = _place(cpu, torch.device("meta"))
        self.assertEqual(placed.device.type, "meta")

    def test_fake_device_placement_expert_and_dense(self):
        # Drive the real loader with resolve patched to a fake device:
        # trunk params and cached streamed weights must land on it,
        # and stats must report the device/cache location truthfully.
        import torch

        from llmforge import streaming_loader

        fake = ("cuda", torch.device("meta"))
        with mock.patch.object(
            streaming_loader, "resolve_streaming_device", return_value=fake
        ):
            with tempfile.TemporaryDirectory() as tmp:
                _tiny_granite_checkpoint(tmp)
                model, _ = streaming_loader.load_streaming_model(
                    tmp, memory_budget=8.0, device="cuda"
                )
                trunk = [p for _, p in model.named_parameters()]
                self.assertTrue(trunk)
                self.assertTrue(all(p.device.type == "meta" for p in trunk))
                provider = (
                    model.model.layers[0].block_sparse_moe.switch_mlp
                    .expert_provider
                )
                gate, up, down = provider(0)
                self.assertTrue(
                    all(t.device.type == "meta" for t in (gate, up, down))
                )
                stats = model.streaming_stats()
                self.assertEqual(stats["device"], "cuda")
                self.assertEqual(stats["cache_location"], "VRAM")
                self.assertIn("VRAM", stats["budget_covers"])
            with tempfile.TemporaryDirectory() as tmp:
                _tiny_qwen_checkpoint(tmp, "qwen3")
                model, _ = streaming_loader.load_streaming_model(
                    tmp, memory_budget=8.0, device="cuda"
                )
                trunk = [p for _, p in model.named_parameters()]
                self.assertTrue(trunk)
                self.assertTrue(all(p.device.type == "meta" for p in trunk))
                weights = model.model.layers[0]._provider()
                self.assertTrue(weights)
                self.assertTrue(
                    all(t.device.type == "meta" for t in weights.values())
                )
                stats = model.streaming_stats()
                self.assertEqual(stats["device"], "cuda")
                self.assertEqual(stats["cache_location"], "VRAM")

    def test_cpu_stats_report_system_ram(self):
        from llmforge.streaming_loader import load_streaming_model

        with tempfile.TemporaryDirectory() as tmp:
            _tiny_qwen_checkpoint(tmp, "qwen3")
            model, _ = load_streaming_model(tmp, memory_budget=8.0)
            stats = model.streaming_stats()
            self.assertEqual(stats["device"], "cpu")
            self.assertEqual(stats["cache_location"], "system RAM")

    def test_cache_loads_run_in_parallel_and_dedup(self):
        import threading
        import time

        from llmforge.expert_cache import ExpertCache

        cache = ExpertCache(max_bytes=10**9)
        calls = []
        lock = threading.Lock()

        def loader_for(name):
            def load():
                with lock:
                    calls.append(name)
                time.sleep(0.2)
                return name, 10, 10

            return load

        start = time.time()
        threads = [
            threading.Thread(
                target=lambda n=n: cache.get(n, loader_for(n))
            )
            for n in ("a", "b", "c", "a")  # duplicate "a" must dedup
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        elapsed = time.time() - start
        self.assertLess(elapsed, 0.5)  # parallel, not 3 x 0.2 serial
        self.assertEqual(sorted(calls), ["a", "b", "c"])
        stats = cache.stats()
        self.assertEqual(stats["hits"] + stats["misses"], stats["fetches"])


if __name__ == "__main__":
    unittest.main()
