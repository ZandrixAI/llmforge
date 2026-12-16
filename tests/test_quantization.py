"""bits=4/8 quantization: correctness, validation, quantize-on-load.

Synthetic weights and a tiny synthetic Llama checkpoint only, no
downloads. Tolerances: affine group quantization reconstructs each
weight within half a quantization step of its group
(``(group_max - group_min) / (2 * (2**bits - 1))``) plus float16
scale/minimum rounding, which the tests assert directly.
"""

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _quantized(linear, bits=4, group_size=64):
    from llmforge.quant_module import QuantizedLinear

    return QuantizedLinear.from_linear(linear, bits=bits, group_size=group_size)


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestQuantizedLinear(unittest.TestCase):
    def assert_reconstruction_bound(self, linear, layer):
        import torch

        weight = linear.weight.data.float()
        dequant = layer.dequantize(torch.float32)
        self.assertEqual(dequant.shape, weight.shape)
        # Per-group bound: half a step + fp16 storage rounding.
        n_groups = layer.weight_scales.shape[1]
        group_of_col = torch.arange(weight.shape[1]) // layer.group_size
        bound = layer.weight_scales.float()[:, group_of_col] / 2 + 1e-3
        err = (dequant - weight).abs()
        self.assertTrue(
            bool((err <= bound).all()),
            f"max err {err.max():.6f} exceeds bound {bound.max():.6f}",
        )
        return err.max().item()

    def test_odd_and_even_shapes(self):
        import torch
        import torch.nn as nn

        torch.manual_seed(0)
        for in_features, out_features in [(65, 128), (64, 128), (129, 37), (10, 11), (1, 3)]:
            linear = nn.Linear(in_features, out_features)
            x = torch.randn(4, in_features)
            for bits in (4, 8):
                layer = _quantized(linear, bits=bits)
                self.assert_reconstruction_bound(linear, layer)
                out = layer(x)
                self.assertEqual(out.shape, (4, out_features))
                ref = linear(x)
                # 8-bit is near-exact; 4-bit group-64 stays close.
                tol = 0.02 if bits == 8 else 0.35
                self.assertLess((out - ref).abs().max().item(), tol * ref.std().item() + 0.02)

    def test_one_signed_and_constant_rows(self):
        import torch
        import torch.nn as nn

        torch.manual_seed(1)
        linear = nn.Linear(130, 64, bias=False)
        with torch.no_grad():
            linear.weight[:16] = torch.rand(16, 130) * 2 + 0.5    # all positive
            linear.weight[16:32] = -torch.rand(16, 130) * 2 - 0.5  # all negative
            linear.weight[32:40] = 0.375                            # constant
            linear.weight[40:] = torch.randn(24, 130) * 0.05
        for bits in (4, 8):
            layer = _quantized(linear, bits=bits)
            self.assert_reconstruction_bound(linear, layer)
            dequant = layer.dequantize()
            # Constant rows reconstruct exactly (scale 0, q 0, min stored).
            self.assertTrue(torch.allclose(dequant[32:40], torch.full((8, 130), 0.375), atol=1e-3))

    def test_no_dequantized_cache_and_no_stale_weights(self):
        import torch
        import torch.nn as nn

        torch.manual_seed(2)
        layer = _quantized(nn.Linear(128, 128, bias=False), bits=4)
        x = torch.randn(2, 128)
        before = layer(x)
        self.assertFalse(hasattr(layer, "_weight"))
        buffer_bytes = sum(b.numel() * b.element_size() for b in layer.buffers())
        # Packed 128x64 + scales/mins 128x2 fp16 each.
        self.assertEqual(buffer_bytes, 128 * 64 + 2 * 128 * 2 * 2)
        with torch.no_grad():
            layer.weight_packed.fill_(0x88)
        after = layer(x)
        self.assertFalse(torch.allclose(before, after))

    def test_state_dict_roundtrip_and_dtypes(self):
        import torch
        import torch.nn as nn

        torch.manual_seed(3)
        layer = _quantized(nn.Linear(96, 64), bits=4)
        clone = _quantized(nn.Linear(96, 64), bits=4)
        clone.load_state_dict(layer.state_dict())
        x = torch.randn(2, 96)
        self.assertTrue(torch.equal(layer(x), clone(x)))
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            out = layer(x.to(dtype))
            self.assertEqual(out.dtype, dtype)
            self.assertTrue(torch.isfinite(out.float()).all())

    def test_bits8_is_real_and_more_accurate_than_bits4(self):
        import torch
        import torch.nn as nn

        torch.manual_seed(4)
        linear = nn.Linear(256, 256, bias=False)
        layer4 = _quantized(linear, bits=4)
        layer8 = _quantized(linear, bits=8)
        self.assertEqual(layer8.weight_packed.numel(), 256 * 256)
        self.assertEqual(layer4.weight_packed.numel(), 256 * 128)
        err4 = (layer4.dequantize() - linear.weight.data).abs().max().item()
        err8 = (layer8.dequantize() - linear.weight.data).abs().max().item()
        self.assertLess(err8, err4 / 4)

    def test_smaller_groups_reduce_error(self):
        import torch
        import torch.nn as nn

        torch.manual_seed(5)
        linear = nn.Linear(256, 64, bias=False)
        with torch.no_grad():
            linear.weight.mul_(0.02)
            linear.weight[:, 0] = 1.0  # one outlier per row
        err64 = (_quantized(linear, 4, 64).dequantize() - linear.weight.data).abs().mean()
        err128 = (_quantized(linear, 4, 128).dequantize() - linear.weight.data).abs().mean()
        err256 = (_quantized(linear, 4, 256).dequantize() - linear.weight.data).abs().mean()
        self.assertLess(err64.item(), err128.item())
        self.assertLess(err128.item(), err256.item())


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestQuantizeModelAndValidation(unittest.TestCase):
    def test_invalid_bits_error_everywhere(self):
        import torch.nn as nn

        from llmforge.quant_module import quantize_model, validate_bits

        for bad in (0, -1, 7, 32, "4", None, True, 4.0):
            with self.assertRaises(ValueError):
                validate_bits(bad)
            with self.assertRaises(ValueError):
                quantize_model(nn.Sequential(nn.Linear(32, 32)), bits=bad)

    def test_engine_validates_bits_before_download(self):
        from llmforge.base_engine import BaseEngine
        from llmforge.inference import InferenceEngine

        for bad in (0, -1, 7, "4", None):
            with self.assertRaises(ValueError):
                BaseEngine("nonexistent/model", device="cpu", bits=bad)
            with self.assertRaises(ValueError):
                InferenceEngine("nonexistent/model", device="cpu", bits=bad)

    def test_streaming_bits_below_16_reaches_loader(self):
        # bits<16 with memory_budget is quantized streamed experts
        # now; it must get past combo validation (and fail on the
        # nonexistent model, not on the combination).
        from unittest import mock

        from llmforge.base_engine import BaseEngine

        with mock.patch(
            "llmforge.utils.load", side_effect=RuntimeError("reached load")
        ) as load:
            with self.assertRaisesRegex(RuntimeError, "reached load"):
                BaseEngine(
                    "nonexistent/model", device="cpu", bits=4,
                    memory_budget=8.0,
                )
        self.assertEqual(load.call_args.kwargs["bits"], 4)

    def test_bits16_is_full_precision_noop(self):
        import torch.nn as nn

        from llmforge.quant_module import quantize_model

        model = nn.Sequential(nn.Linear(32, 32))
        with redirect_stdout(io.StringIO()):
            returned = quantize_model(model, bits=16)
        self.assertIs(returned, model)
        self.assertIsInstance(model[0], nn.Linear)

    def test_no_linear_layers_is_an_error_not_a_fake(self):
        import torch.nn as nn

        from llmforge.quant_module import quantize_model

        with self.assertRaises(ValueError):
            quantize_model(nn.Sequential(nn.ReLU()), bits=4)

    def test_tied_linear_left_full_precision(self):
        import torch
        import torch.nn as nn

        from llmforge.quant_module import QuantizedLinear, quantize_model

        class Tied(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(50, 32)
                self.lm_head = nn.Linear(32, 50, bias=False)
                self.lm_head.weight = self.embed.weight
                self.fc = nn.Linear(32, 32)

        model = Tied()
        with redirect_stdout(io.StringIO()):
            quantize_model(model, bits=4)
        self.assertIsInstance(model.lm_head, nn.Linear)
        self.assertIs(model.lm_head.weight, model.embed.weight)
        self.assertIsInstance(model.fc, QuantizedLinear)
        self.assertTrue(torch.isfinite(model.fc(torch.randn(2, 32))).all())


def _write_llama_checkpoint(tmp, dtype):
    import torch
    from safetensors.torch import save_file

    from llmforge.models.llama import Model, ModelArgs

    config = {
        "model_type": "llama",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "vocab_size": 97,
        "tie_word_embeddings": True,
    }
    torch.manual_seed(0)
    reference = Model(ModelArgs.from_dict(config)).eval()
    weights = {
        k: v.to(dtype).contiguous() for k, v in reference.state_dict().items()
    }
    Path(tmp, "config.json").write_text(json.dumps(config))
    save_file(weights, str(Path(tmp) / "model.safetensors"))
    return config


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestQuantizeDuringLoad(unittest.TestCase):
    def test_load_model_bits4_and_8(self):
        import torch
        import torch.nn as nn

        from llmforge.quant_module import QuantizedLinear
        from llmforge.utils import load_model

        with tempfile.TemporaryDirectory() as tmp:
            _write_llama_checkpoint(tmp, torch.bfloat16)
            full, _ = load_model(Path(tmp), bits=16)
            with torch.no_grad():
                full_logits = full(torch.tensor([[1, 2, 3]]))
            for bits in (4, 8):
                with redirect_stdout(io.StringIO()) as out:
                    model, _ = load_model(Path(tmp), bits=bits)
                self.assertIn("during load", out.getvalue())
                quantized = [
                    m for m in model.modules() if isinstance(m, QuantizedLinear)
                ]
                plain = [
                    m for m in model.modules()
                    if isinstance(m, nn.Linear) and not isinstance(m, QuantizedLinear)
                ]
                self.assertEqual(len(quantized), 14)  # 7 per layer x 2
                self.assertTrue(all(m.bits == bits for m in quantized))
                self.assertEqual(plain, [])
                # Embedding stays bf16 full precision.
                self.assertEqual(model.model.embed_tokens.weight.dtype, torch.bfloat16)
                with torch.no_grad():
                    logits = model(torch.tensor([[1, 2, 3]]))
                self.assertTrue(torch.isfinite(logits.float()).all())
                rel = (logits.float() - full_logits.float()).abs().max() / (
                    full_logits.float().std() + 1e-6
                )
                self.assertLess(rel.item(), 0.5 if bits == 4 else 0.05)

    def test_load_model_invalid_bits(self):
        import torch

        from llmforge.utils import load_model

        with tempfile.TemporaryDirectory() as tmp:
            _write_llama_checkpoint(tmp, torch.bfloat16)
            for bad in (0, 7, "4"):
                with self.assertRaises(ValueError):
                    load_model(Path(tmp), bits=bad)

    def test_sanitize_transform_falls_back_with_warning(self):
        import torch
        import torch.nn as nn
        from safetensors.torch import save_file

        from llmforge.quant_module import QuantizedLinear
        from llmforge.utils import load_model

        class Tiny(nn.Module):
            def __init__(self, args=None):
                super().__init__()
                self.fc = nn.Linear(32, 32, bias=False)

            def forward(self, x):
                return self.fc(x)

            def sanitize(self, weights):
                # Transforming a tensor cannot stream tensor-by-tensor.
                weights["fc.weight"] = weights["fc.weight"].t().t().contiguous()
                return weights

        class TinyArgs:
            @classmethod
            def from_dict(cls, config):
                return cls()

        with tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(0)
            save_file(
                {"fc.weight": torch.randn(32, 32).contiguous()},
                str(Path(tmp) / "model.safetensors"),
            )
            Path(tmp, "config.json").write_text(json.dumps({"model_type": "tiny"}))
            with redirect_stdout(io.StringIO()) as out:
                model, _ = load_model(
                    Path(tmp),
                    bits=4,
                    get_model_classes=lambda config: (Tiny, TinyArgs),
                )
            self.assertIn("Warning: cannot quantize during load", out.getvalue())
            self.assertIsInstance(model.fc, QuantizedLinear)
            self.assertTrue(torch.isfinite(model(torch.randn(2, 32))).all())


if __name__ == "__main__":
    unittest.main()
