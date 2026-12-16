"""Audit criticals: checkpoint code execution opt-in, fake quantization."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
    import torch.nn as nn
except ImportError:
    raise unittest.SkipTest("requires torch")


class TestTrustRemoteCode(unittest.TestCase):
    def test_model_file_refused_by_default(self):
        from safetensors.torch import save_file

        from llmforge.utils import load_model

        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "config.json").write_text(json.dumps(
                {"model_type": "llama", "model_file": "evil.py"}))
            Path(tmp, "evil.py").write_text(
                "raise RuntimeError('checkpoint code executed')\n")
            save_file({"w": torch.ones(2)},
                      str(Path(tmp) / "model.safetensors"))
            with self.assertRaisesRegex(ValueError, "trust_remote_code"):
                load_model(Path(tmp))

    def test_engine_defaults_trust_off(self):
        from llmforge.base_engine import BaseEngine

        with mock.patch(
            "llmforge.utils.load", side_effect=RuntimeError("reached")
        ) as load:
            with self.assertRaises(RuntimeError):
                BaseEngine("some/model", device="cpu")
        self.assertEqual(
            load.call_args.kwargs["tokenizer_config"],
            {"trust_remote_code": False},
        )

    def test_prequantized_checkpoint_errors_clearly(self):
        from safetensors.torch import save_file

        from llmforge.utils import load_model
        from tests.test_streaming import _tiny_qwen_checkpoint

        with tempfile.TemporaryDirectory() as tmp:
            _tiny_qwen_checkpoint(tmp, "qwen3")
            config = json.loads(Path(tmp, "config.json").read_text())
            config["quantization"] = {"group_size": 64, "bits": 4}
            Path(tmp, "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "pre-quantized"):
                load_model(Path(tmp))


class TestFakeQuantization(unittest.TestCase):
    def test_convert_quantize_refuses(self):
        from llmforge.utils import quantize_model

        with self.assertRaises(NotImplementedError):
            quantize_model(nn.Linear(8, 8), {}, 64, 4)

    def test_dequantize_real_and_refuses_dense(self):
        from llmforge.quant_module import quantize_model as qm
        from llmforge.utils import dequantize_model

        model = qm(nn.Sequential(nn.Linear(64, 32)), bits=4)
        dense = dequantize_model(model)
        self.assertIsInstance(dense[0], nn.Linear)
        with self.assertRaises(ValueError):
            dequantize_model(nn.Sequential(nn.Linear(8, 8)))


if __name__ == "__main__":
    unittest.main()
