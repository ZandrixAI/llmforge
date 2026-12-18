import unittest

try:
    import torch
    import torch.nn as nn
    from llmforge.models.bitlinear_layers import BitLinear, bitnet_quantize
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "torch not installed")
class TestBitLinear(unittest.TestCase):
    def test_unpack_and_scale(self):
        layer = BitLinear(3, 5, bias=False)  # out not divisible by 4
        # Rows: [1,0,-1], [-1,-1,1], [0,0,0], [1,1,1], [-1,0,1]
        ternary = torch.tensor([[1., 0, -1], [-1, -1, 1], [0, 0, 0],
                                [1, 1, 1], [-1, 0, 1]])
        codes = (ternary + 1).to(torch.uint8)
        packed = torch.zeros(2, 3, dtype=torch.uint8)
        for i in range(5):
            packed[i // 4] |= codes[i] << (2 * (i % 4))
        with torch.no_grad():
            layer.weight.copy_(packed)
            layer.weight_scale.copy_(torch.tensor([0.5]))
        x = torch.eye(3)
        out = layer(x)
        self.assertEqual(tuple(out.shape), (3, 5))
        self.assertTrue(torch.allclose(out, x @ (ternary * 0.5).T))

    def test_invert_weight_scales(self):
        layer = BitLinear(2, 4, bias=False, invert_weight_scales=True)
        with torch.no_grad():
            layer.weight.fill_(0b10101010)  # every code 2 -> +1
            layer.weight_scale.copy_(torch.tensor([4.0]))  # stored inverse
        out = layer(torch.tensor([[1.0, 1.0]]))
        self.assertTrue(torch.allclose(out, torch.full((1, 4), 0.5)))

    def test_bitnet_quantize_copies_weights_and_bias(self):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 4))
        orig = [m.weight.detach().clone() for m in model]
        bias = model[0].bias.detach().clone()
        bitnet_quantize(model, {})
        self.assertIsInstance(model[0], BitLinear)
        out = model(torch.randn(2, 8))
        self.assertEqual(tuple(out.shape), (2, 4))
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.allclose(model[0].bias, bias))
        # Quantized weight is ternary * absmean, not zeroed.
        w = model[0].dequantize_weight()
        self.assertGreater(w.abs().sum().item(), 0)
        scale = orig[0].abs().mean()
        expected = (orig[0] / scale).round().clamp(-1, 1) * scale
        self.assertTrue(torch.allclose(w, expected, atol=1e-6))

    def test_modules_to_not_convert(self):
        model = nn.Sequential(nn.Linear(4, 4))
        bitnet_quantize(model, {"modules_to_not_convert": ["0"]})
        self.assertIsInstance(model[0], nn.Linear)
        self.assertNotIsInstance(model[0], BitLinear)

    def test_weight_scale_in_state_dict(self):
        layer = BitLinear(4, 4)
        self.assertIn("weight_scale", layer.state_dict())
        other = BitLinear(4, 4)
        with torch.no_grad():
            layer.weight_scale.copy_(torch.tensor([0.25]))
        other.load_state_dict(layer.state_dict())
        self.assertEqual(other.weight_scale.item(), 0.25)

    def test_bitnet_model_forward(self):
        from llmforge.models import bitnet
        args = bitnet.ModelArgs(
            model_type="bitnet", hidden_size=16, num_hidden_layers=1,
            intermediate_size=32, num_attention_heads=2,
            num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=32,
        )
        out = bitnet.Model(args)(torch.tensor([[1, 2, 3]]))
        self.assertEqual(tuple(out.shape), (1, 3, 32))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
