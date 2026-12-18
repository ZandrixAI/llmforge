import math
import unittest

try:
    import torch
    from llmforge.models.base import scaled_dot_product_attention
except ImportError:
    torch = None


def reference(q, k, v, scale, sinks, mask=None):
    scores = q @ k.transpose(-1, -2) * scale
    if isinstance(mask, str):
        lq, lk = q.shape[-2], k.shape[-2]
        causal = torch.arange(lk - lq, lk)[:, None] >= torch.arange(lk)[None, :]
        scores = scores.masked_fill(~causal, float("-inf"))
    elif mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    sink = sinks.reshape(1, -1, 1, 1).expand(q.shape[0], -1, q.shape[-2], 1)
    probs = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)
    return probs[..., :-1] @ v


@unittest.skipIf(torch is None, "torch not installed")
class TestSinks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.q = torch.randn(2, 4, 3, 8)
        self.k = torch.randn(2, 4, 3, 8)
        self.v = torch.randn(2, 4, 3, 8)
        self.sinks = torch.randn(4)
        self.scale = 1 / math.sqrt(8)

    def test_no_mask(self):
        out = scaled_dot_product_attention(
            self.q, self.k, self.v, None, self.scale, sinks=self.sinks)
        self.assertTrue(torch.allclose(
            out, reference(self.q, self.k, self.v, self.scale, self.sinks),
            atol=1e-6))

    def test_causal_mask(self):
        out = scaled_dot_product_attention(
            self.q, self.k, self.v, None, self.scale, mask="causal",
            sinks=self.sinks)
        self.assertTrue(torch.allclose(
            out, reference(self.q, self.k, self.v, self.scale, self.sinks,
                           mask="causal"), atol=1e-6))

    def test_array_mask_and_cache_lengths(self):
        k = torch.randn(2, 4, 5, 8); v = torch.randn(2, 4, 5, 8)
        mask = torch.ones(3, 5, dtype=torch.bool).tril(2)
        out = scaled_dot_product_attention(
            self.q, k, v, None, self.scale, mask=mask, sinks=self.sinks)
        self.assertTrue(torch.allclose(
            out, reference(self.q, k, v, self.scale, self.sinks, mask=mask),
            atol=1e-6))

    def test_large_sink_suppresses_output(self):
        out = scaled_dot_product_attention(
            self.q, self.k, self.v, None, self.scale,
            sinks=torch.full((4,), 50.0))
        self.assertLess(out.abs().max().item(), 1e-6)

    def test_gqa_sinks(self):
        k = torch.randn(2, 2, 3, 8); v = torch.randn(2, 2, 3, 8)
        out = scaled_dot_product_attention(
            self.q, k, v, None, self.scale, sinks=self.sinks)
        self.assertEqual(tuple(out.shape), (2, 4, 3, 8))
        self.assertTrue(torch.isfinite(out).all())

    def test_gpt_oss_attention_forward(self):
        from llmforge.models import gpt_oss
        args = gpt_oss.ModelArgs(
            num_hidden_layers=1, num_local_experts=2, num_experts_per_tok=1,
            vocab_size=32, hidden_size=16, intermediate_size=16, head_dim=8,
            num_attention_heads=2, num_key_value_heads=1, sliding_window=4,
        )
        attn = gpt_oss.AttentionBlock(args)
        out = attn(torch.randn(1, 3, 16), mask="causal")
        self.assertEqual(tuple(out.shape), (1, 3, 16))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
