"""Chunked prefill / prompt-cache reuse must match a full forward.

Regression: with a non-empty KV cache and N > 1 new tokens, the mask
used to be the string "causal", which SDPA applies top-left aligned,
masking out most of the cached prefix. Found while benchmarking MMLU
with a shared few-shot prefix cache (logit maxdiff ~18).
"""
import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("requires torch")

from llmforge.models.cache import KVCache, make_prompt_cache, trim_prompt_cache
from llmforge.models.qwen3 import Model, ModelArgs


def tiny_model():
    torch.manual_seed(0)
    args = ModelArgs(
        model_type="qwen3",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=256,
        num_key_value_heads=2,
        max_position_embeddings=512,
        rope_theta=10000.0,
        head_dim=16,
        tie_word_embeddings=True,
    )
    model = Model(args)
    model.eval()
    return model


class TestChunkedPrefillMask(unittest.TestCase):
    def test_chunked_matches_full(self):
        model = tiny_model()
        ids = torch.randint(0, 256, (1, 40))
        with torch.no_grad():
            full = model(ids, cache=make_prompt_cache(model))
            cache = make_prompt_cache(model)
            model(ids[:, :25], cache=cache)
            chunked = model(ids[:, 25:], cache=cache)
        self.assertTrue(
            torch.allclose(full[:, 25:], chunked, atol=1e-5),
            f"maxdiff {(full[:, 25:] - chunked).abs().max().item()}",
        )

    def test_trim_and_reuse_matches_full(self):
        model = tiny_model()
        prefix = torch.randint(0, 256, (1, 25))
        q1 = torch.randint(0, 256, (1, 10))
        q2 = torch.randint(0, 256, (1, 12))
        with torch.no_grad():
            cache = make_prompt_cache(model)
            model(prefix, cache=cache)
            model(q1, cache=cache)
            trim_prompt_cache(cache, q1.shape[1])
            reused = model(q2, cache=cache)
            full = model(torch.cat([prefix, q2], dim=1),
                         cache=make_prompt_cache(model))
        self.assertTrue(
            torch.allclose(full[:, 25:], reused, atol=1e-5),
            f"maxdiff {(full[:, 25:] - reused).abs().max().item()}",
        )

    def test_mask_with_offset_is_explicit(self):
        cache = KVCache()
        k = torch.randn(1, 2, 10, 16)
        cache.update_and_fetch(k, k)
        mask = cache.make_mask(5, return_array=False, window_size=None)
        self.assertIsInstance(mask, torch.Tensor)
        self.assertEqual(tuple(mask.shape), (5, 15))
        # First new query (position 10) may attend to keys 0..10.
        self.assertTrue(bool(mask[0, 10]))
        self.assertFalse(bool(mask[0, 11]))


if __name__ == "__main__":
    unittest.main()
