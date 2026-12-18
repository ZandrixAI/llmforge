import os
import tempfile
import unittest

try:
    import torch
    from llmforge.generate import maybe_quantize_kv_cache
    from llmforge.models.cache import (
        KVCache,
        QuantizedKVCache,
        load_prompt_cache,
        save_prompt_cache,
        trim_prompt_cache,
    )
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "torch not installed")
class TestQuantizedKV(unittest.TestCase):
    def test_kvcache_to_quantized(self):
        cache = KVCache()
        k = torch.randn(1, 2, 10, 64)
        cache.update_and_fetch(k, k)
        q = cache.to_quantized(group_size=32, bits=8)
        self.assertIsInstance(q, QuantizedKVCache)
        self.assertEqual(q.offset, 10)
        dk, dv = q.update_and_fetch(torch.randn(1, 2, 1, 64),
                                    torch.randn(1, 2, 1, 64))
        self.assertEqual(tuple(dk.shape), (1, 2, 11, 64))
        # 8-bit round trip of the original keys is close.
        self.assertLess((dk[:, :, :10] - k).abs().max().item(), 0.05)

    def test_maybe_quantize_kv_cache_fires(self):
        cache = [KVCache(), KVCache()]
        for c in cache:
            x = torch.randn(1, 2, 4, 64)
            c.update_and_fetch(x, x)
        maybe_quantize_kv_cache(cache, 0, 64, 8)
        self.assertTrue(all(isinstance(c, QuantizedKVCache) for c in cache))

    def test_save_load_roundtrip(self):
        cache = [QuantizedKVCache(bits=4, group_size=32) for _ in range(2)]
        for c in cache:
            x = torch.randn(1, 2, 10, 32)
            c.update_and_fetch(x, x)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cache.safetensors")
            save_prompt_cache(path, cache)
            loaded = load_prompt_cache(path)
        self.assertEqual(loaded[0].bits, 4)
        self.assertEqual(loaded[0].group_size, 32)
        for c, lc in zip(cache, loaded):
            self.assertEqual(c.offset, lc.offset)
            for side in range(2):
                for i in range(3):
                    self.assertTrue(torch.equal(c.state[side][i],
                                                lc.state[side][i]))

    def test_trim_and_mask(self):
        cache = [QuantizedKVCache(bits=8, group_size=32)]
        x = torch.randn(1, 2, 10, 32)
        cache[0].update_and_fetch(x, x)
        self.assertEqual(trim_prompt_cache(cache, 7), 7)
        self.assertEqual(cache[0].offset, 3)
        dk, _ = cache[0].update_and_fetch(torch.randn(1, 2, 1, 32),
                                          torch.randn(1, 2, 1, 32))
        self.assertEqual(tuple(dk.shape), (1, 2, 4, 32))
        mask = cache[0].make_mask(2)
        self.assertEqual(tuple(mask.shape), (2, 6))

    def test_group_size_must_divide_head_dim(self):
        cache = QuantizedKVCache(bits=8, group_size=64)
        with self.assertRaises(ValueError):
            cache.update_and_fetch(torch.randn(1, 2, 3, 32),
                                   torch.randn(1, 2, 3, 32))

    def test_invalid_bits(self):
        with self.assertRaises(ValueError):
            QuantizedKVCache(bits=16)
        with self.assertRaises(ValueError):
            QuantizedKVCache(bits=1)

    def test_dtype_preserved(self):
        cache = QuantizedKVCache(bits=8, group_size=32)
        x = torch.randn(1, 2, 4, 32, dtype=torch.bfloat16)
        dk, dv = cache.update_and_fetch(x, x)
        self.assertEqual(dk.dtype, torch.bfloat16)
        self.assertEqual(dv.dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
