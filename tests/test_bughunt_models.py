import tempfile, unittest
from pathlib import Path
try:
    import torch
except ImportError:
    raise unittest.SkipTest("requires torch")

class TestModelEdges(unittest.TestCase):
    def test_recurrent_gemma_rmsnorm(self):
        from llmforge.models.recurrent_gemma import RMSNorm
        out = RMSNorm(8)(torch.randn(2, 3, 8))
        self.assertEqual(out.shape, (2, 3, 8))
        self.assertTrue(torch.isfinite(out).all())

    def test_prompt_cache_round_trip_isolated(self):
        from llmforge.models.cache import KVCache, load_prompt_cache, save_prompt_cache
        cache = KVCache()
        k = torch.randn(1, 2, 3, 4); v = torch.randn(1, 2, 3, 4)
        cache.update_and_fetch(k, v)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "cache.safetensors")
            save_prompt_cache(path, [cache])
            loaded = load_prompt_cache(path)
        self.assertEqual(loaded[0].offset, 3)

    def test_kimi_layers_property(self):
        import inspect
        from llmforge.models import kimi_k25
        src = inspect.getsource(kimi_k25.Model.layers.fget)
        self.assertIn(".layers", src)
        self.assertNotIn("pipeline_layers", src)

    def test_gguf_kproj_uses_kv_heads(self):
        import inspect
        from llmforge import gguf
        src = inspect.getsource(gguf)
        self.assertIn('config.get(\n                        "num_key_value_heads"', src)

if __name__ == "__main__":
    unittest.main()
