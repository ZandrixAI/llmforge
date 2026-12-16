"""Audit criticals batch: RoPE 4D, perplexity, fuse, evaluate, sharding."""
import unittest

try:
    import torch
    import torch.nn as nn
except ImportError:
    raise unittest.SkipTest("requires torch")


class TestScaledRoPE4D(unittest.TestCase):
    def test_yarn_llama3_suscaled_4d(self):
        from llmforge.models.rope_utils import (
            Llama3RoPE, SuScaledRoPE, YarnRoPE,
        )

        x = torch.randn(1, 4, 3, 16)  # B, H, L, D with L != H
        for rope in (
            YarnRoPE(16, scaling_factor=2.0),
            Llama3RoPE(16, scaling_config={"factor": 8.0}),
            SuScaledRoPE(16),
        ):
            y = rope(x, offset=2)
            self.assertEqual(y.shape, x.shape)
            # 4D result equals per-head 3D result
            y3 = rope(x.reshape(4, 3, 16), offset=2).reshape(1, 4, 3, 16)
            self.assertTrue(torch.allclose(y, y3, atol=1e-6))


class TestPerplexity(unittest.TestCase):
    def test_eval_ppl_runs(self):
        from llmforge.perplexity import eval_ppl

        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(50, 50)

            def forward(self, x):
                return self.emb(x)

        ppl, se = eval_ppl(Tiny(), torch.randint(0, 50, (2, 8)), batch_size=2)
        self.assertGreater(ppl, 0)
        with self.assertRaises(ValueError):
            eval_ppl(Tiny(), torch.randint(0, 50, (2, 8)), batch_size=0)


class TestFuseImport(unittest.TestCase):
    def test_fuse_imports(self):
        import llmforge.fuse  # noqa: F401


class TestShardingCopiesWeights(unittest.TestCase):
    class Group:
        def __init__(self, rank, size=2):
            self._rank, self._size = rank, size

        def rank(self):
            return self._rank

        def size(self):
            return self._size

    def test_shard_linear_and_embedding(self):
        from llmforge.sharding import shard_embedding, shard_linear

        linear = nn.Linear(8, 8)
        with torch.no_grad():
            linear.weight.fill_(3.0)
            linear.bias.fill_(7.0)
        col = shard_linear(linear, "all-to-sharded", self.Group(1))
        self.assertEqual(col.weight.shape, (4, 8))
        self.assertTrue(torch.all(col.weight == 3.0))
        self.assertTrue(torch.all(col.bias == 7.0))
        row = shard_linear(linear, "sharded-to-all", self.Group(1))
        self.assertEqual(row.weight.shape, (8, 4))
        self.assertTrue(torch.all(row.weight == 3.0))
        emb = nn.Embedding(8, 4)
        with torch.no_grad():
            emb.weight.copy_(torch.arange(32).reshape(8, 4).float())
        sharded = shard_embedding(emb, self.Group(1))
        self.assertTrue(torch.equal(sharded.weight, emb.weight[4:]))


if __name__ == "__main__":
    unittest.main()
