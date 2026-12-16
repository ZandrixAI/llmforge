"""Batched (padded bmm) MoE expert forward must match the per-expert loop.

Prefill-sized routed sets use batched matmuls because the per-expert
F.linear loop is ~40x slower on CPU bf16 for Granite-sized experts
(64-token Granite forward: ~40 s loop vs ~1 s batched). Decode-sized
routed sets keep the loop.
"""
import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("requires torch")

from llmforge.models.streaming_switch import StreamingSwitchGLU
from llmforge.models.switch_layers import SwitchGLU, SwitchMLP


class TestSwitchBatched(unittest.TestCase):
    def _check(self, module):
        torch.manual_seed(0)
        x = torch.randn(1, 50, 64)
        idx = torch.randint(0, 8, (1, 50, 3))
        with torch.no_grad():
            batched = module(x, idx)  # 150 routed pairs -> batched path
            loop = torch.cat(
                [module(x[:, i:i + 1], idx[:, i:i + 1]) for i in range(50)],
                dim=1,
            )
        self.assertTrue(
            torch.allclose(batched, loop, atol=1e-5),
            f"maxdiff {(batched - loop).abs().max().item()}",
        )

    def test_switch_glu_batched_matches_loop(self):
        self._check(SwitchGLU(64, 128, 8, bias=True).eval())

    def test_switch_mlp_batched_matches_loop(self):
        self._check(SwitchMLP(64, 128, 8, bias=True).eval())

    def test_streaming_batched_matches_resident(self):
        torch.manual_seed(0)
        resident = SwitchGLU(64, 128, 8, bias=False).eval()

        def provider(e):
            return (
                resident.gate_proj.weight[e],
                resident.up_proj.weight[e],
                resident.down_proj.weight[e],
            )

        streaming = StreamingSwitchGLU(64, 128, 8, provider).eval()
        x = torch.randn(1, 50, 64)
        idx = torch.randint(0, 8, (1, 50, 3))
        with torch.no_grad():
            self.assertTrue(
                torch.allclose(resident(x, idx), streaming(x, idx), atol=1e-6)
            )


if __name__ == "__main__":
    unittest.main()
