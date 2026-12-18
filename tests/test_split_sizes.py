"""Synthetic CPU tests for audit B4: mlx split(indices) vs torch split(sizes).

mlx ``mx.split(x, indices)`` takes cumulative cut points; torch
``torch.split(x, sizes)`` takes segment sizes that must sum to the dim.
Sites ported with cut points either crash (sizes don't sum) or, for
hunyuan sanitize, silently produce wrong weights. Each test runs the
real module with a tiny config and checks shapes / exact slices.
"""

import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("requires torch")


class TestSplitSizes(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_afm7_fused_linear(self):
        from llmforge.models.afm7 import FusedLinear

        layer = FusedLinear(8, [4, 6, 2])
        with torch.no_grad():
            layer.weight.copy_(torch.arange(96, dtype=torch.float32).reshape(12, 8))
        parts = layer(torch.eye(8))
        self.assertEqual([tuple(p.shape) for p in parts], [(8, 4), (8, 6), (8, 2)])
        # Exact slices: rows 0:4, 4:10, 10:12 of the fused weight, transposed.
        for part, rows in zip(parts, [(0, 4), (4, 10), (10, 12)]):
            torch.testing.assert_close(part, layer.weight[rows[0]:rows[1]].T)

    def test_dbrx_attention(self):
        from llmforge.models import dbrx

        args = dbrx.ModelArgs(
            model_type="dbrx", d_model=16,
            ffn_config={"ffn_hidden_size": 32, "moe_num_experts": 2, "moe_top_k": 1},
            attn_config={"kv_n_heads": 2, "clip_qkv": 10.0, "rope_theta": 10000},
            n_layers=1, n_heads=4, vocab_size=32,
        )
        out = dbrx.Attention(args)(torch.randn(1, 3, 16))
        self.assertEqual(tuple(out.shape), (1, 3, 16))
        self.assertTrue(torch.isfinite(out).all())

    def test_mamba_block(self):
        from llmforge.models import mamba

        args = mamba.ModelArgs(
            model_type="mamba", vocab_size=32, hidden_size=16,
            intermediate_size=32, state_size=4, num_hidden_layers=1,
            conv_kernel=4, use_bias=False, use_conv_bias=True, time_step_rank=2,
        )
        out = mamba.MambaBlock(args)(torch.randn(1, 3, 16), None)
        self.assertEqual(tuple(out.shape), (1, 3, 16))
        self.assertTrue(torch.isfinite(out).all())

    def _check_mamba2_mixer(self, mixer, hidden):
        # Stub _ssm: ssm_attn/segsum has a separate downstream shape bug
        # (masked until now by the B4 crash); here we assert exactly the
        # split sizes B4 controls, then let norm/out_proj run for real.
        seen = {}

        def fake_ssm(hs, B, C, dt, cache, mask=None):
            seen.update(hs=hs.shape[-1], B=B.shape[-1], C=C.shape[-1],
                        dt=dt.shape[-1])
            return hs

        mixer._ssm = fake_ssm
        out = mixer(torch.randn(1, 3, hidden), None)
        bc = mixer.n_groups * mixer.ssm_state_size
        self.assertEqual(seen, {"hs": mixer.intermediate_size, "B": bc,
                                "C": bc, "dt": mixer.num_heads})
        self.assertEqual(tuple(out.shape), (1, 3, hidden))
        self.assertTrue(torch.isfinite(out).all())

    def test_mamba2_block(self):
        from llmforge.models import mamba2

        args = mamba2.ModelArgs(
            model_type="mamba2", num_heads=2, head_dim=8, vocab_size=32,
            hidden_size=16, intermediate_size=16, state_size=4,
            num_hidden_layers=1, layer_norm_epsilon=1e-5, conv_kernel=4,
            n_groups=1, use_bias=False, use_conv_bias=True,
            tie_word_embeddings=True, time_step_limit=(0.001, 100.0),
            time_step_rank="auto",
        )
        self._check_mamba2_mixer(mamba2.Mamba2Block(args, 0), 16)

    def test_falcon_h1_mixer(self):
        from llmforge.models import falcon_h1

        args = falcon_h1.ModelArgs(
            hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            vocab_size=32, head_dim=8, num_attention_heads=2,
            num_key_value_heads=1, mamba_d_ssm=16, mamba_d_head=8,
            mamba_n_heads=2, mamba_d_state=4, mamba_n_groups=1,
        )
        self._check_mamba2_mixer(falcon_h1.FalconH1Mixer(args), 16)

    def test_granitemoehybrid_mixer(self):
        from llmforge.models import granitemoehybrid as g

        args = g.ModelArgs(
            model_type="granitemoehybrid", vocab_size=32, hidden_size=16,
            intermediate_size=32, num_hidden_layers=1,
            max_position_embeddings=64, num_attention_heads=2,
            num_key_value_heads=2, attention_bias=False,
            embedding_multiplier=1.0, attention_multiplier=1.0,
            logits_scaling=1.0, residual_multiplier=1.0,
            layer_types=["mamba"], rms_norm_eps=1e-5, rope_theta=10000.0,
            mamba_n_heads=2, mamba_d_head=8, mamba_proj_bias=False,
            mamba_d_state=4, mamba_d_conv=4, mamba_n_groups=1,
            mamba_conv_bias=True,
        )
        self._check_mamba2_mixer(g.GraniteMoeHybridMamba2Mixer(args), 16)

    def test_nemotron_h_mixer(self):
        from llmforge.models import nemotron_h

        args = nemotron_h.ModelArgs(
            model_type="nemotron_h", vocab_size=32, hidden_size=16,
            intermediate_size=32, num_hidden_layers=1,
            max_position_embeddings=64, num_attention_heads=2,
            num_key_value_heads=2, attention_bias=False, mamba_num_heads=2,
            mamba_head_dim=8, mamba_proj_bias=False, ssm_state_size=4,
            conv_kernel=4, n_groups=1, mlp_bias=False,
            layer_norm_epsilon=1e-5, use_bias=False, use_conv_bias=True,
            time_step_limit=(0.001, 100.0),
        )
        self._check_mamba2_mixer(nemotron_h.NemotronHMamba2Mixer(args), 16)

    def test_hunyuan_sanitize_qkv_and_gate_up(self):
        from types import SimpleNamespace

        from llmforge.models.hunyuan import Model

        # hidden 16, 4 attn heads, 2 kv heads -> n_kv_groups=2, head_dim=4.
        # qkv rows per kv head: 2 q heads + 1 k + 1 v, each head_dim rows.
        model = object.__new__(Model)
        model.args = SimpleNamespace(
            hidden_size=16, num_attention_heads=4, num_key_value_heads=2,
            num_hidden_layers=1, num_experts=0,
        )
        qkv = torch.arange(2 * 4 * 4 * 2, dtype=torch.float32).reshape(32, 2)
        gate_up = torch.arange(8 * 2, dtype=torch.float32).reshape(8, 2)
        out = model.sanitize({
            "model.layers.0.self_attn.qkv_proj.weight": qkv,
            "model.layers.0.mlp.gate_and_up_proj.weight": gate_up,
        })
        grouped = qkv.reshape(2, 4, 4, 2)
        torch.testing.assert_close(
            out["model.layers.0.self_attn.q_proj.weight"],
            grouped[:, :2].flatten(0, 2))
        torch.testing.assert_close(
            out["model.layers.0.self_attn.k_proj.weight"],
            grouped[:, 2:3].flatten(0, 2))
        torch.testing.assert_close(
            out["model.layers.0.self_attn.v_proj.weight"],
            grouped[:, 3:4].flatten(0, 2))
        # Silent case: split(2) made 2-row chunks and zip kept the first
        # two; the halves are 4 rows each.
        torch.testing.assert_close(
            out["model.layers.0.mlp.up_proj.weight"], gate_up[:4])
        torch.testing.assert_close(
            out["model.layers.0.mlp.gate_proj.weight"], gate_up[4:])


if __name__ == "__main__":
    unittest.main()
