"""Synthetic CPU tests for the channels-first Conv1d fix (audit B3).

The model code works channels-last, (batch, seq, channels), while
nn.Conv1d expects (batch, channels, seq). Several mixers passed the
channels-last tensor straight in. That crashes whenever
seq + kernel - 1 != channels, and silently convolves across channels
when seq + kernel - 1 == channels. Each test below runs both shapes
and compares against a manual channels-first reference.
"""

import unittest

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    raise unittest.SkipTest("requires torch")


def reference_conv(conv, x_channels_last, silu=True):
    """Depthwise conv the way the checkpoint weights intend it."""
    out = F.conv1d(
        x_channels_last.transpose(1, 2),
        conv.weight,
        conv.bias,
        groups=conv.groups,
    ).transpose(1, 2)
    return F.silu(out) if silu else out


def pad_left(x, kernel):
    return F.pad(x, (0, 0, kernel - 1, 0))


class TestConv1dChannelsFirst(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def check(self, run, conv, channels, kernel, silu=True):
        # seq=3 crashes pre-fix; seq = channels-kernel+1 is the silent
        # case where the old code convolved across channels.
        for seq in (3, channels - kernel + 1):
            x = torch.randn(1, seq, channels)
            out, conv_input = run(x)
            expected = reference_conv(conv, conv_input, silu=silu)
            self.assertEqual(out.shape, (1, seq, channels))
            torch.testing.assert_close(out, expected)

    def test_kimi_linear_short_conv(self):
        from llmforge.models.kimi_linear import ShortConv1d

        module = ShortConv1d(channels=8, kernel_size=4)
        self.check(
            lambda x: (module(x, None, None, None)[0], pad_left(x, 4)),
            module.conv, 8, 4,
        )

    def test_lfm2_short_conv(self):
        from llmforge.models.lfm2 import ModelArgs, ShortConv

        args = ModelArgs(
            model_type="lfm2", vocab_size=32, hidden_size=8,
            num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=2, max_position_embeddings=64,
            norm_eps=1e-5, conv_bias=True, conv_L_cache=4, block_dim=8,
            block_ff_dim=16, block_multiple_of=8,
            block_ffn_dim_multiplier=1.0, block_auto_adjust_ff_dim=False,
            full_attn_idxs=[],
        )
        self._check_lfm(ShortConv(args, 0))

    def test_lfm2_moe_short_conv(self):
        from llmforge.models.lfm2_moe import ModelArgs, ShortConv

        args = ModelArgs(
            model_type="lfm2_moe", vocab_size=32, hidden_size=8,
            intermediate_size=16, moe_intermediate_size=16,
            num_hidden_layers=1, num_experts=2, num_experts_per_tok=1,
            norm_topk_prob=True, num_attention_heads=2,
            num_key_value_heads=2, max_position_embeddings=64,
            use_expert_bias=False, num_dense_layers=1, norm_eps=1e-5,
            conv_bias=True, conv_L_cache=4, full_attn_idxs=[],
        )
        self._check_lfm(ShortConv(args, 0))

    def _check_lfm(self, module):
        # B = C = 1, x chunk = identity, out_proj = identity, so the
        # module output is exactly the conv output (no silu here).
        with torch.no_grad():
            module.in_proj.weight.zero_()
            module.in_proj.weight[16:24] = torch.eye(8)
            module.in_proj.bias.copy_(
                torch.cat([torch.ones(16), torch.zeros(8)])
            )
            module.out_proj.weight.copy_(torch.eye(8))
            module.out_proj.bias.zero_()
        self.check(
            lambda x: (module(x), pad_left(x, 4)),
            module.conv, 8, 4, silu=False,
        )

    def test_nemotron_h_conv(self):
        from llmforge.models.nemotron_h import ModelArgs, NemotronHMamba2Mixer

        args = ModelArgs(
            model_type="nemotron_h", vocab_size=32, hidden_size=16,
            intermediate_size=32, num_hidden_layers=1,
            max_position_embeddings=64, num_attention_heads=2,
            num_key_value_heads=2, attention_bias=False, mamba_num_heads=2,
            mamba_head_dim=4, mamba_proj_bias=False, ssm_state_size=4,
            conv_kernel=4, n_groups=1, mlp_bias=False,
            layer_norm_epsilon=1e-5, use_bias=False, use_conv_bias=True,
        )
        mixer = NemotronHMamba2Mixer(args)  # conv_dim = 8 + 2*1*4 = 16
        self.check(
            lambda x: (mixer._conv(x, None, None), pad_left(x, 4)),
            mixer.conv1d, 16, 4,
        )

    def test_plamo2_conv(self):
        from llmforge.models.plamo2 import Mamba, ModelArgs

        args = ModelArgs(
            hidden_size=16, mamba_num_heads=2, hidden_size_per_head=4,
            mamba_d_state=4, mamba_d_conv=4,
        )
        mixer = Mamba(args)  # intermediate_size = 2 * 4 = 8
        self.check(
            lambda x: (mixer._conv(x, None, None), pad_left(x, 4)),
            mixer.conv1d, 8, 4,
        )

    def test_jamba_mixer(self):
        from llmforge.models.jamba import JambaMambaMixer, ModelArgs

        args = ModelArgs(
            model_type="jamba", hidden_size=8, intermediate_size=16,
            num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=2, attn_layer_offset=0, attn_layer_period=2,
            expert_layer_offset=0, expert_layer_period=2, mamba_d_conv=4,
            mamba_d_state=4, mamba_expand=2, num_experts=2,
            num_experts_per_tok=1, rms_norm_eps=1e-5,
            max_position_embeddings=64, vocab_size=32,
        )
        mixer = JambaMambaMixer(args)  # conv channels = 2 * 8 = 16
        captured = {}
        mixer.conv1d.register_forward_hook(
            lambda _m, _i, out: captured.update(out=out)
        )

        def run(x):
            # x here is the conv input channels (16), fed via in_proj:
            # build hidden input whose in_proj x-chunk we can recompute.
            hidden = torch.randn(1, x.shape[1], 8)
            proj_x, _z = mixer.in_proj(hidden).chunk(2, dim=-1)
            mixer(hidden, None)
            return captured["out"].transpose(1, 2), pad_left(proj_x, 4)

        # The hook sees the raw Conv1d output; transposing it back is
        # what the caller must effectively do before silu/ssm.
        self.check(run, mixer.conv1d, 16, 4, silu=False)

    def test_qwen3_5_gated_delta(self):
        from llmforge.models.qwen3_5 import GatedDeltaNet, TextModelArgs

        args = TextModelArgs(
            hidden_size=16, num_attention_heads=2, linear_num_value_heads=1,
            linear_num_key_heads=1, linear_key_head_dim=4,
            linear_value_head_dim=4, linear_conv_kernel_dim=4,
        )
        module = GatedDeltaNet(args)  # conv_dim = 4*2 + 4 = 12
        captured = {}
        module.conv1d.register_forward_hook(
            lambda _m, _i, out: captured.update(out=out)
        )

        def run(x):
            hidden = torch.randn(1, x.shape[1], 16)
            qkv = module.in_proj_qkv(hidden)
            module.eval()
            with torch.no_grad():
                module(hidden)
            return captured["out"].transpose(1, 2), pad_left(qkv, 4)

        self.check(run, module.conv1d, 12, 4, silu=False)

    def test_qwen3_next_gated_delta(self):
        from llmforge.models.qwen3_next import ModelArgs, Qwen3NextGatedDeltaNet

        args = ModelArgs(
            model_type="qwen3_next", hidden_size=16, num_hidden_layers=1,
            intermediate_size=32, num_attention_heads=2,
            linear_num_value_heads=1, linear_num_key_heads=1,
            linear_key_head_dim=4, linear_value_head_dim=4,
            linear_conv_kernel_dim=4, num_experts=2, num_experts_per_tok=1,
            decoder_sparse_step=1, shared_expert_intermediate_size=16,
            mlp_only_layers=[], moe_intermediate_size=16, rms_norm_eps=1e-6,
            vocab_size=32, num_key_value_heads=2, rope_theta=10000.0,
            partial_rotary_factor=0.25, max_position_embeddings=64,
            head_dim=8,
        )
        module = Qwen3NextGatedDeltaNet(args)  # conv_dim = 12
        captured = {}
        module.conv1d.register_forward_hook(
            lambda _m, _i, out: captured.update(out=out)
        )

        def run(x):
            seq = x.shape[1]
            hidden = torch.randn(1, seq, 16)
            q, k, v, _z, _b, _a = module.fix_query_key_value_ordering(
                module.in_proj_qkvz(hidden), module.in_proj_ba(hidden)
            )
            mixed_qkv = torch.cat(
                [q.reshape(1, seq, -1), k.reshape(1, seq, -1),
                 v.reshape(1, seq, -1)],
                dim=-1,
            )
            module.eval()
            with torch.no_grad():
                module(hidden)
            return captured["out"].transpose(1, 2), pad_left(mixed_qkv, 4)

        self.check(run, module.conv1d, 12, 4, silu=False)


if __name__ == "__main__":
    unittest.main()
