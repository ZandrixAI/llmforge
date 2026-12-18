import unittest

try:
    import torch
    from llmforge.models.ssm import segsum, ssm_attn
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "torch not installed")
class TestSegsum(unittest.TestCase):
    def test_shape_and_values(self):
        x = torch.tensor([[[1.0, 2.0, 3.0]]])  # (b, h, l)
        y = segsum(x)
        self.assertEqual(tuple(y.shape), (1, 1, 3, 3))
        # y[i, j] = sum of x[j+1..i] for i > j, else 0
        expected = torch.tensor([[[[0.0, 0.0, 0.0],
                                    [2.0, 0.0, 0.0],
                                    [5.0, 3.0, 0.0]]]])
        self.assertTrue(torch.allclose(y, expected))

    def test_masked_bool_and_float(self):
        x = torch.randn(2, 3, 4)
        mask = torch.tensor([[False, True, True, True],
                               [True, True, True, False]])
        y = segsum(x, mask=mask)
        self.assertEqual(tuple(y.shape), (2, 3, 4, 4))
        # Entries touching a masked position are -inf (decay 0 after exp).
        self.assertTrue(torch.isinf(y[0, :, 0, :]).all())
        self.assertTrue(torch.isinf(y[1, :, :, 3]).all())
        y_f = segsum(x, mask=mask.float())
        self.assertTrue(torch.equal(y, y_f))

    def _inputs(self, seq, seed=0):
        g = torch.Generator().manual_seed(seed)
        b, h, dh, ng, d = 1, 4, 8, 2, 16
        return [
            torch.randn(b, seq, h, dh, generator=g),
            torch.randn(h, generator=g) * 0.1,
            torch.randn(b, seq, ng, d, generator=g),
            torch.randn(b, seq, ng, d, generator=g),
            torch.randn(h, generator=g),
            torch.randn(b, seq, h, generator=g),
            torch.randn(h, generator=g),
        ]

    def test_ssm_attn_unmasked_finite(self):
        y, state = ssm_attn(*self._inputs(4))
        self.assertEqual(tuple(y.shape), (1, 4, 4, 8))
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(torch.isfinite(state).all())

    def test_ssm_attn_left_pad_matches_trimmed(self):
        args = self._inputs(6)
        y, state = ssm_attn(*[a[:, 2:] if a.dim() >= 3 else a for a in args])
        mask = torch.tensor([[False, False, True, True, True, True]])
        y_m, state_m = ssm_attn(*args, mask=mask)
        self.assertTrue(torch.allclose(y, y_m[:, 2:], atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(state, state_m, atol=1e-4, rtol=1e-4))

    def test_ssm_attn_right_pad_matches_trimmed(self):
        args = self._inputs(6)
        y, state = ssm_attn(*[a[:, :4] if a.dim() >= 3 else a for a in args])
        mask = torch.tensor([[True, True, True, True, False, False]])
        y_m, state_m = ssm_attn(*args, mask=mask, lengths=torch.tensor([4]))
        self.assertTrue(torch.allclose(y, y_m[:, :4], atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(state, state_m, atol=1e-4, rtol=1e-4))


    def test_mamba2_block_real_ssm(self):
        from llmforge.models import mamba2

        args = mamba2.ModelArgs(
            model_type="mamba2", num_heads=2, head_dim=8, vocab_size=32,
            hidden_size=16, intermediate_size=16, state_size=4,
            num_hidden_layers=1, layer_norm_epsilon=1e-5, conv_kernel=4,
            n_groups=1, use_bias=False, use_conv_bias=True,
            tie_word_embeddings=True, time_step_limit=(0.001, 100.0),
            time_step_rank="auto",
        )
        out = mamba2.Mamba2Block(args, 0)(torch.randn(1, 3, 16), None)
        self.assertEqual(tuple(out.shape), (1, 3, 16))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
