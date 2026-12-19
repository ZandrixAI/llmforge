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


    def _recurrence(self, args, state=None):
        # Independent step-by-step reference. Head i belongs to
        # group i // (h // g), the mamba2 grouping.
        from llmforge.models.ssm import compute_dt

        x, A_log, B, C, D, dt, dt_bias = args
        b, l, h, dh = x.shape
        g, d = B.shape[2], B.shape[3]
        dtc = compute_dt(dt, dt_bias, (0.001, 100.0))
        A = -torch.exp(A_log)
        S = torch.zeros(b, h, dh, d) if state is None else state.clone()
        ys = []
        for i in range(l):
            decay = torch.exp(dtc[:, i] * A)
            Br = B[:, i].repeat_interleave(h // g, dim=1)
            Cr = C[:, i].repeat_interleave(h // g, dim=1)
            S = S * decay[:, :, None, None] + (
                dtc[:, i, :, None] * x[:, i]
            )[:, :, :, None] * Br[:, :, None, :]
            ys.append(
                torch.einsum("bhpd,bhd->bhp", S, Cr) + x[:, i] * D[None, :, None]
            )
        return torch.stack(ys, 1), S

    def test_matches_recurrence_grouped_heads(self):
        # h=4, g=2 in _inputs: repeats=2 with more than one group.
        # Expanding B/C with repeat() instead of repeat_interleave()
        # paired heads with the wrong group and was off by ~16 here.
        args = self._inputs(7)
        for step in (256, 2, 3):
            y, state = ssm_attn(*args, step=step)
            y_r, state_r = self._recurrence(args)
            self.assertTrue(torch.allclose(y, y_r, atol=1e-4), step)
            self.assertTrue(torch.allclose(state, state_r, atol=1e-4), step)

    def test_masked_with_initial_state_matches_trimmed(self):
        args = self._inputs(6)
        _, state0 = ssm_attn(*args)
        state0 = state0 * 0.5
        y, state = ssm_attn(
            *[a[:, 2:] if a.dim() >= 3 else a for a in args], state=state0
        )
        mask = torch.tensor([[False, False, True, True, True, True]])
        y_m, state_m = ssm_attn(*args, mask=mask, state=state0)
        self.assertTrue(torch.allclose(y, y_m[:, 2:], atol=1e-4))
        self.assertTrue(torch.allclose(state, state_m, atol=1e-4))

        y4, state4 = ssm_attn(
            *[a[:, :4] if a.dim() >= 3 else a for a in args], state=state0
        )
        mask_r = torch.tensor([[True, True, True, True, False, False]])
        y_r, state_r = ssm_attn(
            *args, mask=mask_r, lengths=torch.tensor([4]), state=state0
        )
        self.assertTrue(torch.allclose(y4, y_r[:, :4], atol=1e-4))
        self.assertTrue(torch.allclose(state4, state_r, atol=1e-4))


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
