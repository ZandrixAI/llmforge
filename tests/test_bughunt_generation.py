import unittest
try:
    import torch
    from torch import nn
except ImportError:
    torch = None

@unittest.skipIf(torch is None, "torch required")
class TestBughuntGeneration(unittest.TestCase):
    def test_frequency_penalty_counts_repeats(self):
        from llmforge.sample_utils import make_frequency_penalty
        out = make_frequency_penalty(1.0)(torch.tensor([2, 2, 2]), torch.zeros(1, 5))
        self.assertEqual(out[0, 2].item(), -3.0)

    def test_generate_step_rejects_bad_bounds(self):
        from llmforge.generate import generate_step
        model = nn.Identity()
        with self.assertRaises(ValueError):
            next(generate_step(torch.tensor([1, 2]), model, prefill_step_size=0))
        with self.assertRaises(ValueError):
            next(generate_step(torch.tensor([1, 2]), model, max_tokens=-2))

    def test_speculative_rejects_bad_bounds(self):
        from llmforge.generate import speculative_generate_step
        model = nn.Identity()
        with self.assertRaises(ValueError):
            next(speculative_generate_step(torch.tensor([1]), model, model, num_draft_tokens=-1))
        with self.assertRaises(ValueError):
            next(speculative_generate_step(torch.tensor([1]), model, model, max_tokens=-2))

    def test_input_embeddings_detection(self):
        from llmforge.utils import does_model_support_input_embeddings
        class M(nn.Module):
            def forward(self, x, cache=None, input_embeddings=None):
                return x
        self.assertTrue(does_model_support_input_embeddings(M()))
        self.assertFalse(does_model_support_input_embeddings(None))
        self.assertFalse(does_model_support_input_embeddings(nn.Linear(2, 2)))

    def test_batch_insert_length_mismatch(self):
        from llmforge.generate import BatchGenerator
        class M(nn.Module):
            layers = []
            def forward(self, x, cache=None):
                return torch.zeros(x.shape[0], x.shape[1], 8)
        gen = BatchGenerator(M())
        with self.assertRaises(ValueError):
            gen.insert([[1, 2], [3, 4]], max_tokens=[5])

    def test_rl_memory_exact_match_only(self):
        from llmforge.rl import MemoryDB
        db = MemoryDB(":memory:")
        db.store("What is the capital city of France?", "Paris is the capital.", "plain", 0.9)
        db.store("Tell me about capital punishment laws", "Capital punishment info.", "plain", 0.95)
        self.assertEqual(db.get_best("what is the capital city of France?"), "Paris is the capital.")
        self.assertIsNone(db.get_best("What is the capital of France?"))
        db.close()

if __name__ == "__main__":
    unittest.main()
