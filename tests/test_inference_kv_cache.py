import importlib.util as _ilu
import unittest as _unittest

if _ilu.find_spec("torch") is None:
    raise _unittest.SkipTest("requires torch")

import unittest

import torch
import torch.nn as nn

from llmforge.inference import InferenceEngine

VOCAB = 32
EOS = 31


class RecordingModel(nn.Module):
    """Deterministic stand-in model that records every forward's shape.

    The next token is always (last input token + 1) % VOCAB, so greedy
    output is predictable without any weights.
    """

    def __init__(self, fixed_next=None):
        super().__init__()
        self.shapes = []
        self.caches = []
        self.fixed_next = fixed_next

    def make_cache(self):
        return [object()]

    def forward(self, input_ids, cache=None):
        self.shapes.append(tuple(input_ids.shape))
        self.caches.append(cache)
        batch, seq = input_ids.shape
        logits = torch.full((batch, seq, VOCAB), -10.0)
        for b in range(batch):
            for s in range(seq):
                if self.fixed_next is not None:
                    nxt = self.fixed_next
                else:
                    nxt = (int(input_ids[b, s]) + 1) % VOCAB
                logits[b, s, nxt] = 10.0
        return logits


class StubTokenizer:
    def __init__(self, prompt_ids):
        self.prompt_ids = prompt_ids
        self.decode_calls = []

    def encode(self, text, add_special_tokens=True):
        return list(self.prompt_ids)

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        return "chat prompt"

    def decode(self, ids, skip_special_tokens=True):
        self.decode_calls.append(list(ids))
        return "".join(chr(ord("a") + i) for i in ids)


def make_engine(model, prompt_ids):
    # Bypass __init__ (which loads a real model); generate/chat only
    # need model, tokenizer, device and eos_token_ids.
    engine = object.__new__(InferenceEngine)
    engine.model = model
    engine.tokenizer = StubTokenizer(prompt_ids)
    engine.device = "cpu"
    engine.eos_token_ids = {EOS}
    return engine


class TestInferenceKVCache(unittest.TestCase):
    def test_generate_forwards_one_token_per_step_after_prefill(self):
        model = RecordingModel()
        engine = make_engine(model, [1, 2, 3, 4, 5])

        text = engine.generate("hello", max_tokens=4, temperature=0)

        # Prefill covers all but the last prompt token; every forward
        # after that is a single token served from the KV cache. The
        # old implementation re-ran the whole growing sequence, which
        # would show up here as (1, 5), (1, 6), (1, 7), ...
        self.assertEqual(model.shapes[0], (1, 4))
        self.assertTrue(
            all(shape == (1, 1) for shape in model.shapes[1:]),
            f"expected single-token steps after prefill, got {model.shapes}",
        )
        # A real prompt cache is passed to every forward.
        self.assertTrue(all(cache is not None for cache in model.caches))
        # Greedy chain from prompt token 5: 6, 7, 8, 9, decoded in one
        # call over the full id list (not per-token concatenation).
        self.assertEqual(engine.tokenizer.decode_calls, [[6, 7, 8, 9]])
        self.assertEqual(text, "ghij")

    def test_chat_forwards_one_token_per_step_after_prefill(self):
        model = RecordingModel()
        engine = make_engine(model, [10, 11, 12])

        text = engine.chat(
            [{"role": "user", "content": "hi"}], max_tokens=3, temperature=0
        )

        self.assertEqual(model.shapes[0], (1, 2))
        self.assertTrue(
            all(shape == (1, 1) for shape in model.shapes[1:]),
            f"expected single-token steps after prefill, got {model.shapes}",
        )
        self.assertEqual(engine.tokenizer.decode_calls, [[13, 14, 15]])
        self.assertEqual(text, "nop")

    def test_generate_stops_at_eos_without_emitting_it(self):
        model = RecordingModel(fixed_next=EOS)
        engine = make_engine(model, [1, 2, 3])

        text = engine.generate("hello", max_tokens=8, temperature=0)

        self.assertEqual(text, "")
        self.assertEqual(engine.tokenizer.decode_calls, [[]])

    def test_generate_zero_max_tokens_does_no_forward(self):
        model = RecordingModel()
        engine = make_engine(model, [1, 2, 3])

        self.assertEqual(engine.generate("hello", max_tokens=0, temperature=0), "")
        self.assertEqual(model.shapes, [])

    def test_generate_with_temperature_samples(self):
        model = RecordingModel()
        engine = make_engine(model, [1, 2, 3])
        torch.manual_seed(0)

        text = engine.generate("hello", max_tokens=5, temperature=0.7)

        self.assertEqual(len(engine.tokenizer.decode_calls), 1)
        self.assertEqual(len(engine.tokenizer.decode_calls[0]), 5)
        self.assertEqual(len(text), 5)


if __name__ == "__main__":
    unittest.main()
