import sys, types, unittest
try:
    import torch  # noqa: F401
except ImportError:
    raise unittest.SkipTest("requires torch")

# evaluate.py imports lm_eval at module level; stub it so the pure
# helpers can be tested without the evaluate extra installed.
for name in ("lm_eval", "lm_eval.api", "lm_eval.api.model", "lm_eval.api.registry"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["lm_eval.api.model"].LM = object
sys.modules["lm_eval.api.registry"].register_model = lambda *a, **k: (lambda cls: cls)

from llmforge.evaluate import _lstrip, _rstrip_until

class TestEvaluateHelpers(unittest.TestCase):
    def test_rstrip_until_empty(self):
        self.assertEqual(_rstrip_until("abc", []), "abc")
        self.assertEqual(_rstrip_until("abc", [""]), "abc")
        self.assertEqual(_rstrip_until("abc", None), "abc")

    def test_thinking_strip_then_until(self):
        text = "<think>x</think>ANSWER\n\nSTOPPED"
        text = _lstrip(text, "</think>")
        self.assertEqual(_rstrip_until(text, ["\n\n"]), "ANSWER")

if __name__ == "__main__":
    unittest.main()
