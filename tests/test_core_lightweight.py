"""Torch-free unit tests for core logic.

Everything here must pass in a clean environment with no torch, no
transformers, no mlx and no model downloads — that is the environment
``llmforge doctor`` and the CLI are designed to work in.
"""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import llmforge
from llmforge import cli, doctor
from llmforge.models.utils import tree_flatten, tree_map, tree_unflatten
from llmforge.rl import MemoryDB, QualityScorer


class TestDoctor(unittest.TestCase):
    def test_report_shape(self):
        report = doctor.collect_report()
        self.assertEqual(report["llmforge"], llmforge.__version__)
        self.assertTrue(report["python"])
        for dep in ("torch", "transformers", "mlx"):
            self.assertIn(dep, report["dependencies"])
        # JSON-serialisable, as --json promises.
        json.dumps(report)

    def test_old_transformers_warns_and_is_not_ready(self):
        from unittest import mock

        versions = {"torch": "2.0.0", "transformers": "4.44.0",
                    "numpy": None, "mlx": None, "regex": None}
        with mock.patch.object(
            doctor, "_dep_version", side_effect=lambda n: versions[n]
        ):
            report = doctor.collect_report()
        self.assertEqual(len(report["warnings"]), 1)
        self.assertIn("transformers 4.44.0", report["warnings"][0])
        self.assertIn(">=5.0.0", report["warnings"][0])
        self.assertFalse(report["ready_for_inference"])
        self.assertIn("warning:", doctor.format_report(report))
        json.dumps(report)

    def test_current_transformers_no_warning(self):
        from unittest import mock

        versions = {"torch": "2.0.0", "transformers": "5.0.0",
                    "numpy": None, "mlx": None, "regex": None}
        with mock.patch.object(
            doctor, "_dep_version", side_effect=lambda n: versions[n]
        ):
            report = doctor.collect_report()
        self.assertEqual(report["warnings"], [])
        self.assertTrue(report["ready_for_inference"])

    def test_doctor_cli_text_and_json(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli.main(["doctor"]), 0)
        self.assertIn("llmforge", out.getvalue())

        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli.main(["doctor", "--json"]), 0)
        self.assertEqual(json.loads(out.getvalue())["llmforge"], llmforge.__version__)


class TestGracefulMissingDeps(unittest.TestCase):
    def test_mlx_quant_command_explains_itself(self):
        # awq/dwq/dynamic_quant/gptq are legacy MLX tools. Without mlx
        # they must fail with an actionable message, not a traceback.
        import importlib.util

        if importlib.util.find_spec("mlx") is not None:
            self.skipTest("mlx installed; command would actually run")
        err = io.StringIO()
        with redirect_stderr(err):
            code = cli.main(["awq", "--help"])
        self.assertEqual(code, 1)
        self.assertIn("mlx", err.getvalue().lower())
        self.assertNotIn("Traceback", err.getvalue())


class TestInstallHints(unittest.TestCase):
    def test_error_messages_name_the_pypi_package(self):
        # The distribution on PyPI is zandrix-llmforge; plain
        # `pip install llmforge` is someone else's package. Guard the
        # user-facing hints in code against regressing to the wrong name.
        root = Path(__file__).resolve().parent.parent / "llmforge"
        for name in ("cli.py", "rl.py", "doctor.py", "utils.py"):
            source = (root / name).read_text()
            self.assertNotIn("pip install llmforge", source, name)
            self.assertIn("pip install zandrix-llmforge", source, name)

    def test_doctor_not_ready_hint(self):
        report = doctor.collect_report()
        report["ready_for_inference"] = False
        self.assertIn(
            "pip install zandrix-llmforge", doctor.format_report(report)
        )


class TestQualityScorer(unittest.TestCase):
    def setUp(self):
        self.scorer = QualityScorer()

    def test_empty_and_tiny_text_scores_zero(self):
        self.assertEqual(self.scorer.score(""), 0.0)
        self.assertEqual(self.scorer.score("hi"), 0.0)

    def test_well_formed_answer_scores_higher(self):
        good = (
            "Photosynthesis is how plants convert sunlight into energy. "
            "It produces oxygen as a by-product."
        )
        self.assertGreater(self.scorer.score(good), self.scorer.score("um uh like stuff"))
        self.assertLessEqual(self.scorer.score(good), 1.0)


class TestMemoryDB(unittest.TestCase):
    def test_store_and_recall_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = MemoryDB(str(Path(tmp) / "mem.db"))
            try:
                db.store("What is Python?", "A programming language.", "refine", 0.9)
                self.assertEqual(db.get_best("What is Python?"), "A programming language.")
                # Keyword overlap alone is not a memory hit.
                self.assertIsNone(db.get_best("python language"))
                hits = db.recall("python")
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0]["quality_score"], 0.9)
                self.assertIsNone(db.get_best("unrelated zzzqqq"))
            finally:
                db.close()


class TestTreeUtils(unittest.TestCase):
    def test_tree_map_over_nested_structures(self):
        tree = {"a": [1, 2], "b": (3, {"c": 4})}
        self.assertEqual(
            tree_map(lambda x: x * 10, tree), {"a": [10, 20], "b": (30, {"c": 40})}
        )

    def test_flatten_unflatten_round_trip(self):
        tree = {"x": [1, 2], "y": {"z": 3}}
        flat = tree_flatten(tree)
        self.assertEqual(tree_unflatten(flat), tree)


class TestFormatParams(unittest.TestCase):
    def test_small_models_do_not_print_zero_b(self):
        import importlib.util

        if importlib.util.find_spec("torch") is None:
            self.skipTest("base_engine imports torch")
        from llmforge.base_engine import _format_params

        self.assertEqual(_format_params(4_890_816), "4.9M")
        self.assertEqual(_format_params(135_000_000), "135M")
        self.assertEqual(_format_params(600_000_000), "600M")
        self.assertEqual(_format_params(70_000_000_000), "70.0B")



class TestQuickstartDeviceFlag(unittest.TestCase):
    def test_help_lists_device_and_engine_receives_it(self):
        import subprocess
        import sys

        root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [sys.executable, "examples/quickstart.py", "--help"],
            capture_output=True, text=True, cwd=root,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--device", proc.stdout)
        source = (root / "examples" / "quickstart.py").read_text()
        self.assertIn("device=args.device", source)
        self.assertNotIn('device="cpu")', source)

if __name__ == "__main__":
    unittest.main()
