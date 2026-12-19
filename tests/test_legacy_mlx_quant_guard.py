"""Guard tests for the legacy MLX quantization tools.

awq/dwq/dynamic_quant/gptq came from mlx-lm and are not ported to
the PyTorch backend. Without mlx, every entry route must fail with
the same actionable message and exit code 1 -- no traceback, and no
pretending the tool ran. Torch-free on purpose: this is exactly the
environment where the guard matters.
"""

import importlib.util
import io
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

from llmforge import cli
from llmforge.quant._guard import LEGACY_MLX_TOOLS, legacy_mlx_message

HAS_MLX = importlib.util.find_spec("mlx") is not None


class TestGuardMessage(unittest.TestCase):
    def test_message_names_tool_and_alternative(self):
        for tool in LEGACY_MLX_TOOLS:
            msg = legacy_mlx_message(tool)
            self.assertIn(tool, msg)
            self.assertIn("Apple Silicon", msg)
            self.assertIn("bits=", msg)


@unittest.skipIf(HAS_MLX, "mlx installed; tools would actually run")
class TestGuardedEntryRoutes(unittest.TestCase):
    def test_cli_subcommands(self):
        for tool in LEGACY_MLX_TOOLS:
            err = io.StringIO()
            with redirect_stderr(err):
                code = cli.main([tool, "--help"])
            self.assertEqual(code, 1, tool)
            self.assertIn("legacy MLX", err.getvalue(), tool)
            self.assertNotIn("Traceback", err.getvalue(), tool)

    def test_console_script_entries(self):
        # llmforge.awq etc. route through cli so they get the guard
        # instead of dying on the module-level mlx import.
        for tool in LEGACY_MLX_TOOLS:
            entry = getattr(cli, f"{tool}_main")
            err = io.StringIO()
            with mock.patch.object(sys, "argv", [f"llmforge.{tool}"]):
                with redirect_stderr(err):
                    code = entry()
            self.assertEqual(code, 1, tool)
            self.assertIn("legacy MLX", err.getvalue(), tool)

    def test_direct_import_error_is_actionable(self):
        root = Path(__file__).resolve().parent.parent
        for tool in LEGACY_MLX_TOOLS:
            proc = subprocess.run(
                [sys.executable, "-c", f"import llmforge.quant.{tool}"],
                capture_output=True,
                text=True,
                cwd=root,
            )
            self.assertNotEqual(proc.returncode, 0, tool)
            self.assertIn("legacy MLX", proc.stderr, tool)
            self.assertIn("bits=", proc.stderr, tool)

    def test_broken_mlx_import_is_guarded_not_traceback(self):
        # mlx present but broken raises ImportError, not
        # ModuleNotFoundError; the CLI used to let that escape.
        err = io.StringIO()
        with mock.patch.object(
            cli.importlib,
            "import_module",
            side_effect=ImportError(legacy_mlx_message("awq")),
        ):
            with redirect_stderr(err):
                code = cli.main(["awq"])
        self.assertEqual(code, 1)
        self.assertIn("legacy MLX", err.getvalue())

    def test_pyproject_console_scripts_use_guard(self):
        root = Path(__file__).resolve().parent.parent
        pyproject = (root / "pyproject.toml").read_text()
        for tool in LEGACY_MLX_TOOLS:
            self.assertIn(
                f'"llmforge.{tool}" = "llmforge.cli:{tool}_main"',
                pyproject,
                tool,
            )


if __name__ == "__main__":
    unittest.main()
