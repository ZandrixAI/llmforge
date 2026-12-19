# LLMForge CLI - Command Line Interface

import importlib
import sys

SUBCOMMANDS = (
    "benchmark",
    "cache_prompt",
    "chat",
    "convert",
    "doctor",
    "evaluate",
    "fuse",
    "generate",
    "lora",
    "manage",
    "perplexity",
    "awq",
    "dwq",
    "dynamic_quant",
    "gptq",
    "server",
    "upload",
    "share",
)

_SUBPACKAGES = {
    "awq": "quant",
    "dwq": "quant",
    "dynamic_quant": "quant",
    "gptq": "quant",
}

_USAGE = """usage: llmforge <subcommand> [options]

Supported subcommands:
  {subcommands}

For help on an individual subcommand, pass --help to it.
For example: llmforge generate --help
"""


def _print_usage(stream=None):
    print(_USAGE.format(subcommands=", ".join(SUBCOMMANDS)), file=stream or sys.stdout)


def main(argv=None):
    """Entry point for the ``llmforge`` console script.

    Returns an exit code instead of raising for usage errors, so
    ``llmforge``, ``llmforge --help`` and ``llmforge --version`` behave
    like a normal CLI even without the heavy runtime deps installed.
    """
    argv = list(sys.argv[1:] if argv is None else argv)

    if not argv:
        _print_usage(sys.stderr)
        return 2

    subcommand, rest = argv[0], argv[1:]

    if subcommand in ("-h", "--help", "help"):
        _print_usage()
        return 0
    if subcommand in ("-V", "--version", "version"):
        from ._version import __version__

        print(__version__)
        return 0
    if subcommand not in SUBCOMMANDS:
        print(f"llmforge: unknown subcommand {subcommand!r}\n", file=sys.stderr)
        _print_usage(sys.stderr)
        return 2

    module_name = subcommand
    if subpackage := _SUBPACKAGES.get(subcommand):
        module_name = f"{subpackage}.{subcommand}"
    try:
        submodule = importlib.import_module(f"llmforge.{module_name}")
    except ImportError as exc:
        # The legacy MLX quant tools wrap their own mlx import (see
        # llmforge/quant/_guard.py), so their message is already the
        # actionable one. This also covers an mlx install that is
        # present but broken (ImportError, not ModuleNotFoundError),
        # which used to escape as a traceback.
        if subcommand in _SUBPACKAGES and "legacy MLX" in str(exc):
            print(str(exc), file=sys.stderr)
            return 1
        if not isinstance(exc, ModuleNotFoundError):
            raise
        missing = exc.name or "a required dependency"
        if missing == "mlx" or missing.startswith("mlx."):
            from .quant._guard import legacy_mlx_message

            print(legacy_mlx_message(subcommand), file=sys.stderr)
        else:
            print(
                f"llmforge: '{subcommand}' requires the '{missing}' "
                "package, which is not installed.\n"
                "Install the runtime dependencies with "
                "`pip install zandrix-llmforge`, or run `llmforge doctor` "
                "to see what is missing.",
                file=sys.stderr,
            )
        return 1

    # Subcommand modules parse sys.argv themselves (argparse), so present
    # them the argv they expect: ["llmforge.<subcommand>", *rest].
    old_argv = sys.argv
    sys.argv = [f"llmforge.{subcommand}", *rest]
    try:
        result = submodule.main()
    finally:
        sys.argv = old_argv
    return result if isinstance(result, int) else 0


def _legacy_console_main(tool):
    """Console-script entry for a legacy MLX quant tool.

    ``llmforge.awq`` and friends used to point straight at
    ``llmforge.quant.awq:main``, so without mlx they died with a raw
    traceback before main() ever ran. Routing them through main()
    gives them the same guarded message as ``llmforge awq``.
    """

    def _main():
        return main([tool, *sys.argv[1:]])

    _main.__name__ = f"{tool}_main"
    return _main


awq_main = _legacy_console_main("awq")
dwq_main = _legacy_console_main("dwq")
dynamic_quant_main = _legacy_console_main("dynamic_quant")
gptq_main = _legacy_console_main("gptq")


if __name__ == "__main__":
    sys.exit(main())
