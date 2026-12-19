"""Guard for the legacy MLX quantization tools.

``awq``, ``dwq``, ``dynamic_quant`` and ``gptq`` came over from
mlx-lm (the project llmforge started as a PyTorch port of) and have
not been ported to the PyTorch backend. They still import ``mlx``
at module level, so on any machine without that package every entry
route -- ``llmforge awq``, the ``llmforge.awq`` console script, and
``import llmforge.quant.awq`` -- used to fail with a bare
``ModuleNotFoundError: No module named 'mlx'`` that told the user
nothing about what to do instead.

This module is the one place that wording lives. It deliberately
imports nothing heavy, so importing it can never be the thing that
fails. The tools themselves are unchanged: on a machine where
``mlx`` imports fine they run exactly as before (we have no Apple
Silicon hardware in CI, so that path stays unverified by us), and
removing them outright is a separate decision we have not taken.
"""

LEGACY_MLX_TOOLS = ("awq", "dwq", "dynamic_quant", "gptq")


def legacy_mlx_message(tool: str) -> str:
    return (
        f"llmforge: '{tool}' is a legacy MLX quantization tool "
        "(Apple Silicon only) that has not been ported to the "
        "PyTorch backend yet, and the 'mlx' package could not be "
        "imported.\n"
        "On Apple Silicon you can install it with `pip install mlx`; "
        "on other platforms use the InferenceEngine `bits=` option "
        "(bits=4 or bits=8) for quantized inference instead. "
        "Note `llmforge convert -q` does not produce a real "
        "quantized checkpoint yet either."
    )


def legacy_mlx_error(tool: str, exc: BaseException) -> ImportError:
    """Wrap a failed ``mlx`` import in an actionable ImportError."""
    return ImportError(legacy_mlx_message(tool))
