# LLMForge - LLM Inference and RL Self-Improvement Engine
# Built on PyTorch with multi-device support
#
# Public names are loaded lazily (PEP 562) so that ``import llmforge``,
# ``llmforge --help`` and ``llmforge --version`` work without the heavy
# runtime dependencies (torch, transformers, ...) installed. The heavy
# modules are only imported when one of these names is actually accessed.

import importlib
import os

from ._version import __version__

os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

_LAZY = {
    "convert": ".convert",
    "batch_generate": ".generate",
    "generate": ".generate",
    "stream_generate": ".generate",
    "load": ".utils",
    "BaseEngine": ".base_engine",
    "InferenceEngine": ".inference",
    "ChatResult": ".tool_calling",
    "RLEngine": ".rl",
}

__all__ = ["__version__", *_LAZY]


def __getattr__(name):
    if name in _LAZY:
        module = importlib.import_module(_LAZY[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
