"""``llmforge doctor`` — environment check.

Reports the Python/platform/llmforge versions and which optional runtime
dependencies are available, without importing the heavy stack when it is
absent. Useful as the first step when filing a bug report.
"""

import argparse
import importlib.util
import json
import platform
import sys

from ._version import __version__

# Optional dependencies worth reporting, in display order.
_OPTIONAL_DEPS = ("torch", "transformers", "numpy", "mlx", "regex")


def _dep_version(name):
    """Return the installed version of *name*, or None if not importable."""
    if importlib.util.find_spec(name) is None:
        return None
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return "installed"


def _torch_devices():
    """Best-effort device summary; only called when torch is installed."""
    try:
        import torch
    except Exception:
        return {}
    devices = {"cpu": True}
    try:
        devices["cuda"] = bool(torch.cuda.is_available())
        if devices["cuda"]:
            devices["cuda_device"] = torch.cuda.get_device_name(0)
    except Exception:
        devices["cuda"] = False
    try:
        devices["mps"] = bool(torch.backends.mps.is_available())
    except Exception:
        devices["mps"] = False
    return devices


def collect_report():
    """Collect the doctor report as a plain dict (JSON-serialisable)."""
    deps = {name: _dep_version(name) for name in _OPTIONAL_DEPS}
    report = {
        "llmforge": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "dependencies": deps,
        "devices": _torch_devices() if deps["torch"] else {},
    }
    # The one hard requirement for actually running models.
    report["ready_for_inference"] = bool(deps["torch"] and deps["transformers"])
    return report


def format_report(report):
    lines = [
        f"llmforge {report['llmforge']}",
        f"python   {report['python']} ({report['executable']})",
        f"platform {report['platform']}",
        "",
        "dependencies:",
    ]
    for name, version in report["dependencies"].items():
        lines.append(f"  {name:<14} {version if version else 'not installed'}")
    if report["devices"]:
        lines.append("")
        lines.append("devices:")
        for name, value in report["devices"].items():
            lines.append(f"  {name:<14} {value}")
    lines.append("")
    if report["ready_for_inference"]:
        lines.append("ready for inference: yes")
    else:
        lines.append(
            "ready for inference: no — install the runtime deps with "
            "`pip install zandrix-llmforge` (torch + transformers are required "
            "to run models; the CLI itself works without them)"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="llmforge doctor", description="Check the llmforge environment"
    )
    parser.add_argument(
        "--json", action="store_true", help="Print the report as JSON"
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    report = collect_report()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
