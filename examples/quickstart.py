"""Smallest end-to-end LLMForge example.

Downloads a tiny random-weight Qwen3 (~35 MB) from Hugging Face and runs
generation through the real InferenceEngine path. The weights are random,
so the output text is gibberish -- this verifies loading, tokenization,
and generation work on your machine, nothing more.

For meaningful output, pass a real model instead, e.g.:

    python examples/quickstart.py HuggingFaceTB/SmolLM2-135M-Instruct

Usage:
    python examples/quickstart.py [model_id] [--chat] [--device cpu|cuda|mps|tpu|auto]
"""

import argparse
import sys
from pathlib import Path

# Allow running from a source checkout without installing first.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model",
        nargs="?",
        default="optimum-intel-internal-testing/tiny-random-qwen3",
        help="Hugging Face model id or local path",
    )
    parser.add_argument("--chat", action="store_true", help="use the chat API")
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda", "mps", "tpu", "auto"],
        help="device to run on (default cpu; cuda/mps/tpu are "
        "unverified on real hardware in our tests, and asking for "
        "an unavailable device is an error, not a CPU fallback)",
    )
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()

    try:
        from llmforge import InferenceEngine
    except ImportError as exc:
        print(f"Missing runtime dependency: {exc}")
        print("Install the runtime deps, then run `llmforge doctor` to check.")
        return 1

    engine = InferenceEngine(args.model, device=args.device)

    if args.chat:
        messages = [
            {"role": "user", "content": "What is the capital of France?"}
        ]
        print(engine.chat(messages, max_tokens=args.max_tokens, temperature=0))
    else:
        print(
            engine.generate(
                "The capital of France is",
                max_tokens=args.max_tokens,
                temperature=0,
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
