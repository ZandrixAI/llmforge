# Script-style integration test: it loads a real model, so only run it
# directly (`python tests/test_streaming_qwen.py`), never during
# collection. Each budget runs in its own subprocess so peak RSS is
# measured per run.
import unittest as _unittest

if __name__ != "__main__":
    raise _unittest.SkipTest(
        "script-style integration test; run it directly, it loads a model"
    )

"""Streamed dense Qwen3-0.6B vs the resident oracle, two budgets."""

import json
import os
import resource
import subprocess
import sys
import time

# Resident greedy ids (2026-12-16), prompt "The capital of France is".
ORACLE_IDS = [
    12095, 13, 576, 6722, 315, 15344, 374, 21718, 13, 576, 6722,
    315, 17689, 374, 24081, 13, 576, 6722, 315, 5616, 374, 26549,
    13, 576,
]
MODEL = "Qwen/Qwen3-0.6B"


def run_one(memory_budget):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from llmforge import InferenceEngine

    start = time.time()
    engine = InferenceEngine(MODEL, device="cpu", memory_budget=memory_budget)
    load_s = time.time() - start
    ids = engine.tokenizer.encode(
        "The capital of France is", add_special_tokens=True
    )
    start = time.time()
    generated = engine._generate_ids(ids, 24, 0)
    gen_s = time.time() - start
    stats = engine.streaming_stats()
    print(json.dumps({
        "memory_budget": memory_budget,
        "token_ids": generated,
        "text": engine.tokenizer.decode(generated, skip_special_tokens=True),
        "load_s": load_s,
        "gen_s": gen_s,
        "s_per_token": gen_s / 24,
        "peak_rss_gib": resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss / 1024**2,
        "mode": stats["mode"],
        "hits": stats["hits"],
        "misses": stats["misses"],
        "evictions": stats["evictions"],
        "hit_rate": stats["hit_rate"],
        "bytes_read": stats["bytes_read"],
        "current_bytes": stats["current_bytes"],
        "trunk_bytes": stats["trunk_bytes"],
        "per_layer_bytes": stats["per_layer_bytes"],
    }))


if __name__ == "__main__":
    if len(sys.argv) == 2:  # subprocess: budget
        run_one(float(sys.argv[1]))
    else:
        # 8.0 caches every layer; 0.65 leaves room for ~4 of 28 layers
        # after the 311 MB trunk and 256 MiB reserve, so layers are
        # re-read from disk on every token.
        for budget in (8.0, 0.65):
            out = subprocess.run(
                [sys.executable, __file__, str(budget)],
                capture_output=True, text=True,
            )
            if out.returncode != 0:
                print(out.stdout)
                print(out.stderr, file=sys.stderr)
                raise SystemExit(out.returncode)
            result = json.loads(out.stdout.strip().splitlines()[-1])
            print(json.dumps(result, indent=2))
            assert result["token_ids"] == ORACLE_IDS, (
                f"budget={budget}: {result['token_ids']} != oracle {ORACLE_IDS}"
            )
        print("streamed output matches the resident oracle at both budgets")
