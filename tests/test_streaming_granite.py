# Script-style integration test: it loads a real model, so only run it
# directly (`python tests/test_streaming_granite.py`), never during
# collection. Each budget runs in its own subprocess so peak RSS is
# measured per run.
import unittest as _unittest

if __name__ != "__main__":
    raise _unittest.SkipTest(
        "script-style integration test; run it directly, it loads a model"
    )

"""Streamed Granite MoE vs the bf16 resident oracle, two budgets."""

import json
import os
import resource
import subprocess
import sys
import time

# Resident bf16 greedy ids (2026-12-15, P0 dtype change). The
# Phase 0 oracle was float32 compute; bf16 tokens legitimately
# differ from it after the first few tokens.
ORACLE_IDS = [
    2716, 297, 32, 203, 203, 1318, 18926, 432, 45600, 438, 2716,
    297, 32, 203, 1318, 431, 1092, 18882, 1597, 312, 11285, 1075,
    695, 551,
]
MODEL = "ibm-granite/granite-3.1-1b-a400m-instruct"


def run_one(memory_budget, expert_cache):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from llmforge import InferenceEngine

    start = time.time()
    engine = InferenceEngine(
        MODEL, device="cpu",
        memory_budget=memory_budget, expert_cache=expert_cache,
    )
    load_s = time.time() - start
    # Greedy loop mirroring InferenceEngine.generate, keeping token ids.
    import torch

    ids = engine.tokenizer.encode("The capital of France is", add_special_tokens=True)
    current = torch.tensor(ids).unsqueeze(0)
    generated = []
    start = time.time()
    for _ in range(24):
        logits = engine._forward(current)
        next_logits = logits[0, -1, :] if logits.dim() == 3 else logits.squeeze()
        token_id = engine._sample_token(next_logits, temperature=0)
        generated.append(token_id)
        current = torch.cat([current, torch.tensor([[token_id]])], dim=1)
    gen_s = time.time() - start
    text = engine.tokenizer.decode(generated, skip_special_tokens=True)
    stats = engine.streaming_stats()
    print(json.dumps({
        "memory_budget": memory_budget,
        "expert_cache": expert_cache,
        "text": text,
        "token_ids": generated,
        "load_s": load_s,
        "gen_s": gen_s,
        "s_per_token": gen_s / 24,
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        "hits": stats["hits"],
        "misses": stats["misses"],
        "evictions": stats["evictions"],
        "hit_rate": stats["hit_rate"],
        "bytes_read": stats["bytes_read"],
        "bytes_read_per_token": stats["bytes_read"] / 24,
        "current_bytes": stats["current_bytes"],
        "trunk_bytes": stats["trunk_bytes"],
    }))


if __name__ == "__main__":
    if len(sys.argv) == 3:  # subprocess: budget cache (cache 0 = derived)
        budget, cache = float(sys.argv[1]), float(sys.argv[2])
        run_one(budget, cache or None)
    else:
        for budget, cache in ((8.0, 0.0), (1.0, 0.25)):
            out = subprocess.run(
                [sys.executable, __file__, str(budget), str(cache)],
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
