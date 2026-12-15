# Script-style integration test: it loads a real model, so only run it
# directly (`python tests/test_streaming_olmoe.py`), never during
# collection. Each budget runs in its own subprocess so peak RSS is
# measured per run. OLMoE cannot run resident in a ~6 GB RAM VM
# (13.84 GB bf16 checkpoint), so the determinism gate is identical
# greedy token ids at a small evicting cache vs a large cache.
import unittest as _unittest

if __name__ != "__main__":
    raise _unittest.SkipTest(
        "script-style integration test; run it directly, it loads a model"
    )

"""Streamed OLMoE at two memory budgets; token ids must be identical."""

import json
import os
import resource
import subprocess
import sys
import time

MODEL = os.environ.get(
    "LLMFORGE_OLMOE_MODEL", "allenai/OLMoE-1B-7B-0924-Instruct"
)
# 8, not 12: at the small budget nearly every routed expert is a
# cache miss (10 cached experts vs hundreds routed per forward, and
# generate recomputes the full sequence each step), so a 12-token run
# read >24 GB from disk in 7 minutes without finishing on the
# verification VM. 8 tokens keeps the same determinism gate practical.
TOKENS = 8
# (memory_budget, expert_cache); cache 0 means derived from the budget.
# The bf16 trunk alone is ~0.9 GiB, so there is no 1.0 GB demo for
# this model. The large budget is capped at 4.0 rather than 8.0: the
# cache fills toward the cap, and an 8.0 cap could OOM a ~6 GB VM.
# NOTE: not yet run end to end; Phase 2 was paused before the
# verified OLMoE runs (2026-12-15).
BUDGETS = ((2.5, 0.25), (4.0, 0.0))


def run_one(memory_budget, expert_cache, chat=False):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from llmforge import InferenceEngine

    start = time.time()
    engine = InferenceEngine(
        MODEL, device="cpu",
        memory_budget=memory_budget, expert_cache=expert_cache,
    )
    load_s = time.time() - start
    if chat:
        start = time.time()
        reply = engine.chat(
            [{"role": "user",
              "content": "What is the capital of France? Answer in one word."}],
            max_tokens=8, temperature=0,
        )
        print(json.dumps({
            "mode": "chat",
            "memory_budget": memory_budget,
            "expert_cache": expert_cache,
            "reply": reply,
            "load_s": load_s,
            "gen_s": time.time() - start,
            "peak_rss_gib": resource.getrusage(
                resource.RUSAGE_SELF).ru_maxrss / 1024**2,
            "stats": engine.streaming_stats(),
        }))
        return
    # Greedy loop mirroring InferenceEngine.generate, keeping token ids.
    import torch

    ids = engine.tokenizer.encode("The capital of France is",
                                  add_special_tokens=True)
    current = torch.tensor(ids).unsqueeze(0)
    generated = []
    start = time.time()
    for _ in range(TOKENS):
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
        "tokens": TOKENS,
        "load_s": load_s,
        "gen_s": gen_s,
        "s_per_token": gen_s / TOKENS,
        "peak_rss_gib": resource.getrusage(
            resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        "hits": stats["hits"],
        "misses": stats["misses"],
        "evictions": stats["evictions"],
        "hit_rate": stats["hit_rate"],
        "bytes_read": stats["bytes_read"],
        "bytes_read_per_token": stats["bytes_read"] / TOKENS,
        "current_bytes": stats["current_bytes"],
        "max_bytes": stats["max_bytes"],
        "trunk_bytes": stats["trunk_bytes"],
        "total_expert_bytes": stats["total_expert_bytes"],
        "per_expert_bytes": stats["per_expert_bytes"],
        "expert_layout": stats["expert_layout"],
    }))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "chat":
        run_one(float(sys.argv[2]), float(sys.argv[3]) or None, chat=True)
    elif len(sys.argv) == 3:  # subprocess: budget cache (cache 0 = derived)
        run_one(float(sys.argv[1]), float(sys.argv[2]) or None)
    else:
        results = []
        for budget, cache in BUDGETS:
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
            results.append(result)
        assert results[0]["token_ids"] == results[1]["token_ids"], (
            f"token ids differ across budgets: {results[0]['token_ids']} "
            f"vs {results[1]['token_ids']}"
        )
        print("streamed output identical at both budgets")
