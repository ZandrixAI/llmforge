# Expert Streaming (memory budget)

Mixture-of-experts models keep most of their parameters in experts that
a given token never routes to. Expert streaming keeps those experts in
the checkpoint on disk and fetches only the routed ones, through a
byte-budgeted LRU cache, so the model runs under a memory budget you
choose. The same greedy output comes out at every budget — memory is a
dial for speed, not a floor for correctness.

This is a second, separate load path. The existing resident path is
unchanged and stays the default; streaming happens only when you pass
`memory_budget` alongside the model name.

## Usage

```python
from llmforge import InferenceEngine

# Existing resident path — unchanged:
engine = InferenceEngine("ibm-granite/granite-3.1-1b-a400m-instruct", device="cpu")

# Streaming path — memory_budget is a float, in GB:
engine = InferenceEngine(
    "ibm-granite/granite-3.1-1b-a400m-instruct",
    device="cpu",
    memory_budget=8.0,
)
print(engine.generate("The capital of France is", max_tokens=24, temperature=0))
print(engine.streaming_stats())
```

`memory_budget=8.0` means 8 GB; `0.5` means 512 MB; a plain int like
`8` is accepted as `8.0`. Strings are never parsed — `"8GB"` raises
`TypeError` showing the float form. The optional `expert_cache` (also
a float in GB) sizes the expert cache directly; without it, the cache
gets whatever budget remains after the resident trunk and a 256 MiB
reserve for KV cache and activations.

The CLI takes the same numbers:

```bash
llmforge generate --model ibm-granite/granite-3.1-1b-a400m-instruct \
    --memory-budget 8.0 --prompt "The capital of France is"
```

## What the budget covers

The budget covers the resident trunk weights (embeddings, attention,
routers, norms — in float32, matching the resident path), the expert
cache, and the KV/activation reserve. Torch and interpreter overhead
sit outside it; `engine.streaming_stats()` reports both sides, plus
cache hits, misses, evictions, and bytes read from disk. If the budget
cannot hold trunk + minimum cache + reserve, loading fails with the
minimum viable budget in the message instead of OOM-killing later.

## Scope of this version

- Granite MoE (`granitemoe`) checkpoints only, CPU only, inference
  only. Dense models and other MoE families raise a clear error rather
  than silently falling back to the resident path.
- No quantized experts, no adapters, no `bits < 16`, no `offload=True`,
  no tensor parallelism in combination with `memory_budget` — each is
  an explicit error, not silently ignored.
- The checkpoint must be on local disk (it is downloaded as usual);
  expert reads come from that file, so a fast SSD matters at small
  budgets.

## Verified numbers

Measured 2026-12-15 on a 4-core Linux VM (~6 GB RAM, CPU only,
torch 2.15+cpu), `ibm-granite/granite-3.1-1b-a400m-instruct`
(1.33B params, 24 layers, 32 experts/layer, top-8; trunk 0.47 GiB in
float32, experts 4.50 GiB in float32 / 2.25 GiB bf16 on disk), greedy,
prompt `The capital of France is`, 24 tokens. Peak RSS via
`resource.getrusage` in a fresh process per budget. Streamed output
token ids were identical to the resident run at both budgets.

| run | peak RSS | s/token | cache hit rate | bytes read/token |
|-----|----------|---------|----------------|------------------|
| resident (no budget) | 5.67–5.79 GiB | ~1.4 | — | — |
| `memory_budget=8.0` | 5.05 GiB | 2.60 | 95.6% | 0.09 GiB |
| `memory_budget=1.0, expert_cache=0.25` | 1.27 GiB | 3.99 | 0% | 1.97 GiB |

The tradeoff is plain: a small cache trades RAM for disk reads and
time. At `expert_cache=0.25` the cache holds 42 of the 768 experts,
and the routed working set cycles through far more than that, so the
hit rate is 0% and nearly every fetch evicts — yet peak RSS drops
from ~5.7 GiB resident to 1.27 GiB, under the 1.0 GB weights+cache
budget plus torch overhead. Note `InferenceEngine.generate`
currently recomputes the full sequence each step (no KV cache), which
multiplies expert fetches; the bytes-read column reflects that, not a
per-token lower bound. Reproduce with
`python tests/test_streaming_granite.py` (loads the real model, two
budgets, asserts the resident token ids).

## Credit

The idea — experts streamed from disk under a memory budget with
identical output at every budget — was inspired by
[FareedKhan-dev/kimi-k3-in-c](https://github.com/FareedKhan-dev/kimi-k3-in-c),
which runs Kimi K3 in pure C by streaming experts from NVMe. No code
was taken from it. LLMForge itself is a PyTorch port of
[mlx-lm](https://github.com/ml-explore/mlx-lm) by the MLX community
and Apple MLX team; see the acknowledgements.
