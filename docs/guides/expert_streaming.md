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
routers, norms), the expert cache, and the KV/activation reserve.
Weights keep the checkpoint's storage dtype on both load paths —
a bf16 checkpoint's trunk and cached experts are bf16, so accounting
is in stored-dtype bytes (a float32 checkpoint is accounted, and
run, in float32). Norm variance, RoPE angles, and router softmax
still compute in float32 internally and cast back. Torch and interpreter overhead
sit outside it; `engine.streaming_stats()` reports both sides, plus
cache hits, misses, evictions, and bytes read from disk. If the budget
cannot hold trunk + minimum cache + reserve, loading fails with the
minimum viable budget in the message instead of OOM-killing later.

## Scope of this version

- Granite MoE (`granitemoe`, fused stacked experts, verified on the
  real checkpoint) and OLMoE (`olmoe`, separate gate/up/down
  experts; layout code and synthetic tests in place, real-model
  streamed run not yet verified) checkpoints only, CPU only,
  inference only. Dense models and other MoE families raise a clear
  error rather than silently falling back to the resident path, as
  does a checkpoint whose expert tensors do not match its family's
  layout. OLMoE checkpoints with expert biases (`mlp_bias=True`) are
  not supported yet.
- No quantized experts, no adapters, no `bits < 16`, no `offload=True`,
  no tensor parallelism in combination with `memory_budget` — each is
  an explicit error, not silently ignored.
- The checkpoint must be on local disk (it is downloaded as usual);
  expert reads come from that file, so a fast SSD matters at small
  budgets.

## Verified numbers

Measured 2026-12-15 on a 4-core Linux VM (~6 GB RAM, CPU only,
torch 2.15+cpu), `ibm-granite/granite-3.1-1b-a400m-instruct`
(1.33B params, 24 layers, 32 experts/layer, top-8; bf16 checkpoint,
trunk 0.24 GiB, experts 2.25 GiB, one expert 3 MiB), greedy, prompt
`The capital of France is`, 24 tokens. Peak RSS via
`resource.getrusage` in a fresh process per run. Streamed output
token ids were identical to the bf16 resident run at both budgets:

```text
 Paris.

The capital of France is Paris.
Theodred II was a medieval B
```

| run | peak RSS | s/token | cache hit rate | bytes read/token |
|-----|----------|---------|----------------|------------------|
| resident (no budget) | 2.75 GiB | 1.81-1.98 | — | — |
| `memory_budget=4.0` | 2.82 GiB | 1.71 | 95.4% | 0.09 GiB |
| `memory_budget=1.0, expert_cache=0.25` | 0.95 GiB | 2.23 | 0% | 1.93 GiB |

Before the storage-dtype change, the same checkpoint was upcast to
float32: resident 5.67-5.79 GiB at ~1.4 s/token (1.94 s/token when
re-measured the same day as the bf16 runs), streamed
`memory_budget=8.0` 5.05 GiB at 2.60 s/token, and
`memory_budget=1.0, expert_cache=0.25` 1.27 GiB at 3.99 s/token.
bf16 greedy tokens differ from the float32 ones after the first few
tokens, as expected at lower precision; streamed vs resident at the
same dtype is identical, which is the guarantee that matters.
Compute is native in the storage dtype: on this CPU (AVX-512 BF16)
bf16 matmuls at Granite shapes measured 3-10x faster than float32,
and casting each weight into a float32 buffer before the matmul was
slower than plain float32, so native bf16 won on both RAM and
speed. On a CPU without bf16 acceleration, or with an fp16
checkpoint (fp16 CPU matmul is slow here), expect the RAM saving
without the speed; CUDA/MPS handle both dtypes natively but are not
verified for streaming yet.

The tradeoff is plain: a small cache trades RAM for disk reads and
time. At `expert_cache=0.25` the cache holds 85 of the 768 experts,
and the routed working set cycles through far more than that, so the
hit rate is 0% and nearly every fetch evicts — yet peak RSS drops
from 2.75 GiB resident to 0.95 GiB, under the 1.0 GB weights+cache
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
