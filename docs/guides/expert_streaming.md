# Streaming (memory budget): MoE experts and dense Qwen layers

Mixture-of-experts models keep most of their parameters in experts that
a given token never routes to. Expert streaming keeps those experts in
the checkpoint on disk and fetches only the routed ones, through a
byte-budgeted LRU cache, so the model runs under a memory budget you
choose. Dense Qwen models (`qwen2`/`qwen3`) stream whole transformer
layers the same way: embeddings, the final norm and an untied
`lm_head` stay resident, layers are fetched through the cache. The
same greedy output comes out at every budget — memory is a dial for
speed, not a floor for correctness. The dense tradeoff is harsher
than the MoE one, though: every layer is used by every token, so once
the cache can no longer hold all layers, each token re-reads the
evicted ones from disk.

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
a float in GB) sizes the streamed-weight cache directly — experts for
MoE models, layers for dense Qwen; without it, the cache gets
whatever budget remains after the resident trunk and a 256 MiB
reserve for KV cache and activations. For a dense model:

```python
engine = InferenceEngine("Qwen/Qwen3-0.6B", device="cpu", memory_budget=0.65)
print(engine.generate("Explain quantum computing.", max_tokens=200, temperature=0.7))
print(engine.streaming_stats())  # mode: "dense-layer"
```

When the layer cache can hold at least two layers, the next layer is
prefetched on a background thread while the current one computes.
For MoE models the routed expert set of a layer is fetched in
parallel once the router has chosen it (routing is not known a layer
ahead), when the cache can hold the whole set at once.

## Device: where calculation and the cache live

`device` chooses both, exactly as on the resident path:

```python
engine = InferenceEngine(model, device="cpu", memory_budget=8.0)   # 8 GB system RAM
engine = InferenceEngine(model, device="cuda", memory_budget=8.0)  # 8 GB VRAM
engine = InferenceEngine(model, device="mps", memory_budget=8.0)   # 8 GB unified memory
engine = InferenceEngine(model, device="tpu", memory_budget=8.0)   # 8 GB TPU HBM
```

The budget is GB of that device's memory. The trunk is resident on
the device, the KV cache is created on the device, and streamed
layers/experts travel disk -> a small staging buffer in RAM (pinned
memory for CUDA, so the copy runs at full bus speed) -> the LRU
cache on the device; eviction frees device memory. Prefetch copies
into device memory while the current layer computes. Asking for a
device that is not present is a clear error, never a fallback to
CPU. `streaming_stats()` reports `device` and `cache_location`
(`system RAM` / `VRAM` / `MPS unified memory` / `TPU HBM`).

Honest status: the placement code is generic over the torch device
and is unit-tested with a fake device plus real unavailable-device
errors, and CPU streaming is verified end to end (numbers below).
CUDA/MPS/TPU streaming has **not** been run on real hardware yet —
no such device was available where this was developed — so treat
those paths as implemented but unverified until someone runs them
on a GPU/Apple Silicon/TPU and reports back.

The CLI takes the same numbers:

```bash
llmforge generate --model ibm-granite/granite-3.1-1b-a400m-instruct \
    --memory-budget 8.0 --device cpu --prompt "The capital of France is"
```

## What the budget covers

The budget covers the resident trunk weights (embeddings, final norm,
untied `lm_head`; plus attention, routers and norms for MoE), the
streamed-weight cache, and the KV/activation reserve.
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

- Granite MoE (`granitemoe`, fused stacked experts), OLMoE
  (`olmoe`, separate gate/up/down experts) and dense Qwen
  (`qwen2`/`qwen3`, whole layers streamed) checkpoints only,
  inference only. All four are verified on real checkpoints,
  including a 570-question MMLU run where streamed answers matched
  resident answers 570/570 — see
  [benchmarks](benchmarks.md). OLMoE needs a fast disk at small
  budgets: its expert working set is ~12 GB. Other families raise a
  clear error rather than silently falling back to the resident
  path, as does a checkpoint whose tensors do not match its family's
  layout. OLMoE checkpoints with expert biases (`mlp_bias=True`) are
  not supported yet. Streamed dense layers are not in
  `model.parameters()`/`state_dict()` — they live on disk — so
  saving or fine-tuning a streamed model is not supported.
- Quantized experts: `bits=4`/`bits=8` with `memory_budget` stores
  MoE experts packed in the cache (group-wise affine, group 64);
  the trunk stays at checkpoint dtype and dense qwen2/qwen3 layer
  streaming rejects `bits < 16` clearly. No adapters, no
  `offload=True`, no tensor parallelism in combination with
  `memory_budget` — each is an explicit error, not silently ignored.

## Quantized streamed experts

```python
engine = InferenceEngine(
    "ibm-granite/granite-3.1-1b-a400m-instruct",
    device="cpu", memory_budget=2.0, bits=4,
)
```

Experts are quantized on fetch and cached packed, so the budget
holds more of them; each routed expert is dequantized transiently
for compute (no fused kernel yet). Disk reads are still full-size —
quantization happens after the read — so this trades cache RAM and
evictions, not disk traffic on a miss. Measured 2026-12-16 on the
benchmark VM, Granite, `memory_budget=2.0`, greedy 64 tokens:

| bits | per expert | all experts | cache hit | bytes read | time |
|-----:|-----------:|------------:|----------:|-----------:|-----:|
| 16 | 3.00 MiB | 2.25 GiB | 79.0% | 8.55 GB | 141.7 s |
| 8 | 1.59 MiB | 1.20 GiB | 94.4% | 2.29 GB | 103.5 s |
| 4 | 0.84 MiB | 0.63 GiB | 56.5%* | 1.97 GB | 44.2 s* |

*4-bit stopped early at EOS on this prompt, so its time/hit rate
cover fewer tokens. Output is lossy vs bits=16 (8-bit stayed
coherent and correct on this prompt; 4-bit answered "Paris." then
stopped) — the streamed-vs-resident identity guarantee applies at
the same bits, not across quantization levels.
- The checkpoint must be on local disk (it is downloaded as usual);
  streamed reads come from that file, so a fast SSD matters at small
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
without the speed; CUDA/MPS handle both dtypes natively but
streaming there is not verified on hardware yet (see above).

The tradeoff is plain: a small cache trades RAM for disk reads and
time. At `expert_cache=0.25` the cache holds 85 of the 768 experts,
and the routed working set cycles through far more than that, so the
hit rate is 0% and nearly every fetch evicts — yet peak RSS drops
from 2.75 GiB resident to 0.95 GiB, under the 1.0 GB weights+cache
budget plus torch overhead. `InferenceEngine.generate`/`chat`
use the KV cache, so each token forwards once. Reproduce with
`python tests/test_streaming_granite.py` (loads the real model, two
budgets, asserts the resident token ids).

## Dense Qwen numbers

Measured 2026-12-16 on the same VM, `Qwen/Qwen3-0.6B` (28 layers,
bf16, tied embeddings: trunk 311 MB, one layer 30 MiB, all layers
841 MiB), greedy, prompt `The capital of France is`, 24 tokens, KV
cache on. Token ids identical to resident at both budgets:

| run | peak RSS | s/token | bytes read/token |
|-----|----------|---------|------------------|
| resident (no budget) | 1.79 GiB | 0.61 | — |
| `memory_budget=8.0` (all layers cached) | 1.89 GiB | 0.82 | 0.04 GiB |
| `memory_budget=0.65` (~3 layers cached) | 1.41 GiB | 5.76 | 0.95 GiB |

The small-budget run is disk-bound on this VM: every token re-reads
nearly all 841 MiB of layers, and under memory pressure much of that
comes from disk rather than page cache, so it ran ~9x slower than
resident while saving ~0.4 GiB of RSS (torch/tokenizer overhead sits
outside the budget and dominates what remains). A budget only avoids
re-reads once it covers trunk + reserve + every layer (~1.36 GB
here); between that and the minimum (~0.57 GB) you are trading time
for RAM at roughly the disk's read speed. Prefetching the next layer
while the current computes is implemented, but it cannot hide reads
the disk itself cannot keep up with. A 200-token sampled run
(`generate("Explain quantum computing.", max_tokens=200,
temperature=0.7)`) took 1.27 s/token at `memory_budget=0.65`
(1.44 GiB peak RSS, 178 GB read) and 0.37 s/token at
`memory_budget=1.5` (1.98 GiB, all layers cached after the first
token), against 0.29 s/token and 1.81 GiB resident; small-budget
speed varies a lot with page-cache pressure, as the greedy table
shows. Reproduce with `python tests/test_streaming_qwen.py`.

## Credit

The idea — experts streamed from disk under a memory budget with
identical output at every budget — was inspired by
[FareedKhan-dev/kimi-k3-in-c](https://github.com/FareedKhan-dev/kimi-k3-in-c),
which runs Kimi K3 in pure C by streaming experts from NVMe. No code
was taken from it. LLMForge itself is a PyTorch port of
[mlx-lm](https://github.com/ml-explore/mlx-lm) by the MLX community
and Apple MLX team; see the acknowledgements.
