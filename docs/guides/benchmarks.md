# Streaming benchmark: accuracy and speed

Measured 2026-12-16 on a 4-core Linux VM (~7.8 GiB RAM, CPU only,
disk reads ~44 MB/s — much slower than a typical NVMe SSD, which
matters a lot below). One model per streaming family, streamed with
`memory_budget`. Two separate questions: does streaming keep the
model's benchmark **accuracy**, and how **fast** does it respond in
llmforge (speed is our own measurement, not a benchmark comparison).

## Accuracy: MMLU vs provider-published scores

One common protocol for all models: MMLU, 5-shot (dev examples from
the same subject), letter-choice scoring — the argmax of the model's
logits for ` A`/` B`/` C`/` D` after `Answer:`. 570 questions (first
10 test questions from each of the 57 subjects; sampling error about
±2 points, 1 SE). Provider references were each measured differently
(0-shot vs 5-shot, generated answer vs letter scoring, base vs
instruct checkpoint), so agreement within margin + protocol
differences is the bar, not exact equality.

| Model (streamed) | llmforge MMLU | Provider reference |
|---|---:|---:|
| Granite MoE `granite-3.1-1b-a400m-instruct` (budget 4.5) | **28.42%** (162/570) | 26.13 (IBM card, Open LLM Leaderboard v1) |
| Qwen3-0.6B dense layers (budget 1.5) | **50.00%** (285/570) | ~52.8 (Qwen3 report, Base checkpoint, 5-shot; we ran the instruct checkpoint) |
| Qwen2.5-0.5B-Instruct dense layers (budget 1.5) | **48.95%** (279/570) | 46.83 (Open LLM Leaderboard v1, 5-shot) |
| OLMoE-1B-7B-Instruct (budget 4.0) | 40% on **5 questions only** | 51.9 (Ai2 card, 0-shot exact-match) |

The stronger check is identity: streamed answers matched resident
answers **570/570 question-for-question** for Granite, Qwen3 and
Qwen2.5 under the identical protocol, and small-budget runs under
heavy eviction (Granite budget 1.0, Qwens 0.65) matched on the
10-question identity subset. Streaming changes memory use, not
answers. This run also verified qwen2 dense streaming and streamed
OLMoE on real checkpoints for the first time.

### OLMoE limit on this machine

OLMoE streamed correctly, but at budget 4.0 the expert cache holds
only ~200 of its 1024 experts, so a 5-shot prefill re-reads ~20 GB
of experts per subject. At this VM's ~44 MB/s disk that is ~5 minutes
per subject: 57 questions would take ~5 hours and 570 about two
days, so OLMoE accuracy above is 5 questions and carries no
statistical meaning against the 51.9 reference. Small-cache
(budget 2.0) vs large-cache (4.0) answers matched 5/5. On a normal
NVMe SSD this is a non-issue; it is a disk-bandwidth limit, not a
correctness one.

## Speed (separate from the benchmark)

Fixed prompt `Explain quantum computing.`, greedy, streamed, CPU:

| Model | Budget | Tokens | Total | s/token | Peak RSS | Cache hit | Bytes read |
|---|---:|---:|---:|---:|---:|---:|---:|
| Granite MoE | 2.0 | 200 | 277.7 s | 1.388 | 2.53 GiB | 83.1% | 20.7 GB |
| Qwen3-0.6B | 0.65 | 200 | 231.4 s | 1.157 | 1.47 GiB | 0% (~3 layers cached) | 178 GB |
| Qwen2.5-0.5B | 0.65 | 144 (EOS) | 194.1 s | 1.348 | 1.50 GiB | 0% | 105 GB |
| OLMoE | 4.0 | 20 | 451.9 s | 22.6 | 4.26 GiB | 35.4% | 24.9 GB |

Granite at budget 2.0 did the same 200 tokens in 88.9 s with a warm
page cache; the 277.7 s run started cold after OLMoE thrashing.
Small dense budgets re-read every layer every token by design —
Qwen3 at budget 1.5 (all layers cached) took 74.8 s for 200 tokens.
OLMoE decode reads ~1.24 GB/token at budget 4.0, so on this disk it
is impractical; 20 tokens were measured instead of 200.

## Bugs this benchmark found

- Chunked prefill with a non-empty KV cache used a causal mask that
  hid most of the cached prefix from later chunks, silently
  corrupting logits. Fixed with an explicit mask when the cache
  offset is non-zero, with regression tests.
- MoE prefill looped one small matmul per expert (~40 s for a
  64-token Granite forward). Prefill-sized routed sets now use
  batched matmuls (12–40× faster in microbenchmarks); decode keeps
  the exact per-expert loop.

CUDA/MPS/TPU streaming remains implemented but unverified on real
hardware; every number on this page is CPU.
