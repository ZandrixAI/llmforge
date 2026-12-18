# Streaming benchmark: accuracy and speed

We ran this 2026-12-16 on a 4-core Linux VM (~7.8 GiB RAM, CPU
only, disk reads ~44 MB/s). That disk is much slower than a typical
NVMe SSD, and it matters a lot below, so keep it in mind. One model
per streaming family, streamed with `memory_budget`. We were really
asking two separate questions: does streaming keep the model's
benchmark accuracy, and how fast does it respond in llmforge? The
speed numbers are our own measurements, not a benchmark comparison
against anyone else.

## Accuracy: MMLU vs provider-published scores

Same protocol for every model, so the numbers are at least
comparable to each other: MMLU, 5-shot (dev examples from the same
subject), letter-choice scoring — the argmax of the model's logits
for ` A`/` B`/` C`/` D` after `Answer:`. 570 questions, the first 10
test questions from each of the 57 subjects, so sampling error is
about ±2 points (1 SE). The provider references in the last column
were each measured differently — 0-shot vs 5-shot, generated answer
vs letter scoring, base vs instruct checkpoint — so don't expect
exact equality. Agreement within margin plus protocol differences is
the bar.

| Model (streamed) | llmforge MMLU | Provider reference |
|---|---:|---:|
| Granite MoE `granite-3.1-1b-a400m-instruct` (budget 4.5) | **28.42%** (162/570) | 26.13 (IBM card, Open LLM Leaderboard v1) |
| Qwen3-0.6B dense layers (budget 1.5) | **50.00%** (285/570) | ~52.8 (Qwen3 report, Base checkpoint, 5-shot; we ran the instruct checkpoint) |
| Qwen2.5-0.5B-Instruct dense layers (budget 1.5) | **48.95%** (279/570) | 46.83 (Open LLM Leaderboard v1, 5-shot) |
| OLMoE-1B-7B-Instruct (budget 4.0) | 40% on **5 questions only** | 51.9 (Ai2 card, 0-shot exact-match) |

Honestly, the identity check is the stronger one. Streamed answers
matched resident answers 570/570 question-for-question for Granite,
Qwen3 and Qwen2.5 under the identical protocol, and the
small-budget runs under heavy eviction (Granite budget 1.0, Qwens
0.65) matched on the 10-question identity subset. Streaming changes
memory use, not answers — that's the claim, and this is the evidence
for it. This run also verified qwen2 dense streaming and streamed
OLMoE on real checkpoints for the first time.

### OLMoE limit on this machine

OLMoE streamed correctly. The problem is just arithmetic: at budget
4.0 the expert cache holds only ~200 of its 1024 experts, so a
5-shot prefill re-reads ~20 GB of experts per subject. At this VM's
~44 MB/s disk that's ~5 minutes per subject. 57 questions would take
~5 hours and 570 about two days, and we weren't going to wait two
days, so the OLMoE accuracy above is 5 questions and carries no
statistical meaning against the 51.9 reference. Don't read anything
into that 40%. Small-cache (budget 2.0) vs large-cache (4.0) answers
did match 5/5. On a normal NVMe SSD this is a non-issue; it's a
disk-bandwidth limit, not a correctness one.

## Speed (separate from the benchmark)

Fixed prompt `Explain quantum computing.`, greedy, streamed, CPU:

| Model | Budget | Tokens | Total | s/token | Peak RSS | Cache hit | Bytes read |
|---|---:|---:|---:|---:|---:|---:|---:|
| Granite MoE | 2.0 | 200 | 277.7 s | 1.388 | 2.53 GiB | 83.1% | 20.7 GB |
| Qwen3-0.6B | 0.65 | 200 | 231.4 s | 1.157 | 1.47 GiB | 0% (~3 layers cached) | 178 GB |
| Qwen2.5-0.5B | 0.65 | 144 (EOS) | 194.1 s | 1.348 | 1.50 GiB | 0% | 105 GB |
| OLMoE | 4.0 | 20 | 451.9 s | 22.6 | 4.26 GiB | 35.4% | 24.9 GB |

A couple of notes before anyone quotes these. The Granite budget
2.0 run started cold, after OLMoE had been thrashing the disk, so
277.7 s is a cold-cache number; a warm page cache will be faster,
but we don't have a logged warm run to quote. The Qwen3 1.157
s/token here is a 200-token greedy run; the streaming guide's
24-token greedy run at the same budget took 5.76 s/token under
heavier page-cache pressure.
Small dense budgets re-read every layer every token by design —
Qwen3 at budget 1.5, where all layers stay cached, took 74.8 s for
200 tokens. And OLMoE decode reads ~1.24 GB/token at budget 4.0, so
on this disk it's impractical; we measured 20 tokens instead of
200.

## Bugs this benchmark found

Running a real benchmark found real bugs, which is half the reason
to run one:

- Chunked prefill with a non-empty KV cache used a causal mask that
  hid most of the cached prefix from later chunks, silently
  corrupting logits. Nasty one. Fixed with an explicit mask when the
  cache offset is non-zero, with regression tests.
- MoE prefill looped one small matmul per expert, which meant ~40 s
  for a 64-token Granite forward. Prefill-sized routed sets now use
  batched matmuls (12–40× faster in microbenchmarks). Decode keeps
  the exact per-expert loop.

And the standing caveat: CUDA/MPS/TPU streaming is implemented but
still unverified on real hardware. Every number on this page is
CPU.
