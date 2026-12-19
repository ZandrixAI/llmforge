# Changelog

All notable changes to LLMForge are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

This is the Next version in development. The latest release is
0.2.1 (below); nothing in this section is on PyPI yet.

### Added

- Streaming under a memory budget: passing `memory_budget` (a
  float, in GB, e.g. `memory_budget=8.0`) to
  `InferenceEngine`/`BaseEngine`/`load`, or `--memory-budget 8.0`
  to `llmforge generate`, selects a separate load path that keeps
  weights in the checkpoint on disk and fetches them through a
  byte-budgeted LRU cache. The resident load path is unchanged and
  stays the default. Covered so far, inference only: Granite MoE
  experts (fused stacked), OLMoE experts (separate gate/up/down),
  and dense Qwen2/Qwen3 whole layers. All four are verified on
  real checkpoints on CPU. Streamed MMLU answers matched resident
  570/570 for Granite, Qwen3 and Qwen2.5 (small-budget runs matched
  on a 10-question identity subset); OLMoE ran 5 questions only —
  our test disk is too slow for 570 at small budgets. Numbers in
  `docs/guides/benchmarks.md`. Inspired by
  FareedKhan-dev/kimi-k3-in-c (idea only, no code taken).
- `device=` now decides where the streamed cache lives, not just
  where the math runs: `memory_budget` is GB of that device's
  memory (system RAM on CPU, VRAM on CUDA, MPS unified memory, TPU
  HBM), and asking for an unavailable device is an error, not a
  silent CPU fallback. CPU streaming is verified end to end;
  CUDA/MPS/TPU streaming is implemented and placement-tested with a
  fake device but has not run on real hardware yet.
- Quantized streamed experts: `bits=4`/`bits=8` with
  `memory_budget` caches MoE experts packed (group-wise affine,
  group 64), so more experts fit the same budget. On Granite at
  budget 2.0, 8-bit took the cache hit rate from 79.0% to 94.4%
  and bytes read from 8.55 GB to 2.29 GB (greedy 64 tokens).
  Output is lossy vs full precision. Dense Qwen layer streaming
  rejects `bits < 16` clearly.
- Real group-wise 4/8-bit quantization on the resident path too,
  done during load so peak RAM stays down; invalid `bits` values
  error instead of silently doing nothing. Measured on
  Qwen3-0.6B/CPU in `docs/advanced/quantization.md` (4-bit is
  roughly 3x slower per token; no fused kernel yet).
- Tool calling in code: `chat(messages, tools=[...])` returns a
  structured result with validated tool calls. Without `tools=`,
  `chat()` still returns a plain string.

### Changed

- Weights keep their checkpoint storage dtype instead of being
  upcast to float32: a bf16/fp16 checkpoint stays bf16/fp16 in RAM
  (resident and streamed), float32 stays float32. Granite MoE
  resident peak RSS dropped from 5.67–5.79 GiB to 2.75 GiB, and
  streamed at `memory_budget=1.0, expert_cache=0.25` from 1.27 GiB
  to 0.95 GiB, with streamed output identical to the bf16 resident
  run. Norm variance, RoPE angles, and router softmax still compute
  in float32 internally.
- `generate()`/`chat()` use the KV cache. A streamed Granite run
  that took about 24 minutes for 200 tokens takes under two
  minutes on the same machine.
- Checkpoint code no longer runs by default: `trust_remote_code`
  defaults to False, and a config asking for a local model file is
  refused unless you opt in.
- README and docs now label 0.2.1 as the latest release and the
  Next version as unreleased, so unreleased streaming work is not
  presented as installable. The OLMoE benchmark scope is stated
  plainly (5 questions, not 570), quantization claims are scoped
  to what was measured, and CPU is the verified device —
  CUDA/MPS/TPU runtime is still unverified on real hardware.
- The contributing guide now points at `work/*` branches into
  `dev`; `main` holds the released version only.

### Fixed

- The API server starts again (it crashed on startup).
  `/health`, `/v1/models`, `/v1/chat/completions` and
  `/v1/completions` are verified working.
- Chunked prefill with a non-empty KV cache used a causal mask
  that hid most of the cached prefix, silently corrupting logits.
- MoE prefill looped one small matmul per expert (~40 s for a
  64-token Granite forward); prefill-sized routed sets now use
  batched matmuls. Decode keeps the exact per-expert loop.
- OLMoE routing picked the smallest router weights instead of the
  largest, and OLMoE configs omitting `rms_norm_eps` failed to
  load at all.
- Bug-hunt fixes (PRs #32–#35): frequency penalty counts repeated
  tokens; invalid generation bounds raise instead of looping;
  batch generation no longer drops prompts silently and forwards
  logits processors; RL memory only hits on an exact prompt match;
  the server returns JSON 400/413 for malformed requests and
  `top_logprobs` returns the most likely tokens; first-forward
  crashes fixed for recurrent_gemma, phi3small, glm4_moe_lite,
  longcat_flash and kimi_k25; prompt-cache save/load works
  standalone; GGUF export permutes k_proj with the KV head count;
  evaluate rolling scores no longer score padding or return an
  empty list.
- The legacy MLX quantization tools (`awq`, `dwq`,
  `dynamic_quant`, `gptq`) now fail the same way from every entry
  route when `mlx` is missing or broken: `llmforge awq`, the
  `llmforge.awq` console script, and importing the module all say
  these are unported Apple Silicon tools and point at the engine
  `bits=` option, instead of a bare `No module named 'mlx'`
  traceback. The tools themselves are unchanged and still
  unverified on Apple Silicon; porting or retiring them is still
  an open decision.
- SSM (mamba2/falcon_h1/granitemoehybrid/jamba/nemotron_h/plamo2
  path): grouped heads were paired with the wrong group's B/C
  when there was more than one group and more than one head per
  group (`repeat` tiles, `repeat_interleave` groups), and padded
  positions decayed an incoming state even though the mask said
  to skip them. Both are fixed and checked against a step-by-step
  recurrence on synthetic CPU inputs, including chunked runs.
  `segsum` is now a prefix-sum difference instead of a
  materialised repeat/tril/cumsum over the whole matrix; on this
  machine that took a (1, 8, 256) masked segsum from about
  15.7 ms to about 6.3 ms. No real SSM checkpoint has run yet.
- `llmforge doctor` now warns when transformers is older than
  the `transformers>=5.0.0` pyproject asks for, and reports not
  ready instead of ready-then-weird-error. `examples/quickstart.py`
  takes `--device cpu|cuda|mps|tpu|auto` (default cpu) instead of
  hardcoding CPU.
- Conv1d layout in eight model families (jamba, kimi_linear, lfm2,
  lfm2_moe, nemotron_h, plamo2, qwen3_5, qwen3_next) was fed
  sequence-first into `nn.Conv1d`, which expects channels-first.
  Most crashed; one shape combination silently mixed channels. We
  transpose around the convolution now. The qwen families also had
  split sizes and an `F.rms_norm` normalized shape ported wrong.
  Covered by 8/8 tiny synthetic CPU forwards, including the silent
  cross-channel case. No real checkpoint of these families has run
  yet.

- Split sizes ported as cumulative cut points (afm7, falcon_h1,
  granitemoehybrid, mamba, mamba2, nemotron_h, qwen3_next, qwen3_5,
  dbrx, hunyuan sanitize) crashed or silently corrupted weights;
  `torch.split` takes segment sizes, and we pass those now.
- SSM `segsum` repeated with one size too many, so the decay came
  out 5D and `ssm_attn` crashed masked and unmasked. Masked
  left/right-pad runs now match the trimmed unmasked run, output
  and state.
- BitLinear fed packed uint8 bytes straight into the matmul and
  `bitnet_quantize` replaced weights with zeros. Ternary weights
  are unpacked and scaled now (inverted scale for HF checkpoints),
  and quantizing a linear ternarizes and copies its weight and
  bias. No fused kernel; unpacking materialises a float matrix.
- Attention sinks (gpt_oss, mimo_v2_flash) were treated as extra
  key/value tokens and crashed. A sink is a per-head logit in the
  softmax denominator; that is how it is applied now.
- Quantized KV cache was unreachable: `KVCache` had no
  `to_quantized`, so `--kv-bits` never fired, and
  `QuantizedKVCache` had no state/meta_state/trim/make_mask, so
  save/load silently dropped it. All of that works now, with
  group-size/bits validation and dtype preserved. Scales and
  biases are still full float tensors per token, so the saving is
  smaller than the bits suggest.

## [0.2.1] - 2026-12-15

First PyPI release, published as `zandrix-llmforge` because the plain
`llmforge` name on PyPI belongs to an unrelated package. The import
package and CLI are still called `llmforge`, so existing code doesn't
change. Install with `pip install zandrix-llmforge`. A clean install
from PyPI was verified (`llmforge --version` reports 0.2.1 and
`llmforge doctor` runs). Launch post drafts are in
`docs/LAUNCH_DRAFTS.md` for review, not posted anywhere.

Also made the project origin explicit: LLMForge started as a clone of
mlx-lm (MLX community / Apple MLX team) and was built from it. README
and ACKNOWLEDGMENTS now say so plainly, and `NOTICE.md` carries the
upstream MIT copyright and permission notice for the derived portions.

## [0.2.0] - 2026-12-15

First release prepared after a full audit of the inherited codebase.
Changes landed across three stacked pull requests (#1, #2, #3).

### Added

- `llmforge doctor` — environment report (versions, installed optional
  dependencies, detected devices, inference readiness), with `--json`
  output for bug reports. Works without torch/transformers installed.
- `examples/quickstart.py` — verified end-to-end example (see README demo).
- Lightweight, torch-free test suite: CLI tests, core-logic tests, and a
  compile-all-modules guard. Tests needing mlx/torch/models skip cleanly
  with a reason instead of erroring during collection.
- README banner, roadmap, and contributing pointers; this changelog and a
  release checklist (`docs/RELEASE_CHECKLIST.md`).

### Fixed

- `llmforge/server.py` did not compile (a syntax error masked a second
  indentation error); the advertised server was dead on arrival.
- Model loading crashed with
  `AttributeError: module 'safetensors' has no attribute 'torch'`
  because `safetensors.torch` was never imported. Found by running a real
  model end to end.
- `import llmforge`, `llmforge --help`, and `llmforge --version` required
  torch; public names are now lazy-loaded (PEP 562), API unchanged.
- CLI usage errors raised tracebacks and bad subcommands exited 0; now
  usage goes to stderr with exit code 2.
- Legacy MLX quantization commands (`awq`, `dwq`, `dynamic_quant`, `gptq`)
  and other missing-dependency paths now exit with a clear, actionable
  message instead of a traceback.
- Packaging metadata conflicted (version 0.1.0 vs 0.31.2 inherited from
  upstream mlx-lm, duplicated `setup.py` metadata, wrong homepage).
  `pyproject.toml` is now the single source of truth, the version is
  dynamic from `llmforge/_version.py`, and console scripts live in
  `[project.scripts]`.
- `requires-python` claimed `>=3.8` while the code needs 3.10+; aligned
  to `>=3.10` everywhere.
- README quickstart examples did not match the real API
  (`generate()`/`chat()` return strings; there is no `stream=`/`top_p=`
  kwarg, no `rl.score()`, no `"self_critique"` strategy, no `--bits`
  CLI flag). Examples corrected and verified.
- Model parameter count printed as `0.0B` for small models; now formatted
  as e.g. `4.9M` / `135M` / `0.6B`.
- Tool parsers used the undeclared `regex` package; added a stdlib `re`
  fallback and declared the dependency.
- README install instructions claimed `pip install llmforge`, but that
  PyPI name belongs to an unrelated placeholder package. Install from
  source until LLMForge publishes under its own distribution name
  (see `docs/RELEASE_CHECKLIST.md`).

### Known issues

- CI workflows are gated on the wrong repository name and never run;
  fixing them requires workflow-file permission (see release checklist).
- Legacy MLX quantization tools still require Apple Silicon + `mlx`;
  port-or-retire decision is on the roadmap.
- Real inference is verified on CPU with small models; large-model,
  quantization, and multi-device paths are not yet benchmarked.

## [0.1.0]

Initial public version under ZandrixAI: PyTorch-based LLM inference
(CPU/CUDA/MPS/TPU), quantization and offloading scaffolding, an
OpenAI-compatible server, LoRA/tuner support, GGUF conversion, and an
RL self-improvement layer, built on the mlx-lm architecture.
