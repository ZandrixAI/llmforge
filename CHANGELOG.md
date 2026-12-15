# Changelog

All notable changes to LLMForge are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Expert streaming: passing `memory_budget` (a float, in GB, e.g.
  `memory_budget=8.0`) to `InferenceEngine`/`BaseEngine`/`load`, or
  `--memory-budget 8.0` to `llmforge generate`, selects a separate
  load path that keeps MoE experts in the checkpoint on disk and
  fetches routed experts through a byte-budgeted LRU cache. The
  existing resident load path is unchanged and stays the default.
  Supported families: Granite MoE (fused stacked experts, verified
  against the resident run with identical greedy token ids at two
  budgets) and OLMoE (separate gate/up/down experts; layout code and
  synthetic tests in place, real-model streamed run not yet verified)
  on CPU. Also fixed OLMoE routing picking the smallest router
  weights instead of the largest, and OLMoE configs omitting
  `rms_norm_eps` failing to load at all. Inspired by
  FareedKhan-dev/kimi-k3-in-c (idea only, no code taken).
- Weights now keep their checkpoint storage dtype instead of being
  upcast to float32: a bf16/fp16 checkpoint stays bf16/fp16 in RAM
  (resident and streamed), float32 stays float32. Granite MoE
  resident peak RSS dropped from 5.67-5.79 GiB to 2.75 GiB, and
  streamed at `memory_budget=1.0, expert_cache=0.25` from 1.27 GiB
  to 0.95 GiB, with streamed output identical to the bf16 resident
  run. Norm variance, RoPE angles, and router softmax still compute
  in float32 internally.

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
