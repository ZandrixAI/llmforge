# LLMForge

![LLMForge](assets/banner.svg)

[![GitHub stars](https://img.shields.io/github/stars/ZandrixLabs/llmforge?style=flat)](https://github.com/ZandrixLabs/llmforge/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/ZandrixLabs/llmforge)](https://github.com/ZandrixLabs/llmforge/commits/main)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-LLMForge%20Commercial-orange)](LICENSE)

**Version note:** the latest release on PyPI is **0.2.1**, and
`pip install zandrix-llmforge` gets you that. This README is from
the development branch (**Next**, unreleased), so some of what it
describes — `memory_budget` streaming in particular, and the numbers
that go with it — is not in 0.2.1 yet. To try the Next code, install
from source (below). Everything else here works the same in 0.2.1
unless a section says otherwise.

LLMForge runs Hugging Face language models on PyTorch. CPU is the path we've verified end to end on real checkpoints; CUDA, Apple MPS and TPU (via torch-xla) are implemented through the same `device=` argument but haven't been run on real hardware by us yet, and we'd rather say that up front. On top of inference there's an RL self-improvement layer for people who want the model to critique and revise its own output. You can use it from Python, from the `llmforge` command line, or through its HTTP server.

Where this came from, up front: LLMForge started as a clone of [mlx-lm](https://github.com/ml-explore/mlx-lm) by the MLX community and the Apple MLX team. We reworked that codebase to run on PyTorch across CPU, GPU, MPS, and TPU, instead of only on Apple Silicon. A lot of the structure and model code still traces back to mlx-lm, so credit where it's due — see [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) and [NOTICE.md](NOTICE.md).

## What it does

Device handling is automatic unless you pin it with `device=`. Models come straight from the Hugging Face Hub, chat templates and tokenizers included. Generation can stream token by token, with stop words, and there's a thinking filter that strips `<think>` / `</think>` blocks out of the output if you don't want the model's reasoning in your text.

The part we've spent the most time on lately is running models that don't fit in memory. Pass `memory_budget=8.0` — a float, in GB of the selected device's memory, so system RAM on CPU, VRAM on CUDA, MPS unified memory, TPU HBM — and weights stream from disk through an LRU cache on that device instead of loading resident. That covers MoE experts (Granite MoE, OLMoE) and dense Qwen2/Qwen3 transformer layers. On CPU this is verified on real checkpoints: streamed MMLU answers matched resident 570/570 for Granite, Qwen3 and Qwen2.5. OLMoE streamed correctly too, but only ran 5 questions on our slow test disk, so there's no 570-question number for it yet (docs/guides/benchmarks.md). CUDA/MPS/TPU streaming is implemented but not yet verified on hardware, and we'd rather say that plainly than imply otherwise. There's a worked example with numbers further down.

Quantization is there too: 4/8-bit weights via `bits=`. We have measured that on Qwen3-0.6B on CPU (model bytes 1137 MiB at 16-bit down to 533 MiB at 4-bit, at roughly 3x the seconds per token — see docs/advanced/quantization.md), and quantized streamed experts on Granite. Layer offloading for larger models exists in code but isn't benchmarked yet, and neither is quantization on large models or non-CPU devices.

The RL engine doesn't fine-tune anything. It generates, scores the output, and tries to do better — self-critique, best-of-N sampling, iterative refinement (critique → improve → repeat), chain-of-thought verification. Whether that's worth the extra tokens depends on the task. For a quick answer it usually isn't; for something you'd otherwise re-prompt three times, it can be.

## Installation

Install the latest release (0.2.1) from PyPI:

```sh
pip install zandrix-llmforge
```

Note the name: the plain `llmforge` name on PyPI belongs to an
unrelated package, so `pip install llmforge` does not install this
project.

On a CPU-only Linux machine, install the CPU build of PyTorch first,
otherwise pip pulls several GB of CUDA libraries you cannot use:

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install zandrix-llmforge
```

Keep those as two separate commands — `--index-url` replaces PyPI for
that command, so zandrix-llmforge itself has to come from the second
one. On macOS and Windows the plain install is already CPU/MPS-sized,
so no extra step is needed there.

Or install from source if you want Next, the unreleased development version described in this README:

```sh
git clone https://github.com/ZandrixLabs/llmforge.git
cd llmforge
pip install -e .
```

Either way the import name and CLI stay the same: `import llmforge`
and the `llmforge` command.

If something looks off after installing, start here:

```sh
llmforge doctor          # versions, installed deps, detected devices
llmforge doctor --json   # same report as JSON (handy for bug reports)
```

`doctor`, `--help` and `--version` work even before the heavy runtime
dependencies (torch, transformers) are installed.

## Quick start

### Python API

```python
from llmforge import InferenceEngine

# Create inference engine
engine = InferenceEngine("Qwen/Qwen3-0.6B")

response = engine.generate(
    "Explain quantum computing.",
    max_tokens=200,
    temperature=0.7,
)
print(response)
```

### RL self-improvement

```python
from llmforge import RLEngine

# Create RL engine directly
rl = RLEngine("Qwen/Qwen3-0.6B")

# Generate with self-improvement (strategies: "auto", "best_of_n",
# "refine", "expand", "consensus")
response = rl.generate(
    "Explain gravity.",
    strategy="refine",
    max_tokens=200,
)
print(response)

# Score text quality (0.0-1.0)
score = rl.scorer.score("Your generated text here")
print(f"Quality score: {score}")
```

### Chat API

```python
from llmforge import InferenceEngine

engine = InferenceEngine("Qwen/Qwen3-0.6B")

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is 2+2?"},
]

print(engine.chat(messages, max_tokens=50))
```

### Command line

```bash
# Generate text
llmforge generate --model Qwen/Qwen3-0.6B --prompt "Hello, how are you?"

# Chat REPL
llmforge chat --model Qwen/Qwen3-0.6B

# Check the CLI is installed correctly (no model download needed)
llmforge --help
llmforge --version
llmforge doctor

# HTTP server (OpenAI-style endpoints, default 127.0.0.1:8080)
llmforge server --model Qwen/Qwen3-0.6B
```

## Verified demo

This was run end to end on CPU (Python 3.12, torch 2.15+cpu,
transformers 5.27) against a tiny random-weight Qwen3
(`optimum-intel-internal-testing/tiny-random-qwen3`, ~35 MB download).
The weights are random, so the text is gibberish — the point is that
loading, tokenization, and generation all work through the real
`InferenceEngine` path:

```sh
python examples/quickstart.py
```

```
[llmforge] Model: optimum-intel-internal-testing/tiny-random-qwen3 | Params: 4.9M | Device: cpu | Bits: 16
 is is is is is is is is is is is is is is is is is is is is is is is is is is is is is is is is
```

The same script with a real (small) trained model, also verified on CPU:

```sh
python examples/quickstart.py HuggingFaceTB/SmolLM2-135M-Instruct --chat
```

```
[llmforge] Model: HuggingFaceTB/SmolLM2-135M-Instruct | Params: 135M | Device: cpu | Bits: 16
The capital of France is Paris.
```

A real mixture-of-experts model has also been verified on CPU
(2026-12-15, same environment, 4-core VM): IBM's
`ibm-granite/granite-3.1-1b-a400m-instruct` (1.33B total parameters,
32 experts per layer, top-8 routing, 24 layers) loaded through the
normal `InferenceEngine` path and generated greedily
(`temperature=0`, prompt `The capital of France is`):

```text
 Paris.

The capital of France is Paris.
Theodred II was a medieval B
```

That was 24 tokens at ~1.8-2.0 s/token with a peak RSS of 2.75 GiB:
the bf16 checkpoint now stays bf16 in RAM instead of being upcast to
float32 (which cost 5.67-5.79 GiB before, with slightly different
greedy text). Chat mode answered `Paris.` to the same question.
Other MoE families in `llmforge/models/` share the fixed expert-routing
code but have not had a verified end-to-end run yet.

The same Granite model also runs streamed from disk under a memory
budget, with identical greedy output. Passing `memory_budget` (a
float, in GB) selects a separate expert-streaming load path; without
it, loading is exactly as before:

```python
engine = InferenceEngine(
    "ibm-granite/granite-3.1-1b-a400m-instruct",
    device="cpu",
    memory_budget=1.0,
    expert_cache=0.25,
)
```

At `memory_budget=4.0` peak RSS was 2.82 GiB at 1.71 s/token (95.4%
expert-cache hit rate); at `memory_budget=1.0, expert_cache=0.25` it
was 0.95 GiB at 2.23 s/token, against 2.75 GiB resident, with token
ids identical to the bf16 resident run at both budgets. See
[docs/guides/expert_streaming.md](docs/guides/expert_streaming.md)
for what the budget covers, the current scope (Granite MoE, OLMoE
and dense Qwen2/Qwen3 verified on real checkpoints on CPU, including
a 570-question MMLU streamed-vs-resident identity check for
Granite/Qwen3/Qwen2.5 in docs/guides/benchmarks.md — OLMoE ran
5 questions there; inference only; `device="cuda"/"mps"/"tpu"` caches
streamed weights in device memory under the same budget, implemented
but not yet verified on hardware), and the speed tradeoff.

Dense Qwen models stream whole layers under the same parameter:
`InferenceEngine("Qwen/Qwen3-0.6B", device="cpu", memory_budget=0.65)`
keeps the 311 MB tied-embedding trunk resident and caches ~3 of 28
layers, with greedy token ids identical to resident. It is a RAM-for-time
trade: every token re-reads the evicted layers, so on this VM a
24-token greedy run took 5.76 s/token at 1.41 GiB peak RSS against
0.61 s/token and 1.79 GiB resident. Longer 200-token runs at the
same budget measured 1.16–1.27 s/token — at this budget the speed
is mostly page-cache pressure, so treat any single number as
run-specific. See the guide above for the full table.

## Configuration

Device selection is one argument. Leave it out and we detect what's available; set it when you want to force a particular device — or when detection picks something you didn't mean.

```python
from llmforge import InferenceEngine

# Auto-detect (default)
engine = InferenceEngine("Qwen/Qwen3-0.6B")

# Force specific device
engine = InferenceEngine("Qwen/Qwen3-0.6B", device="cuda")   # NVIDIA GPU
engine = InferenceEngine("Qwen/Qwen3-0.6B", device="mps")     # Apple Silicon
engine = InferenceEngine("Qwen/Qwen3-0.6B", device="cpu")    # CPU
```

Quantization and offloading, for models that are too big to load as-is. Quantization is measured on a small model on CPU (above); offloading, and quantization at large-model scale, aren't benchmarked yet.

```python
from llmforge import InferenceEngine

# 4-bit quantization (reduces size by 4x)
engine = InferenceEngine("meta-llama/Llama-3-8B", bits=4)

# Layer offloading for massive models (GPU ↔ CPU)
engine = InferenceEngine("meta-llama/Llama-3-70B", bits=4, offload=True)

# Use Accelerate for disk offloading
engine = InferenceEngine.from_pretrained(
    "meta-llama/Llama-3-405B",
    bits=4,
    use_accelerate=True
)
```

Generation parameters are the usual ones:

```python
response = engine.generate(
    prompt="Your prompt here",
    max_tokens=512,           # Maximum tokens to generate
    temperature=0.7,          # Sampling temperature (0 = greedy)
)

# The low-level CLI exposes more sampling controls:
#   llmforge generate --help   (--top-p, --top-k, --min-p, --seed, ...)
```

## How the code is laid out

Roughly, `BaseEngine` handles the shared work and the two engines build on it:

```
BaseEngine
├── Device detection, model loading
├── Quantization (4-bit, 8-bit)
├── Tensor parallelism
├── KV cache management
│
└── InferenceEngine
    ├── Sampling (top-k, top-p, temperature)
    ├── Stop words, thinking filter
    ├── Streaming generation
    └── Chat API
        │
        └── RLEngine
            ├── QualityScorer (heuristic)
            ├── Best-of-N strategy
            ├── Self-critique strategy
            ├── Iterative refinement
            └── Chain-of-thought verification
```

## Requirements

Python 3.10+, PyTorch 2.0+, transformers 5.0+. The rest is in `pyproject.toml`.

## Examples

Start with [`examples/quickstart.py`](examples/quickstart.py). There are more scripts under `tests/` — `quick_run.py` for basic inference, `test_engine.py` and `test_rl.py` for the engine and RL APIs, `test_devices.py`, and `test_quant_offload.py`.

## Acknowledgements

LLMForge started as a clone of [mlx-lm](https://github.com/ml-explore/mlx-lm) and was built from it. The MLX community and the Apple MLX team did the original work on inference code and model implementations for Apple Silicon; this project ports that foundation to PyTorch so it runs on more hardware. Thank you to everyone who built and maintains mlx-lm.

Thanks also to Hugging Face for Transformers and the model hub, the PyTorch team, the [MLX Community](https://huggingface.co/mlx-community) for its collection of optimized models, and the NLTK project, which we use in quality scoring. And to everyone else contributing to open-source LLM tooling — a lot of this only works because that work is public.

## License

This project is licensed under the LLMForge Commercial License — see the [LICENSE](LICENSE) file for the actual terms. Portions derived from mlx-lm remain under its MIT license; see [NOTICE.md](NOTICE.md).

In short, the license allows you to:

- use it for personal or commercial purposes
- modify it and create derivative works
- re-sell the software

With the condition that if you redistribute or sell the software, you must include prominent acknowledgment: "This product includes LLMForge technology by Zandrix".

You may not use the name "LLMForge" or "Zandrix" as part of your own product name, brand, or trademark.

## Roadmap

- [ ] Port or retire the legacy MLX quantization tools (`awq`, `dwq`,
      `dynamic_quant`, `gptq`) — they currently require Apple Silicon + `mlx`
- [ ] Torch-based unit tests with tiny/mock models running in CI
- [x] Verified end-to-end demo with a small model (recorded in this README)
- [ ] OpenAI-compatible server polish (`/health`, `/version`, `/v1/models`, `/v1/chat/completions`, `/v1/completions` exist today; see `docs/advanced/server.md`)
- [x] v0.2.1 published on PyPI as `zandrix-llmforge` (2026-12-15)

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) first, then send a pull request. The lightweight test suite runs without torch or model downloads:

```sh
python -m unittest discover -s tests
```

Tests that need mlx, torch, or a downloaded model skip themselves with a
reason when those are unavailable.

## Citation

If you use LLMForge in your research, please cite:

```bibtex
@software{llmforge,
  title = {LLMForge: LLM Inference and RL Self-Improvement Engine},
  author = {LLMForge Contributors},
  year = {2025},
  url = {https://github.com/ZandrixLabs/llmforge}
}
```
