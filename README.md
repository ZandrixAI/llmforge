# LLMForge

![LLMForge](assets/banner.svg)

[![GitHub stars](https://img.shields.io/github/stars/ZandrixAI/llmforge?style=flat)](https://github.com/ZandrixAI/llmforge/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/ZandrixAI/llmforge)](https://github.com/ZandrixAI/llmforge/commits/main)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-LLMForge%20Commercial-orange)](LICENSE)

**LLMForge** is a Python package for text generation and reinforcement learning self-improvement with large language models. Built on PyTorch, it supports CPU, GPU (CUDA), MPS (Apple Silicon), and TPU devices.

A note on where this came from: LLMForge started as a clone of [mlx-lm](https://github.com/ml-explore/mlx-lm) by the MLX community and the Apple MLX team. I took that codebase and reworked it to run on PyTorch across CPU, GPU, MPS, and TPU, instead of only on Apple Silicon. A lot of the structure and model code traces back to mlx-lm, so credit where it's due — see [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) and [NOTICE.md](NOTICE.md).

## Key Features

- **Multi-Device Support**: Run models on CPU, CUDA GPUs, Apple MPS, or TPU with automatic device detection
- **Streaming**: run a model under a memory budget (`memory_budget=8.0`, float GB of the selected device's memory — system RAM on CPU, VRAM on CUDA, MPS unified memory, TPU HBM) with weights streamed from disk through an LRU cache on that device — MoE experts (Granite MoE, OLMoE) or dense Qwen2/Qwen3 transformer layers, all verified on real checkpoints on CPU — streamed MMLU answers matched resident 570/570, see docs/guides/benchmarks.md; CUDA/MPS/TPU streaming is implemented but not yet verified on hardware (see the demo below)
- **Quantization & Offloading**: 4/8-bit weight quantization (`bits=`) and layer offloading options for larger models. These paths exist in code but are not benchmarked yet
- **RL Self-Improvement**: Improve outputs without fine-tuning using:
  - Self-critique (model critiques its own output)
  - Best-of-N sampling (generate N candidates, pick the best)
  - Iterative refinement (critique → improve → repeat)
  - Chain-of-thought verification
- **Streaming Generation**: Real-time token streaming with stop word support
- **Hugging Face Integration**: Easily use thousands of LLMs from the Hugging Face Hub
- **Thinking Filter**: Filter model's internal reasoning (`<think>` / `</think>` tags)

## Installation

Install it from PyPI:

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

Or install from source if you want the latest code:

```sh
git clone https://github.com/ZandrixAI/llmforge.git
cd llmforge
pip install -e .
```

Either way the import name and CLI stay the same: `import llmforge`
and the `llmforge` command.

### Check your environment

```sh
llmforge doctor          # versions, installed deps, detected devices
llmforge doctor --json   # same report as JSON (handy for bug reports)
```

`doctor`, `--help` and `--version` work even before the heavy runtime
dependencies (torch, transformers) are installed.

## Quick Start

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

### RL Self-Improvement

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

### Command Line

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
a 570-question MMLU streamed-vs-resident identity check in
docs/guides/benchmarks.md; inference only; `device="cuda"/"mps"/"tpu"` caches
streamed weights in device memory under the same budget, implemented
but not yet verified on hardware), and the speed tradeoff.

Dense Qwen models stream whole layers under the same parameter:
`InferenceEngine("Qwen/Qwen3-0.6B", device="cpu", memory_budget=0.65)`
keeps the 311 MB tied-embedding trunk resident and caches ~3 of 28
layers, with greedy token ids identical to resident. It is a RAM-for-time
trade: every token re-reads the evicted layers, so on this VM it ran
5.76 s/token at 1.41 GiB peak RSS against 0.61 s/token and 1.79 GiB
resident. See the guide above for the full table.

## Configuration Options

### Device Selection

```python
from llmforge import InferenceEngine

# Auto-detect (default)
engine = InferenceEngine("Qwen/Qwen3-0.6B")

# Force specific device
engine = InferenceEngine("Qwen/Qwen3-0.6B", device="cuda")   # NVIDIA GPU
engine = InferenceEngine("Qwen/Qwen3-0.6B", device="mps")     # Apple Silicon
engine = InferenceEngine("Qwen/Qwen3-0.6B", device="cpu")    # CPU
```

### Quantization & Offloading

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

### Generation Parameters

```python
response = engine.generate(
    prompt="Your prompt here",
    max_tokens=512,           # Maximum tokens to generate
    temperature=0.7,          # Sampling temperature (0 = greedy)
)

# The low-level CLI exposes more sampling controls:
#   llmforge generate --help   (--top-p, --top-k, --min-p, --seed, ...)
```

## Architecture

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

- Python 3.10+
- PyTorch 2.0+
- transformers 5.0+
- Additional dependencies listed in `pyproject.toml`

## Examples

Start with [`examples/quickstart.py`](examples/quickstart.py), then see
the `tests/` directory for more example scripts:

- `quick_run.py` - Basic inference
- `test_engine.py` - Full engine API test
- `test_rl.py` - RL self-improvement demo
- `test_devices.py` - Multi-device support
- `test_quant_offload.py` - Quantization and offloading

## Acknowledgements

LLMForge started as a clone of [mlx-lm](https://github.com/ml-explore/mlx-lm) and was built from it. The MLX community and the Apple MLX team did the original work on inference code and model implementations for Apple Silicon; this project ports that foundation to PyTorch so it runs on more hardware. Thank you to everyone who built and maintains mlx-lm.

Specifically, we acknowledge:

- **MLX-LM Community**: The upstream project LLMForge was cloned from — foundational inference code and model implementations
- **Apple MLX Team**: For creating the MLX framework mlx-lm is built on
- **Hugging Face**: For the Transformers library and model hub integration
- **PyTorch Team**: For the underlying deep learning framework
- **MLX Community**: For the extensive collection of optimized models in the [MLX Community](https://huggingface.co/mlx-community) Hub
- **NLTK Project**: For natural language processing tools used in quality scoring
- All contributors to open-source LLM research and tooling

## License

This project is licensed under the **LLMForge Commercial License** - see the [LICENSE](LICENSE) file for details. Portions derived from mlx-lm remain under its MIT license; see [NOTICE.md](NOTICE.md).

This license allows you to:
- ✅ Use for personal or commercial purposes
- ✅ Modify and create derivative works
- ✅ Re-sell the software

With the condition that if you redistribute or sell the software, you must include prominent acknowledgment: "This product includes LLMForge technology by ZandrixAI".

You may not use the name "LLMForge" or "ZandrixAI" as part of your own product name, brand, or trademark.

## Roadmap

- [ ] Port or retire the legacy MLX quantization tools (`awq`, `dwq`,
      `dynamic_quant`, `gptq`) — they currently require Apple Silicon + `mlx`
- [ ] Torch-based unit tests with tiny/mock models running in CI
- [x] Verified end-to-end demo with a small model (recorded in this README)
- [ ] OpenAI-compatible server polish (`/health`, `/version`, `/v1/models`, `/v1/chat/completions`, `/v1/completions` exist today; see `docs/advanced/server.md`)
- [x] v0.2.1 published on PyPI as `zandrix-llmforge` (2026-12-15)

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md),
then submit a Pull Request. The lightweight test suite runs without torch
or model downloads:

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
  url = {https://github.com/ZandrixAI/llmforge}
}
```
