---
title: Home
---

# LLMForge

LLM inference on PyTorch, with an RL self-improvement layer on top.

**Version note:** the latest release on PyPI is **0.2.1**. These
docs describe **Next**, the unreleased development version, so
`memory_budget` streaming and its benchmark numbers are not in the
0.2.1 install yet. `pip install zandrix-llmforge` gives you 0.2.1;
installing from source gives you Next.

First, where this came from: LLMForge started as a clone of [mlx-lm](https://github.com/ml-explore/mlx-lm) by the MLX community and the Apple MLX team. The code that used the `mlx` package was changed to use PyTorch instead, so it runs on PyTorch across devices. CPU is verified end to end; CUDA, MPS and TPU (via torch-xla) are implemented but not yet verified on real hardware. Credit for the foundation goes to the mlx-lm community — see the acknowledgements page.

## What it does

You give it a Hugging Face model id and it loads the model, tokenizer, and chat template, then generates — from Python, the CLI, or the OpenAI-style HTTP server. Device detection is automatic unless you pin `device=` yourself (CPU is the verified path today; CUDA/MPS/TPU are implemented, hardware-unverified). Generation can stream token by token if you're building something interactive.

If a model doesn't fit in memory, `memory_budget` is the knob to reach for. It's a float in GB of the selected device's memory — system RAM on CPU, VRAM on CUDA, MPS unified memory, TPU HBM — and under a budget, weights stream from disk through an LRU cache on that device: MoE experts for Granite MoE and OLMoE, whole transformer layers for dense Qwen2/Qwen3. On CPU we've verified this on real checkpoints, including streamed MMLU answers matching resident 570/570 for Granite, Qwen3 and Qwen2.5 (OLMoE ran 5 questions on our test disk, not 570); the Granite model in the README runs at 0.95 GiB peak RSS under `memory_budget=1.0, expert_cache=0.25`, against 2.75 GiB resident, with identical token ids. The tradeoff is speed, since evicted weights get re-read. CUDA/MPS/TPU streaming is implemented but not yet verified on hardware. The details and full numbers are in the [expert streaming guide](guides/expert_streaming.md) and [benchmarks](guides/benchmarks.md), rather than repeated here.

There's also 4/8-bit quantization (`bits=`), measured on Qwen3-0.6B on CPU and on streamed Granite experts (see the quantization guide), and layer offloading for larger models, which exists in code but isn't benchmarked yet — and neither is quantization on large models or non-CPU devices.

The RL engine is separate from all that. It doesn't fine-tune; it generates a response, scores it, and tries to improve it with self-critique, best-of-N sampling, or iterative refinement. It keeps a SQLite memory of high-quality responses and recalls them for similar prompts. That costs extra tokens, so it's worth it for some tasks and overkill for others.

## Install

```bash
pip install zandrix-llmforge
llmforge doctor
```

Note the name: the plain `llmforge` name on PyPI belongs to an unrelated package, so `pip install llmforge` does not install this project. The import name and CLI stay `llmforge`.

On a CPU-only Linux machine, install the CPU build of PyTorch first, otherwise pip pulls several GB of CUDA libraries you cannot use:

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install zandrix-llmforge
```

Keep those as two separate commands — `--index-url` replaces PyPI for that command, so zandrix-llmforge itself has to come from the second one. On macOS and Windows the plain install is already CPU/MPS-sized, so no extra step is needed there.

Or install from source for Next (unreleased):

```bash
git clone https://github.com/ZandrixLabs/llmforge.git
cd llmforge
pip install -e .
```

## Quick start

Basic inference:

```python
from llmforge import InferenceEngine

# Create inference engine - auto-detects best device
engine = InferenceEngine("Qwen/Qwen3-0.6B")

# Generate text
response = engine.generate("Explain quantum computing in simple terms.")
print(response)
```

Chat mode takes the usual list of role/content messages:

```python
from llmforge import InferenceEngine

engine = InferenceEngine("Qwen/Qwen3-0.6B")

messages = [
    {"role": "system", "content": "You are a helpful coding assistant."},
    {"role": "user", "content": "How do I read a file in Python?"},
]

response = engine.chat(messages, max_tokens=256)
print(response)
```

And the RL engine, if you want the self-improvement strategies:

```python
from llmforge import RLEngine

# Create RL engine with memory
rl = RLEngine("Qwen/Qwen3-0.6B")

# Generate with auto-improvement
response = rl.generate("Explain gravity", strategy="auto")
print(response)

# Memory improves over time!
stats = rl.get_stats()
print(f"Generations: {stats['generations']}, Memory hits: {stats['memory_hits']}")
```

## How it's put together

`InferenceEngine` handles generation and chat, `RLEngine` adds the self-improvement strategies and SQLite memory, and the server exposes OpenAI-style endpoints. Underneath, `BaseEngine` does the shared work: device detection, model loading, quantization, tensor parallelism.

```mermaid
graph TD
    subgraph "LLMForge"
        A[User Code] --> B[InferenceEngine]
        A --> C[RLEngine]
        A --> D[Server]

        B --> E[BaseEngine]
        C --> E

        E --> F[Device Layer]
        E --> G[Model Loading]
        E --> H[Quantization]
        E --> I[Tensor Parallelism]

        F --> J[CPU]
        F --> K[CUDA]
        F --> L[MPS]
        F --> M[TPU]
    end
    
    N[HuggingFace Models] --> G
    O[SQLite Memory] --> C
```

## Links

The code is on [GitHub](https://github.com/ZandrixLabs/llmforge) — [issues](https://github.com/ZandrixLabs/llmforge/issues) are the place for bug reports, and `llmforge doctor --json` output helps. Releases go to [PyPI](https://pypi.org/project/zandrix-llmforge/).

## License

LLMForge is licensed under the LLMForge Commercial License (see the License page): personal and commercial use, modification, and re-sale are allowed, with prominent acknowledgment required if you redistribute or sell it. Portions derived from mlx-lm remain under its MIT license.
