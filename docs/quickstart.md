# Quick Start

Install it, run a generation, have a short chat.

## Install

```bash
pip install zandrix-llmforge
llmforge doctor
```

(The plain `llmforge` name on PyPI is a different package — always install `zandrix-llmforge`. `llmforge doctor` checks your environment and detected devices; add `--json` for a machine-readable report.)

## Generate something

```python
from llmforge import InferenceEngine

# Create engine - auto-detects best device (CPU/GPU/MPS)
engine = InferenceEngine("Qwen/Qwen3-0.6B")

# Generate text
response = engine.generate("Write a short poem about AI")
print(response)
```

## Chat

Same engine, but with messages instead of a raw prompt:

```python
from llmforge import InferenceEngine

engine = InferenceEngine("Qwen/Qwen3-0.6B")

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is Python?"},
]

response = engine.chat(messages, max_tokens=128)
print(response)
```

## The RL engine

`RLEngine` wraps the same generation with self-improvement strategies and a memory of past responses:

```python
from llmforge import RLEngine

# Create RL engine with memory
rl = RLEngine("Qwen/Qwen3-0.6B")

# Generate with auto-improvement strategies
for i in range(3):
    response = rl.generate(f"Explain concept {i+1}", max_tokens=128)
    print(f"Response {i+1}: {response[:100]}...")
    print("-" * 50)

# Check stats
stats = rl.get_stats()
print(f"Total generations: {stats['generations']}")
print(f"Memory hits: {stats['memory_hits']}")
```

The [RL Engine guide](guides/rl_engine.md) explains what each strategy does.

## From the command line

There's a chat REPL:

```bash
llmforge chat --model Qwen/Qwen3-0.6B
```

Options (see `llmforge chat --help` for the full list):
- `--temp 0.8` - Sampling temperature (default 0.0)
- `--max-tokens 512` / `-m 512` - Maximum tokens (default 256)
- `--system-prompt "You are helpful"` - System prompt
- `--top-p`, `--seed`, `--adapter-path` - sampling / LoRA adapter

In the REPL, `q` quits, `r` resets the conversation, `h` shows help. Always pass `--model`: the built-in default is an mlx-community 4-bit repo inherited from mlx-lm, not a model we recommend here.

And one-shot generation:

```bash
llmforge generate --model Qwen/Qwen3-0.6B --prompt "Write a haiku"
# or read the prompt from stdin:
echo "Write a haiku" | llmforge generate --model Qwen/Qwen3-0.6B --prompt -
```

## How much memory do models take?

Rough weight sizes only (params x bytes per weight) — actual memory use is higher, and large models are not benchmarked with LLMForge yet. Treat the 70B row as arithmetic, not a promise.

| Model | Size | Memory (FP16) | Memory (INT4) |
|-------|------|---------------|---------------|
| Qwen3-0.6B | 0.6B | 1.2GB | 0.3GB |
| Llama-3.2-1B | 1B | 2GB | 0.5GB |
| Llama-3.2-3B | 3B | 6GB | 1.5GB |
| Llama-3.2-8B | 8B | 16GB | 4GB |
| Llama-3.1-70B | 70B | 140GB | 35GB |

## Where to go next

The [Inference Guide](guides/inference.md) covers generation in more depth, [Quantization](advanced/quantization.md) is how you fit a bigger model in less memory, and [Server](advanced/server.md) runs llmforge as an API server if you'd rather talk to it over HTTP.
