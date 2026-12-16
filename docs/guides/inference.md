# Inference Guide

`InferenceEngine` is what most people use llmforge through. It inherits from `BaseEngine`, which handles device detection, model loading, and quantization, and adds text generation and chat on top.

## Basic usage

Plain generation takes a prompt string:

```python
from llmforge import InferenceEngine

# Initialize engine with default settings
engine = InferenceEngine("Qwen/Qwen3-0.6B")

# Generate text
prompt = "Write a short story about a robot"
result = engine.generate(prompt, max_tokens=128, temperature=0.7)
print(result)
```

Chat takes a list of messages instead, in the usual system/user/assistant shape:

```python
from llmforge import InferenceEngine

engine = InferenceEngine("Qwen/Qwen3-0.6B")

# Define messages
messages = [
    {"role": "system", "content": "You are a helpful Python coding assistant."},
    {"role": "user", "content": "How do I read a file in Python?"},
    {"role": "assistant", "content": "You can use the built-in `open()` function."},
    {"role": "user", "content": "How about writing?"},
]

# Generate response
response = engine.chat(messages, max_tokens=256, temperature=0.7)
print(response)
```

## Devices

By default the engine picks a device for you:

```python
# Automatically selects best device: CUDA > TPU > MPS > CPU
engine = InferenceEngine("Qwen/Qwen3-0.6B")
```

If you'd rather choose — say you have a GPU but want the model on CPU anyway — pass `device=`:

```python
from llmforge import InferenceEngine

# Use specific device
engine = InferenceEngine(
    "Qwen/Qwen3-0.6B",
    device="cuda"   # or "cpu", "mps", "tpu", "auto"
)
```

And if you're not sure what llmforge can see on your machine:

```python
from llmforge.base_engine import available_devices

devices = available_devices()
for name, info in devices.items():
    print(f"{name}: {info}")
```

## Quantization

Pass `bits=` to load the weights at lower precision and use less memory:

```python
from llmforge import InferenceEngine

# 4-bit quantization (75% size reduction)
engine = InferenceEngine(
    "Qwen/Qwen3-0.6B",
    bits=4
)

# 8-bit quantization (50% size reduction)
engine = InferenceEngine(
    "Qwen/Qwen3-0.6B", 
    bits=8
)

# Full precision (no quantization)
engine = InferenceEngine(
    "Qwen/Qwen3-0.6B", 
    bits=16
)
```

Those percentages are weight size. What you actually save in RAM depends on the model and what else is resident, so measure before you count on a number.

## Generation parameters

The parameters are:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prompt` | str | required | Input prompt |
| `max_tokens` | int | 128 | Maximum tokens to generate |
| `temperature` | float | 0.7 | Sampling temperature (0=greedy, 1=random) |

Temperature is the one people fiddle with most. Rough guide:

| Temperature | Use Case |
|------------|----------|
| 0.0 | Code generation, factual answers |
| 0.1-0.3 | Precise, focused responses |
| 0.4-0.7 | Balanced (default) |
| 0.8-1.0 | Creative, diverse outputs |

## Bigger models: tensor parallelism and offloading

For models that don't fit on one device, there's tensor parallelism to shard across devices:

```python
from llmforge import InferenceEngine

engine = InferenceEngine(
    "meta-llama/Llama-3.2-70B-Instruct",
    tensor_parallel=True  # Auto-shard across devices
)
```

Or layer offloading, which moves layers to CPU as needed:

```python
from llmforge import InferenceEngine

engine = InferenceEngine(
    "meta-llama/Llama-3.1-70B",
    offload=True,  # Move layers to CPU as needed
    bits=4
)
```

## When a device isn't there

Asking for a device that isn't available raises `RuntimeError`, so you can catch it and fall back yourself:

```python
from llmforge import InferenceEngine

try:
    engine = InferenceEngine("Qwen/Qwen3-0.6B", device="cuda")
except RuntimeError as e:
    print(f"Device error: {e}")
    # Fall back to CPU
    engine = InferenceEngine("Qwen/Qwen3-0.6B", device="cpu")
```

## Tool calling (both connection methods)

Pass OpenAI-style function schemas to `chat()` and you get a structured `ChatResult` back instead of a string — the same call the HTTP server returns in `tool_calls`:

```python
from llmforge import InferenceEngine

engine = InferenceEngine("Qwen/Qwen2.5-0.5B-Instruct", device="cpu")
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]
result = engine.chat(
    [{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
    tools=tools, temperature=0,
)
print(result.tool_calls)
# [{'id': 'call_...', 'type': 'function',
#   'function': {'name': 'get_weather', 'arguments': {'city': 'Paris'}}}]
```

Calls are validated against the schemas (function exists, required arguments present, types match); an invalid call gets one repair retry with the error fed back, then a clear `ToolCallError`. Without `tools=`, `chat()` returns a plain string as before. A model with no tool calling raises a clear error. llmforge only proposes calls — executing them, and any permission or online/offline decision, stays in your app. Verified offline on Qwen2.5-0.5B-Instruct: the code method and `POST /v1/chat/completions` returned the same `get_weather` call, and feeding the tool result back as a `tool` message produced the final answer. Constrained decoding is not implemented yet; calls are parsed and validated after generation.

## Next

The [RL Engine Guide](rl_engine.md) covers the self-improvement strategies, [Chat API](chat.md) the interactive chat interface, and [Quantization](../advanced/quantization.md) goes deeper on `bits=`.
