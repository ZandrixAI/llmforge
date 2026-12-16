# Examples

Copy-paste starting points. These all use Llama-3.2-1B-Instruct.

## Basic generation

```python
from llmforge import InferenceEngine

engine = InferenceEngine("meta-llama/Llama-3.2-1B-Instruct")
result = engine.generate("Hello, how are you?", max_tokens=64)
print(result)
```

## Chat with a system prompt

```python
from llmforge import InferenceEngine

engine = InferenceEngine("meta-llama/Llama-3.2-1B-Instruct")

messages = [
    {"role": "system", "content": "You are a helpful Python coding assistant."},
    {"role": "user", "content": "How do I read a file in Python?"},
]

response = engine.chat(messages, max_tokens=256)
print(response)
```

## RL engine with memory

Ask it a few similar questions in a row and watch the memory hits. That's the point of this one:

```python
from llmforge import RLEngine

engine = RLEngine("meta-llama/Llama-3.2-1B-Instruct")

for i in range(5):
    result = engine.generate(f"What is {i+1} + {i+1}?", max_tokens=64)
    print(f"Q: What is {i+1} + {i+1}?")
    print(f"A: {result}")
    print()

stats = engine.get_stats()
print(f"Memory hits: {stats['memory_hits']}")
```

## Several prompts in a loop

Just a loop over `generate()`, one prompt at a time:

```python
from llmforge import InferenceEngine

engine = InferenceEngine("meta-llama/Llama-3.2-1B-Instruct")

prompts = [
    "Write a haiku",
    "Explain AI",
    "What is Python?",
]

for prompt in prompts:
    result = engine.generate(prompt, max_tokens=64)
    print(f"Q: {prompt}")
    print(f"A: {result}\n")
```

## Streaming

For token-by-token output you go a level down, to `load()` and `stream_generate()`:

```python
from llmforge import load
from llmforge.generate import stream_generate
from llmforge.models.cache import make_prompt_cache
from llmforge.sample_utils import make_sampler

model, tokenizer = load("meta-llama/Llama-3.2-1B-Instruct")
prompt = tokenizer.encode("Tell me a story", add_special_tokens=True)

sampler = make_sampler(temp=0.8)
cache = make_prompt_cache(model)

for output in stream_generate(
    model, tokenizer, prompt,
    max_tokens=128,
    sampler=sampler,
    prompt_cache=cache
):
    print(output.text, end="")
```

## Custom sampler

```python
from llmforge import InferenceEngine
from llmforge.sample_utils import make_sampler

engine = InferenceEngine("meta-llama/Llama-3.2-1B-Instruct")

sampler = make_sampler(
    temp=0.9,
    top_p=0.95,
    top_k=50,
)
# `sampler` is a callable over logits; pass it to stream_generate()
# (see the streaming example above). InferenceEngine.generate() itself
# only takes prompt, max_tokens, and temperature.
```

That last comment is worth repeating in plain text: `InferenceEngine.generate()` doesn't take a sampler. If you want `top_p` or `top_k` control, you're in `stream_generate()` territory, like the streaming example above.
