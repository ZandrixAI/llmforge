# RL Engine Guide

`RLEngine` extends `InferenceEngine` with self-improvement strategies and a persistent memory. The idea: instead of taking the first response the model gives you, generate, score it, and try again if it isn't good enough. Good responses get stored in SQLite so similar prompts can recall them later.

Whether that's worth it depends on your use case. It costs extra generations. For a lot of prompts plain `InferenceEngine` is fine, and we'd start there.

## Basic usage

```python
from llmforge import RLEngine

# Initialize RL engine with memory
engine = RLEngine("meta-llama/Llama-3.2-1B-Instruct")

# Generate with auto strategy selection
result = engine.generate(
    "Explain quantum computing",
    max_tokens=256,
    strategy="auto"  # or "best_of_n", "refine", "expand", "consensus"
)
print(result)
```

## Strategies

There are four, plus `auto` if you don't want to pick.

Best-of-N generates multiple candidates and selects the best:

```python
result = engine.generate(
    "Write a haiku about spring",
    max_tokens=64,
    strategy="best_of_n"
)
```

Refine generates, scores, and improves if needed:

```python
result = engine.generate(
    "What is machine learning?",
    max_tokens=128,
    strategy="refine"
)
```

Expand forces detailed, expanded responses. Useful when the model keeps answering in one line and you wanted more than that:

```python
result = engine.generate(
    "List the planets",
    max_tokens=128,
    strategy="expand"
)
```

Consensus generates multiple and picks via consensus:

```python
result = engine.generate(
    "Explain gravity",
    max_tokens=128,
    strategy="consensus"
)
```

## Memory

The engine stores good responses automatically, and later prompts that look similar can trigger a recall instead of a fresh generation:

```python
# First generation is stored
result = engine.generate("Hello world", max_tokens=64)

# Later, similar prompts trigger memory recall
result = engine.generate("Hi there", max_tokens=64)
# Output: [Memory hit!] ...
```

You can search what's in there yourself:

```python
# Search for similar past responses
memories = engine.search_memory("python tutorial", limit=5)

for mem in memories:
    print(f"Strategy: {mem['strategy']}")
    print(f"Score: {mem['quality_score']}")
    print(f"Response: {mem['response'][:100]}...")
```

And get counts:

```python
stats = engine.get_stats()
print(f"Total generations: {stats['generations']}")
print(f"Memory hits: {stats['memory_hits']}")
```

If the memory hits stay at zero, the strategies are doing all the work and the database is just growing. Worth checking now and then.

## Custom memory DB

By default the memory lives in a SQLite file; point `memory_db=` somewhere else if you want it kept apart per project, or just not in your working directory:

```python
from llmforge import RLEngine

# Custom SQLite database path
engine = RLEngine(
    "meta-llama/Llama-3.2-1B-Instruct",
    memory_db="/path/to/custom_memory.db"
)
```

## How `auto` picks

When `strategy="auto"`, the engine chooses based on the prompt. It's simple heuristics, not anything learned:

| Prompt Type | Strategy |
|------------|----------|
| Short (<20 chars) | expand |
| Contains "explain", "describe", "what is" | refine |
| Contains "create", "write", "list", "make" | expand |
| Default | refine |

So "Explain gravity" gets refine, "Write a haiku" gets expand, and anything short gets expand whether it needed it or not. If that guessing annoys you, pass a strategy explicitly.
