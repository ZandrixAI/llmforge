# RLEngine API

`RLEngine` extends `InferenceEngine` with self-improvement
strategies and a SQLite-backed memory of past generations. If you
just want text out of a model, you don't need this class;
`InferenceEngine` is simpler and there's less to go wrong.

## Class Definition

```python
class RLEngine(InferenceEngine):
    def __init__(
        self,
        model_name: str,
        device: Optional[str] = None,
        bits: int = 16,
        offload: bool = False,
        memory_db: str = None,
    )
```

## Methods

### generate()

```python
def generate(
    self,
    prompt: str,
    max_tokens: int = 128,
    strategy: str = "auto"
) -> str
```

Generate, but with the strategy machinery and memory lookup in the
loop. Which strategy runs is up to `strategy` below — `"auto"` lets
the engine choose.

Parameters:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prompt` | str | required | Input prompt |
| `max_tokens` | int | 128 | Maximum tokens to generate |
| `strategy` | str | "auto" | Strategy: "auto", "best_of_n", "refine", "expand", "consensus" |

Returns: Generated text string.

### get_stats()

```python
def get_stats(self) -> Dict
```

How much work the engine has done so far. The shape is small: 

Returns:
```python
{
    "generations": 100,
    "memory_hits": 25
}
```

### search_memory()

```python
def search_memory(
    self,
    prompt: str,
    limit: int = 3
) -> List[Dict]
```

Look through stored generations for prompts similar to this one.
Useful for checking what the memory actually contains before you
wonder why a response looks familiar.

Parameters:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prompt` | str | required | Search query |
| `limit` | int | 3 | Maximum results |

Returns:
```python
[
    {
        "prompt": "...",
        "response": "...",
        "strategy": "refine",
        "quality_score": 0.8
    }
]
```

## Inner Classes

### QualityScorer

```python
class QualityScorer:
    def score(self, text: str) -> float
```

Score a response from 0.0 to 1.0, higher being better.

### MemoryDB

```python
class MemoryDB:
    def __init__(self, db_path: str = "llmforge_memory.db")
    def store(self, prompt: str, response: str, strategy: str, quality_score: float)
    def recall(self, prompt: str, limit: int = 3) -> List[Dict]
    def get_best(self, prompt: str) -> Optional[str]
    def close(self)
```

The SQLite store behind the memory features. You normally don't
touch this directly; `RLEngine` owns one. It's listed here because
the database file (`llmforge_memory.db` by default) is the thing
that appears in your working directory.