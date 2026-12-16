# BaseEngine API

`BaseEngine` is the shared base the other engines build on: model
loading, device handling, quantization, and the forward pass all live
here. Most people won't instantiate it directly — `InferenceEngine`
is usually what you want — but the constructor arguments below are
the ones the subclasses inherit, so this page is worth a skim anyway.

## Class Definition

```python
class BaseEngine:
    def __init__(
        self,
        model_name: str,
        device: Optional[str] = None,
        tensor_parallel: Optional[bool] = None,
        bits: int = 16,
        offload: bool = False,
        memory_budget: Optional[float] = None,
        expert_cache: Optional[float] = None,
    )
```

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model_name` | str | required | HuggingFace model name or local path |
| `device` | str | "auto" | Device: "auto", "cuda", "cpu", "mps", "tpu" |
| `tensor_parallel` | bool | True | Auto-shard across devices |
| `bits` | int | 16 | Quantization bits: 16 (full), 8 (INT8), 4 (INT4) |
| `offload` | bool | False | Enable layer offloading |
| `memory_budget` | float | None | Memory budget in GB of the selected device's memory (system RAM on cpu, VRAM on cuda, MPS unified memory, TPU HBM); passing it selects the streaming load path — MoE experts for granitemoe/olmoe, dense layers for qwen2/qwen3, cached on that device (see the streaming guide) |
| `expert_cache` | float | None | Streamed-weight cache size in GB; only with `memory_budget` |

## Methods

### from_pretrained()

```python
@classmethod
def from_pretrained(
    cls,
    model_name: str,
    bits: Optional[int] = None,
    device: Optional[str] = None,
    offload: Optional[bool] = None,
    use_accelerate: bool = False,
    memory_budget: Optional[float] = None,
    expert_cache: Optional[float] = None,
) -> "BaseEngine"
```

Load a model with quantization and offloading decided for you. Note
that the defaults here aren't the constructor's defaults, so check
the signature above rather than assuming they match.

### streaming_stats()

```python
def streaming_stats(self) -> dict
```

Cache and budget stats for a streamed model. Only meaningful if you
loaded with `memory_budget` — that's the path that has a cache to
report on. See the streaming guide for what the numbers mean.

### _forward()

```python
def _forward(
    self,
    input_ids: torch.Tensor
) -> torch.Tensor
```

One forward pass, no KV cache, returns the last-token logits. It's
the simple path, and it's mostly here for completeness: generation
doesn't use it, it uses `generate_step` with a real prompt cache
instead.

### _get_eos_ids()

```python
def _get_eos_ids(self) -> set
```

The end-of-sequence token IDs for this model, as a set.

## Module Functions

### available_devices()

```python
def available_devices() -> dict
```

What devices this machine has, as a dict. Handy for a quick sanity
check before you blame the model for running on CPU: 

```python
{
    "cuda": {"name": "CUDA (RTX 3090)", "available": True, "memory": "24.0 GB"},
    "cpu": {"name": "CPU", "available": True},
    "mps": {"name": "MPS (Apple Silicon)", "available": True},
}
```

### _detect_device()

```python
def _detect_device() -> str
```

Pick a device when the caller didn't specify one. The order we try
is CUDA > TPU > MPS > CPU.

### _validate_device()

```python
def _validate_device(device: str) -> str
```

Check a device string the caller passed in and return it, or raise
if we can't use it. We'd rather fail here than halfway through a
load.