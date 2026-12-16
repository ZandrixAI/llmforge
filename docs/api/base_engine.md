# BaseEngine API

`BaseEngine` provides common functionality for model loading, device handling, quantization, and forward pass.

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

Load any model with automatic quantization and offloading.

### streaming_stats()

```python
def streaming_stats(self) -> dict
```

Expert-streaming cache and budget stats. Only applies when the model
was loaded with `memory_budget`.

### _forward()

```python
def _forward(
    self,
    input_ids: torch.Tensor
) -> torch.Tensor
```

Single-shot forward pass, no KV cache. Returns last-token logits.
Generation uses `generate_step` with a real prompt cache instead.

### _get_eos_ids()

```python
def _get_eos_ids(self) -> set
```

Get end-of-sequence token IDs.

## Module Functions

### available_devices()

```python
def available_devices() -> dict
```

Return a dict of available devices with info:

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

Auto-detect best device: CUDA > TPU > MPS > CPU.

### _validate_device()

```python
def _validate_device(device: str) -> str
```

Validate and return device string.