# InferenceEngine API

`InferenceEngine` is the one most people use. It extends
`BaseEngine` — same constructor arguments, see that page — and adds
generation and chat on top.

## Class Definition

```python
class InferenceEngine(BaseEngine):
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

## Methods

### generate()

```python
def generate(
    self,
    prompt: str,
    max_tokens: int = 128,
    temperature: float = 0.7
) -> str
```

Plain text in, plain text out. No chat template involved; if your
model expects one, use `chat()` below instead, or you'll get odd
output and it'll look like the model's fault.

Parameters:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prompt` | str | required | Input prompt |
| `max_tokens` | int | 128 | Maximum tokens to generate |
| `temperature` | float | 0.7 | Sampling temperature (0=greedy) |

Returns: Generated text string.

### chat()

```python
def chat(
    self,
    messages: List[dict],
    max_tokens: int = 128,
    temperature: float = 0.7,
    enable_thinking: bool = False
) -> str
```

Chat-style generation. We format `messages` with the tokenizer's
own chat template, so what the model sees depends on that template,
not on anything hardcoded here.

Parameters:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `messages` | List[dict] | required | Chat messages [{"role": "user", "content": "..."}] |
| `max_tokens` | int | 128 | Maximum tokens to generate |
| `temperature` | float | 0.7 | Sampling temperature |
| `enable_thinking` | bool | False | Enable reasoning mode |

Returns: Response text string.

### _sample_token()

```python
def _sample_token(
    self,
    logits: torch.Tensor,
    temperature: float = 1.0
) -> int
```

Pick the next token from a logits tensor. Internal, really, but it's
documented because people do reach for it when writing their own
generation loop.

Parameters:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `logits` | torch.Tensor | required | Model output logits |
| `temperature` | float | 1.0 | Sampling temperature |

Returns: Sampled token ID.