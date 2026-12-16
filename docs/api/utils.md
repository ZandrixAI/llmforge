# Utils API

The lower-level helpers, for when the engine classes don't fit what
you're building. If you're writing your own generation loop, this is
the page you want; if you're not, `InferenceEngine` will save you
some plumbing.

## load()

```python
from llmforge.utils import load

model, tokenizer = load(
    path_or_hf_repo: str,
    tokenizer_config: Optional[dict] = None,
    model_config: Optional[dict] = None,
    adapter_path: Optional[str] = None,
    lazy: bool = False,
    return_config: bool = False,
    revision: Optional[str] = None,
)
```

Load a model and its tokenizer and hand both back. This is the path
the engines use underneath, minus the engine.

Parameters:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path_or_hf_repo` | str | required | HuggingFace model name or local path |
| `adapter_path` | str | None | LoRA adapter path |
| `tokenizer_config` | dict | None | Tokenizer configuration |

Returns: Tuple of (model, tokenizer)

## stream_generate()

```python
from llmforge.generate import stream_generate

for text in stream_generate(
    model,
    tokenizer,
    prompt,
    max_tokens: int = 256,
    sampler = None,
    prompt_cache = None,
):
    print(text.text, end="")
```

Generate token by token instead of waiting for the whole response.
Each item carries the new text in `.text`, as in the loop above.

## make_sampler()

```python
from llmforge.sample_utils import make_sampler

sampler = make_sampler(
    temp: float = 0.0,
    top_p: float = 0.0,
    min_p: float = 0.0,
    min_tokens_to_keep: int = 1,
    top_k: int = 0,
    xtc_probability: float = 0.0,
    xtc_threshold: float = 0.0,
)
```

Build the sampler that `stream_generate` uses to pick tokens. The
defaults are greedy-ish (`temp=0.0`); turn `temp` up if you want
variety.

## make_prompt_cache()

```python
from llmforge.models.cache import make_prompt_cache

prompt_cache = make_prompt_cache(
    model,
    max_kv_size: Optional[int] = None,
)
```

Make the KV prompt cache for a model. Reusing one across calls is
where the speed comes from — without it, every token re-reads the
whole prefix.

## quantize_model()

```python
from llmforge.quant_module import quantize_model

quantized_model = quantize_model(
    model,
    bits: int = 4,
)
```

Quantize a model you've already loaded. Note the catch: it's
already in RAM at that point. If load-time memory is your problem,
the engine `bits=` option is the better tool — see the quantization
guide.

## Tensor parallelism

Short answer: there isn't a public `auto_tensor_parallel()` helper
today, whatever older docs may have implied. `BaseEngine` accepts
`tensor_parallel=True` (it's the default) and tries to shard
internally, falling back silently if that fails. We haven't
benchmarked multi-device sharding, so treat it as experimental. If
you run it on real multi-GPU hardware, we'd genuinely like to hear
how it went.