# Quantization Guide

Quantization here means storing linear-layer weights at lower
precision so they take less memory. In LLMForge today that's the
`bits=` option on the engines. `bits=4` and `bits=8` store every
untied `nn.Linear` weight group-wise affine quantized — a float16
scale and minimum per group of 64 input features by default, and
`group_size=` changes that. `bits=16` is full precision, i.e. no
quantization. Anything else is an error, raised before anything is
downloaded. We never silently fall back to loading dense, because
then you'd think you were saving memory when you weren't.

We quantize weights as they're read from the checkpoint, so peak
load RAM is the quantized model plus the single largest checkpoint
tensor — not the full float model. There's one exception, and it's
worth knowing about: architectures whose weight `sanitize()` step
transforms tensors (fusing or splitting them) instead of just
renaming them load full precision first and quantize after. Those
print a warning saying so. Also note what doesn't get quantized:
embeddings, norms, biases, tied `lm_head` weights, and MoE expert
weights (`SwitchLinear`, not `nn.Linear`) all stay at checkpoint
precision. So on a model with a large tied embedding, the saving is
smaller than the raw 4x/2x you'd expect from the linear layers
alone. During generation each layer dequantizes its weight
transiently for its matmul and drops it; nothing float-sized is
cached between tokens.

With `memory_budget`, `bits=4`/`bits=8` quantizes streamed MoE experts
in the cache (see the streaming guide for measured numbers); dense
qwen2/qwen3 layer streaming rejects `bits < 16`. LoRA `adapter_path`
and `use_accelerate=True` don't combine with `bits` yet. Unsupported
combinations raise a clear error instead of ignoring `bits`.

## Basic usage

```python
from llmforge import InferenceEngine

# 4-bit weights
engine = InferenceEngine("Qwen/Qwen3-0.6B", bits=4)

# 8-bit weights
engine = InferenceEngine("Qwen/Qwen3-0.6B", bits=8)

# Full precision (default)
engine = InferenceEngine("Qwen/Qwen3-0.6B", bits=16)
```

`RLEngine` takes the same `bits=` argument, and so does
`BaseEngine.from_pretrained()` — though watch out, `from_pretrained`
defaults to `bits=4` and `offload=True`, not the constructor
defaults.

## Quantizing a model you already loaded

```python
from llmforge.quant_module import quantize_model

model = quantize_model(model, bits=4)
```

This swaps `nn.Linear` layers for quantized versions in place and
returns the model. Fine if the model is already loaded. But if
load-time RAM is the thing you're trying to save, this won't help —
the model is already in RAM by then. Use the engine `bits=` path
above, which avoids holding the full float model during load.

## Measured example

Here's what we actually measured, rather than arithmetic:
Qwen/Qwen3-0.6B on CPU, greedy generation, fresh process per row.
Peak RSS is the process high-water mark, and the tied embedding
stays bf16, which is why the whole-model saving comes in under 4x:

| bits | Model bytes | Peak RSS | RSS after generation |
|------|-------------|----------|----------------------|
| 16 | 1137 MiB | 1859 MiB | 1847 MiB |
| 8 | 743 MiB | 1553 MiB | 1432 MiB |
| 4 | 533 MiB | 1436 MiB | 1414 MiB |

The tradeoff is speed. 4-bit generation is slower than full
precision on CPU today — we dequantize per matmul and there's no
fused kernel yet — roughly 3x the seconds per token on this model.
You're buying RAM with time. Quality-wise, 8-bit greedy output
matched 16-bit on the test prompt; 4-bit answered correctly but with
some repetition.

## Rough weight sizes

Weights only, these. Activations, KV cache, and runtime overhead
all come on top, and the table is arithmetic for the quantized
linear layers, not whole-model measurements — embeddings and other
non-linear weights stay full precision, as above. Use it for a rough
sense of scale, not for sizing a machine.

| Model | Params | FP16 | INT8 | INT4 |
|-------|--------|------|------|------|
| Llama-3.2-1B | 1B | ~2 GB | ~1 GB | ~0.5 GB |
| Llama-3.2-3B | 3B | ~6 GB | ~3 GB | ~1.5 GB |
| Llama-3.2-8B | 8B | ~16 GB | ~8 GB | ~4 GB |
| Llama-3.1-70B | 70B | ~140 GB | ~70 GB | ~35 GB |

## Legacy MLX quantization tools

These came over from mlx-lm and we have **not** ported them to the
PyTorch backend: `llmforge awq`, `llmforge dwq`,
`llmforge dynamic_quant`, and `llmforge gptq`. They need Apple
Silicon and the `mlx` package; anywhere else they exit with a
message saying so and pointing at the `bits=` option above. That
guard covers all three ways in -- `llmforge awq`, the
`llmforge.awq` console script, and `import llmforge.quant.awq` --
including an `mlx` install that is present but broken. We have no
Apple Silicon machine in our test setup, so the tools running
under a working `mlx` is unverified by us. There are no `apply_awq` / `apply_gptq` /
`apply_dynamic_quant` Python APIs in this package today either,
whatever you may have read elsewhere. Porting or retiring these
tools is on the roadmap; we haven't decided which. The `convert -q`
path is likewise not ported yet and does not produce a real
quantized checkpoint, so don't build a workflow on it. For quantized
inference, use the engine `bits=` option above.
