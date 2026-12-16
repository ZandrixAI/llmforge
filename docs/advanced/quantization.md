# Quantization Guide

Quantization reduces weight memory by storing linear-layer weights at
lower precision. In LLMForge today that means the `bits=` option on
the engines: `bits=4` and `bits=8` store every untied `nn.Linear`
weight group-wise affine quantized (a float16 scale and minimum per
group of 64 input features by default; `group_size=` changes it), and
`bits=16` is full precision. Any other value is an error, raised
before anything is downloaded — it never silently loads dense.

Weights are quantized as they are read from the checkpoint, so peak
load RAM is the quantized model plus the single largest checkpoint
tensor, not the full float model. The one exception is architectures
whose weight `sanitize()` step transforms tensors (fusing or
splitting them) instead of renaming them: those load full precision
first and quantize after, and print a warning saying so. Embeddings,
norms, biases, tied `lm_head` weights, and MoE expert weights
(`SwitchLinear`, not `nn.Linear`) stay at checkpoint precision, so
the saving on a model with a large tied embedding is smaller than
the raw 4x/2x of the linear layers. During generation each layer
dequantizes its weight transiently for its matmul and drops it;
nothing float-sized is cached between tokens.

`bits < 16` cannot be combined with `memory_budget` expert
streaming, LoRA `adapter_path`, or `use_accelerate=True` yet; those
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

`RLEngine` and `BaseEngine.from_pretrained()` accept the same `bits=`
argument (`from_pretrained` defaults to `bits=4` and `offload=True`).

## Quantizing a model you already loaded

```python
from llmforge.quant_module import quantize_model

model = quantize_model(model, bits=4)
```

This replaces `nn.Linear` layers with quantized versions in place and
returns the model. Note the model is already in RAM at that point;
the engine `bits=` path above is the one that avoids holding the
full float model during load.

## Measured example

Qwen/Qwen3-0.6B on CPU, greedy generation, fresh process per row
(peak RSS is the process high-water mark; the tied embedding stays
bf16, which is why whole-model saving is under 4x):

| bits | Model bytes | Peak RSS | RSS after generation |
|------|-------------|----------|----------------------|
| 16 | 1137 MiB | 1859 MiB | 1847 MiB |
| 8 | 743 MiB | 1553 MiB | 1432 MiB |
| 4 | 533 MiB | 1436 MiB | 1414 MiB |

4-bit generation is slower than full precision on CPU today
(dequantize-per-matmul, no fused kernel): roughly 3x the seconds per
token on this model. 8-bit greedy output matched 16-bit on the test
prompt; 4-bit answered correctly but with some repetition.

## Rough weight sizes

Weights only — activations, KV cache, and runtime overhead come on top.
These are arithmetic for the quantized linear layers, not whole-model
measurements; embeddings and other non-linear weights stay full
precision.

| Model | Params | FP16 | INT8 | INT4 |
|-------|--------|------|------|------|
| Llama-3.2-1B | 1B | ~2 GB | ~1 GB | ~0.5 GB |
| Llama-3.2-3B | 3B | ~6 GB | ~3 GB | ~1.5 GB |
| Llama-3.2-8B | 8B | ~16 GB | ~8 GB | ~4 GB |
| Llama-3.1-70B | 70B | ~140 GB | ~70 GB | ~35 GB |

## Legacy MLX quantization tools

The `llmforge awq`, `llmforge dwq`, `llmforge dynamic_quant`, and
`llmforge gptq` commands are inherited from mlx-lm and have **not**
been ported to the PyTorch backend. They need Apple Silicon and the
`mlx` package; anywhere else they exit with a message saying so. There
are no `apply_awq` / `apply_gptq` / `apply_dynamic_quant` Python APIs
in this package today — porting or retiring these tools is on the
roadmap. The `convert -q` path is likewise not ported yet and does
not produce a real quantized checkpoint; use the engine `bits=`
option above for quantized inference.
