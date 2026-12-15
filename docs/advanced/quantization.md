# Quantization Guide

Quantization reduces weight memory by storing weights at lower
precision. In LLMForge today that means the `bits=` option on the
engines, which quantizes linear layers after loading.

Honest status: this path exists in code but has not been benchmarked
by us yet, and quality impact depends on the model. Verified runs so
far are small models at full precision on CPU. Treat the numbers below
as rough weight-size arithmetic, not measured results.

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
returns the model.

## Rough weight sizes

Weights only — activations, KV cache, and runtime overhead come on top.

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
roadmap.
