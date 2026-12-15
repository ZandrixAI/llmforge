---
title: Acknowledgements
---

# Acknowledgements

LLMForge started as a clone of [mlx-lm](https://github.com/ml-explore/mlx-lm) by the MLX community and the Apple MLX team. The code that used the `mlx` package was changed to use PyTorch instead. A lot of the structure and model code traces back to mlx-lm, so credit where it's due. See `ACKNOWLEDGMENTS.md` and `NOTICE.md` in the repo root for the full credit and the upstream MIT notice.

## Open Source Projects

LLMForge leverages and is inspired by:

- **PyTorch** - Deep learning framework
- **Hugging Face Transformers** - Model architecture definitions and tokenizers
- **MLX** - Apple ML framework
- **MLX-LM Community** - For the foundational inference code and model implementations

## Model Architectures

We support numerous model architectures from:

- Meta (Llama)
- Qwen (Alibaba)
- Mistral AI
- Google (Gemma)
- Microsoft (Phi)
- DeepSeek
- And many others...

## Contributors

Thank you to all contributors who have helped improve LLMForge:

```
git log --format="%aN" | sort -u
```

## Funding & Support

LLMForge is developed by **ZandrixAI** with support from:

- Open source community
- Beta testers
- Research collaborations

## Cross-Platform Support

LLMForge supports multiple backends:

- **NVIDIA CUDA** - via PyTorch
- **Apple MPS** - Apple Silicon support via PyTorch
- **Google TPU** - via PyTorch/XLA
- **CPU** - via PyTorch

---

*If we've missed your project or contribution, please let us know!*