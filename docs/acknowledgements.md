---
title: Acknowledgements
---

# Acknowledgements

LLMForge started as a clone of [mlx-lm](https://github.com/ml-explore/mlx-lm) by the MLX community and the Apple MLX team. We changed the code that used the `mlx` package to use PyTorch instead. A lot of the structure and model code traces back to mlx-lm, so credit where it's due — this project wouldn't exist in its current shape without that work. See `ACKNOWLEDGMENTS.md` and `NOTICE.md` in the repo root for the full credit and the upstream MIT notice.

## What we build on

- PyTorch — the backend everything here runs on.
- Hugging Face Transformers — model architecture definitions and tokenizers.
- MLX — Apple's ML framework, which mlx-lm is built on.
- The MLX-LM community — the foundational inference code and model implementations we ported.

## Model architectures

The model code covers architectures from Meta (Llama), Qwen
(Alibaba), Mistral AI, Google (Gemma), Microsoft (Phi), DeepSeek, and
others. The weights and architectures are theirs; we just run them.

## Contributors

Thanks to everyone who has contributed so far. The current list is
whatever git says it is:

```
git log --format="%aN" | sort -u
```

## Who maintains this

LLMForge is developed by **Zandrix**. It's an open source project,
and contributions, bug reports, and hardware reports (especially
from CUDA/MPS/TPU machines, where streaming is still unverified) all
help.

## Backends

Through PyTorch, LLMForge runs on NVIDIA CUDA, Apple MPS (Apple
Silicon), Google TPU via PyTorch/XLA, and plain CPU. CPU is where
most of our own testing happens, so it's the best-verified path;
the streaming guide is explicit about what has and hasn't been run
on real GPU/Apple Silicon/TPU hardware.

---

*If we've missed your project or contribution, please let us know and we'll fix it.*
