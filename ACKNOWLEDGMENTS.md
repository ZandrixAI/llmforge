# Acknowledgements

LLMForge started as a clone of [mlx-lm](https://github.com/ml-explore/mlx-lm)
and was built from it. The MLX community and the Apple MLX team wrote the
original inference code and model implementations for Apple Silicon, and
this project ports that foundation to PyTorch so it can run on CPU, GPU,
MPS, and TPU. This project would not exist in its current form without
mlx-lm, and we're grateful to everyone who built and maintains it.

mlx-lm is MIT licensed (Copyright (c) 2023 Apple Inc.). The upstream
copyright and permission notice for the derived portions is in
[NOTICE.md](NOTICE.md).

## Individual Contributors

If you wish to be acknowledged for your contributions, please list your name
with a short description of your contribution(s) below. For example:

- Jane Smith: Added the `foo` example.

## Open Source Projects

LLMForge is built from, and depends on, the work of:

- **MLX-LM Community**: The upstream project LLMForge was cloned from — foundational inference code and model implementations
- **Apple MLX Team**: For creating the MLX framework mlx-lm is built on
- **Hugging Face**: For the Transformers library and model hub integration
- **PyTorch Team**: For the underlying deep learning framework
- **MLX Community**: For the extensive collection of optimized models in the [MLX Community](https://huggingface.co/mlx-community) Hub
- **NLTK Project**: For natural language processing tools used in quality scoring
- **vLLM**: For high-performance LLM inference concepts
- **Text Generation Inference (TGI)**: For Hugging Face's inference server architecture
- **bitsandbytes**: For quantization utilities
- **AWQ/GPTQ**: For advanced quantization methods

## Model Architectures

We support numerous model architectures from:

- Meta (Llama)
- Qwen (Alibaba)
- Mistral AI
- Google (Gemma)
- Microsoft (Phi)
- DeepSeek
- And many others...

---

*If we've missed your project or contribution, please let us know!*