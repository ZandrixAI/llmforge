# Installation

This guide covers installing LLMForge on various platforms and configurations.

## Prerequisites

- **Python**: 3.10 or later
- **PyTorch**: 2.0 or later
- **Optional**: a CUDA-capable GPU with a matching PyTorch build, or torch-xla for TPU. Apple Silicon uses PyTorch's MPS backend — no MLX install needed for the PyTorch paths (only the legacy MLX quantization tools need `mlx`, on Apple Silicon).

!!! tip "Quick Installation"
    Most users just run:
    ```bash
    pip install zandrix-llmforge
    ```
    Note the name: the plain `llmforge` name on PyPI belongs to an
    unrelated package, so `pip install llmforge` does not install
    this project. The import name and CLI stay `llmforge`.

---

## Supported Devices

| Device | Support | Notes |
|--------|---------|-------|
| CPU | ✅ Full | Works out of the box |
| NVIDIA GPU | ✅ | Needs a CUDA build of PyTorch |
| Apple Silicon (M-series) | ✅ Full | Requires PyTorch with MPS support |
| Google TPU | ⚠️ Unverified | Code path exists via torch-xla; not yet tested by us |

---

## Installation Methods

### 1. PyPI (recommended)

```bash
pip install zandrix-llmforge
```

On a CPU-only Linux machine, install the CPU build of PyTorch first,
otherwise pip pulls several GB of CUDA libraries you cannot use:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install zandrix-llmforge
```

Keep those as two separate commands — `--index-url` replaces PyPI for
that command, so zandrix-llmforge itself has to come from the second
one. On macOS and Windows the plain install is already CPU/MPS-sized,
so no extra step is needed there.

### 2. From Source

```bash
git clone https://github.com/ZandrixAI/llmforge.git
cd llmforge
pip install -e .
```

### 3. With a specific PyTorch build

`pip install zandrix-llmforge` pulls in torch from PyPI, which is the
right default on most machines, including Apple Silicon (MPS) — the
exception is CPU-only Linux, covered above. Only
reinstall torch yourself if you need a specific CUDA version, and pick
the index that matches your driver from
[pytorch.org](https://pytorch.org/get-started/locally/):

```bash
pip install zandrix-llmforge
# example only — use the CUDA version that matches your system
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 4. With optional extras

The extras defined in `pyproject.toml` are `train`, `evaluate`,
`test`, and `dev`:

```bash
pip install "zandrix-llmforge[train]"   # datasets, tqdm, accelerate
pip install "zandrix-llmforge[dev]"     # test/train tools plus ruff, mypy
```

---

## Verify Installation

```bash
llmforge --version
llmforge doctor          # versions, installed deps, detected devices
llmforge doctor --json   # same report as JSON, handy for bug reports
```

Or from Python:

```python
import llmforge

# Check version
print(llmforge.__version__)

# Check available devices
from llmforge.base_engine import available_devices
devices = available_devices()
print(f"Available devices: {list(devices.keys())}")
```

---

## Optional Dependencies

| Package | Install | Purpose |
|---------|---------|---------|
Core dependencies (torch, transformers, sentencepiece, safetensors,
numpy, and a few others) install automatically with the package. The
optional ones are:

| Package | Install | Purpose |
|---------|---------|---------|
| accelerate | `pip install "zandrix-llmforge[train]"` | Training / large-model loading helpers |
| datasets | `pip install "zandrix-llmforge[train]"` | Fine-tuning data |
| lm-eval | `pip install "zandrix-llmforge[evaluate]"` | Evaluation |
| torch-xla | see the PyTorch/XLA docs | TPU support |

---

## Troubleshooting

### CUDA Not Found

```bash
# Check CUDA installation
nvcc --version

# Reinstall PyTorch with correct CUDA version
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### MPS Not Available (Apple Silicon)

```bash
# Ensure you're using the latest PyTorch
pip install torch --upgrade
```

### Out of Memory

See [Quantization Guide](advanced/quantization.md) for reducing memory usage.

---

## Next Steps

- [Quick Start](quickstart.md) - Run your first generation
- [Inference Guide](guides/inference.md) - Deep dive into generation
- [RL Engine](guides/rl_engine.md) - Self-improving responses
