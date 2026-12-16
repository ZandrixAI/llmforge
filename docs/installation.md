# Installation

You need Python 3.10 or later and PyTorch 2.0 or later. That's it for CPU. If you want a GPU, you'll need a CUDA-capable card and a PyTorch build that matches it; on Apple Silicon we go through PyTorch's MPS backend, so there's no MLX install to do for the PyTorch paths. (The legacy MLX quantization tools are the exception — those need `mlx`, and only on Apple Silicon.) TPU goes through torch-xla.

For most people it's just:

```bash
pip install zandrix-llmforge
```

Mind the name. The plain `llmforge` on PyPI is someone else's package, so `pip install llmforge` gets you the wrong thing. The import name and the CLI are still `llmforge`.

## Where it runs

| Device | Support | Notes |
|--------|---------|-------|
| CPU | Full | Works out of the box |
| NVIDIA GPU | Yes | Needs a CUDA build of PyTorch |
| Apple Silicon (M-series) | Full | Requires PyTorch with MPS support |
| Google TPU | Unverified | Code path exists via torch-xla; not yet tested by us |

TPU is on that list because the code path exists, not because we've run it. Nobody on the team has tested it on real hardware yet.

## Ways to install

### From PyPI

```bash
pip install zandrix-llmforge
```

One trap here, and it bites people on CPU-only Linux: install the CPU build of PyTorch first, otherwise pip pulls several GB of CUDA libraries you cannot use:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install zandrix-llmforge
```

Keep those as two separate commands — `--index-url` replaces PyPI for that command, so zandrix-llmforge itself has to come from the second one. On macOS and Windows the plain install is already CPU/MPS-sized, so no extra step is needed there.

### From source

```bash
git clone https://github.com/ZandrixLabs/llmforge.git
cd llmforge
pip install -e .
```

### If you need a specific PyTorch build

`pip install zandrix-llmforge` pulls in torch from PyPI, which is the right default on most machines, including Apple Silicon (MPS) — the exception is CPU-only Linux, covered above. Only reinstall torch yourself if you need a specific CUDA version, and pick the index that matches your driver from [pytorch.org](https://pytorch.org/get-started/locally/):

```bash
pip install zandrix-llmforge
# example only — use the CUDA version that matches your system
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### Optional extras

The extras defined in `pyproject.toml` are `train`, `evaluate`, `test`, and `dev`:

```bash
pip install "zandrix-llmforge[train]"   # datasets, tqdm, accelerate
pip install "zandrix-llmforge[dev]"     # test/train tools plus ruff, mypy
```

## Check that it worked

```bash
llmforge --version
llmforge doctor          # versions, installed deps, detected devices
llmforge doctor --json   # same report as JSON, handy for bug reports
```

`llmforge doctor --json` is the one to paste into a bug report, by the way. Saves us asking.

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

## Optional dependencies

Core dependencies (torch, transformers, sentencepiece, safetensors, numpy, and a few others) install automatically with the package. The optional ones are:

| Package | Install | Purpose |
|---------|---------|---------|
| accelerate | `pip install "zandrix-llmforge[train]"` | Training / large-model loading helpers |
| datasets | `pip install "zandrix-llmforge[train]"` | Fine-tuning data |
| lm-eval | `pip install "zandrix-llmforge[evaluate]"` | Evaluation |
| torch-xla | see the PyTorch/XLA docs | TPU support |

## Troubleshooting

### CUDA not found

Check what you've actually got installed, then reinstall PyTorch with the CUDA version that matches your driver:

```bash
# Check CUDA installation
nvcc --version

# Reinstall PyTorch with correct CUDA version
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### MPS not available (Apple Silicon)

Try upgrading PyTorch:

```bash
# Ensure you're using the latest PyTorch
pip install torch --upgrade
```

### Out of memory

Quantization is the usual answer. See the [Quantization Guide](advanced/quantization.md).

## Next

[Quick Start](quickstart.md) runs a first generation. After that, the [Inference Guide](guides/inference.md) goes into generation properly, and the [RL Engine](guides/rl_engine.md) page covers the self-improvement strategies.
