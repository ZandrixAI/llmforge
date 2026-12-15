# Fine-tuning Guide

Fine-tuning is done from the CLI with the `lora` subcommand, inherited
from mlx-lm and reworked for PyTorch. There is no `LoRATrainer`-style
Python API today — if you saw one in older docs, it never existed in
this codebase.

Honest status: the training code is present, but we have not yet run
and verified an end-to-end fine-tune on the PyTorch backend. Expect
rough edges and please report what breaks.

## Install the training extras

```bash
pip install "zandrix-llmforge[train]"
```

## Train

```bash
llmforge lora --help   # full option list

llmforge lora \
  --model Qwen/Qwen3-0.6B \
  --train \
  --data path/to/data \
  --fine-tune-type lora \
  --iters 1000 \
  --batch-size 4 \
  --learning-rate 1e-5
```

`--fine-tune-type` accepts `lora`, `dora`, and `full`. `--data` is a
directory with `train.jsonl` / `valid.jsonl` / `test.jsonl` files, or
a Hugging Face dataset name. Other options include `--num-layers`
(default 16, `-1` for all), `--optimizer` (`adam`, `adamw`, `muon`,
`sgd`, `adafactor`), `--mask-prompt`, `--steps-per-report`, and
`--steps-per-eval`. A YAML config file is also supported; see
`llmforge lora --help` and `CONFIG_DEFAULTS` in `llmforge/lora.py` for
the keys and defaults.

## Use a trained adapter

Pass the adapter directory when loading a model:

```bash
llmforge generate --model Qwen/Qwen3-0.6B \
  --adapter-path path/to/adapter \
  --prompt "Hello"

llmforge chat --model Qwen/Qwen3-0.6B --adapter-path path/to/adapter
llmforge server --model Qwen/Qwen3-0.6B --adapter-path path/to/adapter
```

## Merge an adapter into the base model

```bash
llmforge fuse --help
```

`llmforge fuse` merges adapter weights into a model and can save or
upload the result. See `llmforge/LORA.md` in the repo for the longer
inherited LoRA notes — some of those still describe the mlx-lm era, so
trust `--help` output over that file where they disagree.
