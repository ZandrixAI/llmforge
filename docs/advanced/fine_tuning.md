# Fine-tuning Guide

Fine-tuning happens from the CLI, with the `lora` subcommand we
inherited from mlx-lm and reworked for PyTorch. There is no
`LoRATrainer`-style Python API today. If you saw one in older docs,
it never existed in this codebase — sorry about that.

Honest status up front: the training code is present, but we
haven't yet run and verified an end-to-end fine-tune on the PyTorch
backend. Expect rough edges. If something breaks, please report it;
that's how this gets verified.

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

`--fine-tune-type` accepts `lora`, `dora`, and `full`. For `--data`,
give it either a directory with `train.jsonl` / `valid.jsonl` /
`test.jsonl` files, or a Hugging Face dataset name. The other
options you'll probably touch: `--num-layers` (default 16, `-1` for
all), `--optimizer` (`adam`, `adamw`, `muon`, `sgd`, `adafactor`),
`--mask-prompt`, `--steps-per-report`, and `--steps-per-eval`.
There's YAML config support too. `llmforge lora --help` and
`CONFIG_DEFAULTS` in `llmforge/lora.py` have the full list of keys
and defaults, and they're more reliable than this page.

## Use a trained adapter

Once you've trained one, pass the adapter directory when loading:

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
upload the result. There's also `llmforge/LORA.md` in the repo with
the longer inherited LoRA notes. Fair warning: parts of that file
still describe the mlx-lm era, so where it and `--help` disagree,
trust `--help`.
