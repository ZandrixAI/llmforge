---
title: Contributing
---

# Contributing to LLMForge

Thanks for helping out. The short version is in `CONTRIBUTING.md` at
the repo root; this page covers the development setup.

## Code of Conduct

By participating in this project, you agree to abide by our
[Code of Conduct](code-of-conduct.md).

## Development setup

```bash
git clone https://github.com/ZandrixAI/llmforge.git
cd llmforge

# Editable install with the dev extras (pytest, ruff, mypy, ...)
pip install -e ".[dev]"

# Sanity check your environment
llmforge doctor
```

There is no `requirements-dev.txt` — dependencies and extras live in
`pyproject.toml`.

## Running tests

The lightweight suite runs without torch or model downloads; tests
that need mlx, torch, or a downloaded model skip themselves with a
reason when those are unavailable.

```bash
python -m unittest discover -s tests
```

## Pull requests

1. Fork the repository and branch off `main`.
2. Keep the change focused, and add tests for new behavior.
3. Make sure `python -m unittest discover -s tests` passes.
4. Update the docs if you changed behavior, flags, or APIs — and check
   examples against the real signatures, not older docs.
5. Write the PR title and description plainly: what changed and why.

Good first issues are labeled
[`good first issue`](https://github.com/ZandrixAI/llmforge/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
on GitHub.

## Getting help

- **GitHub Issues** - bugs and feature requests. Include the output of
  `llmforge doctor --json` for environment problems.
