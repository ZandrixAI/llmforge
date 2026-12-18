---
title: Contributing
---

# Contributing to LLMForge

Thanks for helping out. The short version lives in
`CONTRIBUTING.md` at the repo root; this page covers getting a dev
environment running.

## Code of Conduct

We have a [Code of Conduct](code-of-conduct.md), and taking part in
the project means agreeing to it. It's short; please read it.

## Development setup

```bash
git clone https://github.com/ZandrixLabs/llmforge.git
cd llmforge

# Editable install with the dev extras (pytest, ruff, mypy, ...)
pip install -e ".[dev]"

# Sanity check your environment
llmforge doctor
```

Don't go looking for a `requirements-dev.txt`, there isn't one.
Dependencies and extras live in `pyproject.toml`.

## Running tests

The lightweight suite runs without torch and without downloading
any models, which is deliberate — it should be quick to run before
you push. Tests that need mlx, torch, or a downloaded model skip
themselves with a reason when those aren't available, so a skip
isn't a failure.

```bash
python -m unittest discover -s tests
```

## Pull requests

Fork the repo and branch off `dev`. `main` holds the current
released version and only changes at a release; `dev` is where
the next version is built, and pull requests merge there. If you
opened your PR against `main` by mistake, no harm done — we will
retarget it to `dev`. Keep the change focused — one
thing per PR is much easier for us to review than a grab-bag — and
add tests for new behavior. Then make sure
`python -m unittest discover -s tests` passes.

If you changed behavior, flags, or APIs, update the docs in the same
PR, and check examples against the real signatures rather than
older docs. For the PR itself, a plain title and
description is best: what changed, and why.

Not sure where to start? Issues we've marked as approachable are
labeled
[`good first issue`](https://github.com/ZandrixLabs/llmforge/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
on GitHub.

## Getting help

GitHub Issues is the place, for bugs and feature requests both. If
it's an environment problem, include the output of
`llmforge doctor --json` — it saves a round of back-and-forth.
