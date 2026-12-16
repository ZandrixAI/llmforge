# Launch drafts

Drafts only. Nothing here gets posted anywhere without King's explicit
approval, and not before `pip install zandrix-llmforge` plus the
quickstart are verified working from PyPI. Edit freely — these are
starting points, not final copy.

What we can honestly say today: LLMForge started as a clone of mlx-lm
(by the MLX community / Apple MLX team) and was reworked to run on
PyTorch across CPU/GPU/MPS/TPU — say that plainly in every post, don't
present it as built from scratch. LLMForge runs Hugging Face models with
PyTorch on CPU/CUDA/MPS, has a chat/generate API, an RL
self-improvement layer, a `doctor` command for environment checks, and
a verified CPU demo with a small model (SmolLM2-135M answered a
question correctly). Large-model and quantization paths exist in code
but are not benchmarked yet, so don't claim numbers we haven't run.

## Show HN

Title: Show HN: LLMForge – run Hugging Face LLMs with PyTorch, plus a self-improvement loop

Body:

I've been building LLMForge, a Python package for running Hugging Face
models locally with PyTorch (CPU, CUDA, Apple MPS). It started as a
clone of mlx-lm by the MLX community / Apple MLX team, which I
reworked from Apple Silicon/MLX to PyTorch so it runs on more hardware
— full credit to them for the foundation. It has a simple
generate/chat API, streaming, quantization and offloading options, and
an RL-style self-improvement layer that critiques and refines its own
output without fine-tuning.

Recent work was mostly about making the basics trustworthy: the server
module didn't compile, the CLI needed torch just to print help, and
model loading crashed on a missing import. All fixed, with tests, and
there's a `llmforge doctor` command that reports your environment when
something's wrong.

Install: `pip install zandrix-llmforge` (the plain `llmforge` name on
PyPI belongs to someone else). Repo:
https://github.com/ZandrixLabs/llmforge

It's early (0.2.x) and large-model paths aren't benchmarked yet.
Feedback on the API and first-run experience would help a lot.

## Reddit (r/LocalLLaMA)

Title: I built a PyTorch package for running HF models locally, with a self-critique/refine loop

Body:

Sharing a project I've been working on: LLMForge. It started as a
clone of mlx-lm (MLX community / Apple MLX team) that I ported to
PyTorch, so it runs Hugging Face
models with PyTorch on CPU/CUDA/MPS, with generate/chat APIs,
streaming, and an optional self-improvement mode (best-of-N,
self-critique, iterative refinement) that doesn't need fine-tuning.

I just did a cleanup pass after finding some embarrassing bugs — the
server module didn't compile and model loading crashed on a missing
import. There's now a `llmforge doctor` command to check your setup,
and a verified quickstart that runs a small model on CPU.

`pip install zandrix-llmforge`, repo:
https://github.com/ZandrixLabs/llmforge

It's 0.2.x, so expect rough edges, especially around large models and
quantization. If you try it, I'd love to hear where the first-run
experience breaks.

Note before posting: check the subreddit rules on self-promotion and
use a flair if required. Don't post the same text to multiple subs at
once.

## X

Draft 1:
LLMForge 0.2.1 is out: a PyTorch port of mlx-lm (credit to the MLX
community) for running Hugging Face LLMs locally on CPU/CUDA/MPS,
with a self-critique + refine loop on top.
pip install zandrix-llmforge
https://github.com/ZandrixLabs/llmforge

Draft 2 (thread opener, if we want a thread):
Spent the last few days auditing my own LLM inference package. Found
the server didn't compile and model loading crashed on a missing
import. Fixed, tested, and shipped 0.2.1 with a `doctor` command so
users can check their setup. What I learned: [fill in after posting
the first one, keep it real]

## Awesome lists to consider

Submit only after the PyPI release is verified, one at a time, and
follow each list's CONTRIBUTING rules (usually: alphabetical order,
one line, short description, no hype). Rules below are from a quick
check on 2026-12-15; re-read each list's contributing guide before
submitting.

- rafska/Awesome-local-LLM — curated local LLM platforms/tools, has an
  "Inference engines" section and a CONTRIBUTING.md. Good fit.
  https://github.com/rafska/Awesome-local-LLM
- CastelDazur/awesome-local-ai — local AI tools, has "Inference
  Engines" and "Python & Language Bindings" sections.
  https://github.com/CastelDazur/awesome-local-ai
- av/awesome-llm-services — self-hostable LLM services/tools; criteria
  include open source, self-hostable, documented setup. Our server
  angle fits the "Backends" section.
  https://github.com/av/awesome-llm-services
- vince-lam/awesome-local-llms — tracks local LLM repos and accepts
  suggestions via issue. Low-effort listing once the repo has topics.
  https://github.com/vince-lam/awesome-local-llms

Suggested one-liner for lists:
LLMForge - PyTorch port of mlx-lm for running Hugging Face LLMs
locally (CPU/CUDA/MPS), with an RL self-improvement loop.
