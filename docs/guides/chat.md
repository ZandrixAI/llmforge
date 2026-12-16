# Chat API Guide

Two ways to chat with a model: the `llmforge chat` REPL in your terminal, or programmatically if you're building something on top. Most people start with the REPL.

## In the terminal

```bash
# Basic chat
llmforge chat --model meta-llama/Llama-3.2-1B-Instruct

# With custom settings
llmforge chat --model meta-llama/Llama-3.2-1B-Instruct \
    --temp 0.8 \
    --max-tokens 512 \
    --system-prompt "You are a helpful assistant"
```

Always pass `--model`. The built-in default is an mlx-community 4-bit repo we inherited from mlx-lm, and it isn't a model we'd point you at.

Inside the REPL there are three commands: `q` exits, `r` resets the conversation, `h` shows help. That's the whole set.

## Programmatically

If you want chat inside your own code, you drop down a level: load the model, apply the tokenizer's chat template to your messages, and stream the generation. It's more code than `InferenceEngine.chat()`, but you get the tokens as they're produced.

```python
from llmforge import load
from llmforge.generate import stream_generate
from llmforge.models.cache import make_prompt_cache
from llmforge.sample_utils import make_sampler

# Load model and tokenizer
model, tokenizer = load("meta-llama/Llama-3.2-1B-Instruct")

# Prepare messages
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is PyTorch?"},
]

# Apply chat template
prompt = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True
)

# Create sampler
sampler = make_sampler(
    temp=0.7,
    top_p=0.9
)

# Create prompt cache
prompt_cache = make_prompt_cache(model)

# Stream generated text
for response in stream_generate(
    model,
    tokenizer,
    prompt,
    max_tokens=256,
    sampler=sampler,
    prompt_cache=prompt_cache
):
    print(response.text, end="")
```

## Parameters

These are the CLI flags and what they default to. Note `temperature` defaults to 0.0 here — greedy — which surprises people expecting the 0.7 from `InferenceEngine.generate()`. If the REPL feels repetitive, `--temp` is probably why.

| Parameter | CLI Flag | Type | Default | Description |
|-----------|---------|------|---------|-------------|
| model | `--model` | str | mlx-community/Llama-3.2-3B-Instruct-4bit (inherited default — pass your own) | Model path or HF repo |
| temperature | `--temp` | float | 0.0 | Sampling temperature |
| top_p | `--top-p` | float | 1.0 | Nucleus sampling threshold |
| max_tokens | `-m` | int | 256 | Max tokens to generate |
| system_prompt | `--system-prompt` | str | None | System prompt |
| adapter_path | `--adapter-path` | str | None | LoRA adapter path |
