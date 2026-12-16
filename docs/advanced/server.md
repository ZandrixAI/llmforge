# Server Guide

Run LLMForge as an HTTP server with OpenAI-style endpoints. There is
no Python `serve()` helper today — the server is started from the CLI:

```bash
llmforge server --model Qwen/Qwen3-0.6B
# same thing: llmforge.server --model Qwen/Qwen3-0.6B
```

By default it listens on `127.0.0.1:8080`. Use `--host` / `--port` to
change that, and `llmforge server --help` for the full option list
(sampling defaults like `--temp`, `--top-p`, `--max-tokens`, prompt
cache size, `--adapter-path`, `--allowed-origins`, and so on).

> The server has no authentication. It only implements basic security
> checks, so don't expose it to the internet as-is.

Verified 2026-12-16 on CPU with Qwen2.5-0.5B-Instruct: `/health`,
`/version`, `/v1/models`, `/v1/chat/completions` and
`/v1/completions` all respond. The server is single-process;
`--pipeline` (distributed sharding from the mlx original) is not
supported and errors clearly instead of being ignored.

## Endpoints

| Method | Path | What it does |
|--------|------|--------------|
| POST | `/v1/chat/completions` | Chat completion (OpenAI-style request/response) |
| POST | `/v1/completions` | Text completion |
| GET | `/v1/models` | List models found in the local Hugging Face cache |
| GET | `/health` | Returns `{"status": "ok"}` |
| GET | `/version` | Returns `{"version": "<llmforge version>"}` |

## Examples

```bash
curl http://localhost:8080/health
curl http://localhost:8080/version

curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [
      {"role": "user", "content": "Hello!"}
    ],
    "max_tokens": 128
  }'
```

With the OpenAI Python SDK, point `base_url` at the server. The API
key is not checked, but the SDK requires a non-empty value:

```python
from openai import OpenAI

client = OpenAI(api_key="not-checked", base_url="http://localhost:8080/v1")

response = client.chat.completions.create(
    model="Qwen/Qwen3-0.6B",
    messages=[{"role": "user", "content": "Hi"}],
    max_tokens=128,
)
print(response.choices[0].message.content)
```

## Server options

The ones most people touch (defaults from `llmforge/server.py`):

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | none | Model path or Hugging Face repo |
| `--host` | `127.0.0.1` | Host to bind |
| `--port` | `8080` | Port to listen on |
| `--adapter-path` | none | LoRA adapter weights/config |
| `--allowed-origins` | `*` | CORS origins, comma-separated |
| `--temp` | `0.0` | Default sampling temperature |
| `--top-p` | `1.0` | Default nucleus sampling top-p |
| `--top-k` | `0` | Default top-k (0 disables) |
| `--max-tokens` | `512` | Default max tokens per response |
| `--prompt-cache-size` | `10` | Distinct KV caches kept in memory |
| `--log-level` | `INFO` | Logging level |
