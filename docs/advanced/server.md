# Server Guide

If you want other applications to talk to a model over HTTP, this
is the way in: an HTTP server with OpenAI-style endpoints. There's
no Python `serve()` helper today, so you start it from the CLI:

```bash
llmforge server --model Qwen/Qwen3-0.6B
# same thing: llmforge.server --model Qwen/Qwen3-0.6B
```

It listens on `127.0.0.1:8080` by default. `--host` / `--port`
change that, and `llmforge server --help` has the full option list —
sampling defaults like `--temp`, `--top-p`, `--max-tokens`, prompt
cache size, `--adapter-path`, `--allowed-origins`, and so on.

> The server has no authentication. It only implements basic
> security checks, so don't expose it to the internet as-is. Put
> something in front of it if it needs to be reachable.

We verified this 2026-12-16 on CPU with Qwen2.5-0.5B-Instruct:
`/health`, `/version`, `/v1/models`, `/v1/chat/completions` and
`/v1/completions` all respond. The server is single-process, so
don't expect it to soak up parallel load like a production serving
stack. `--pipeline` (distributed sharding from the mlx original)
isn't supported and errors clearly instead of being ignored.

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

The OpenAI Python SDK works too — just point `base_url` at the
server. We don't check the API key, but the SDK insists on a
non-empty value, so pass anything:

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

The ones most people actually touch, with defaults from
`llmforge/server.py`. The rest are in `--help`:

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
