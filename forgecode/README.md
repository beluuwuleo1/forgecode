# ForgeCode (`F:\forgecode`)

A clean-room, **zero-dependency pure Python** BYOK agentic coding CLI with MCP support and a local HTTP/WebSocket remote access bridge.

- **Zero Rust / Zero Bun / Zero Node.js / Zero pip deps**: Runs straight on Python 3.11+ stdlib (`tomllib`, `http.client`, `difflib`, `subprocess`, RFC 6455 WebSocket server).
- **BYOK Only & Zero Telemetry**: No OAuth, no console login, no subscription checks. Works directly with Anthropic API and any OpenAI-compatible endpoint (OpenRouter, Ollama, vLLM, LM Studio).

## Quick Start

```powershell
# Run with OpenRouter / OpenAI-compatible endpoint
$env:FORGE_PROVIDER = "openai"
$env:BASE_URL = "https://openrouter.ai/api/v1"
$env:API_KEY = "sk-or-..."
$env:MODEL = "anthropic/claude-sonnet-4"
F:\forgecode\forgecode.cmd

# Run with Anthropic direct
$env:ANTHROPIC_API_KEY = "sk-ant-..."
F:\forgecode\forgecode.cmd

# Run with local keyless Ollama
F:\forgecode\forgecode.cmd --provider openai --base-url http://127.0.0.1:11434/v1 --model qwen2.5-coder:14b

# Single non-interactive prompt
F:\forgecode\forgecode.cmd -p "Summarize README.md" --auto-approve

# Generate & inspect ~/.config/forgecode/config.toml
F:\forgecode\forgecode.cmd init-config
F:\forgecode\forgecode.cmd config
```

## Slash Commands
- `/help`, `/clear`, `/compact [focus]`, `/model [id]`, `/provider [anthropic|openai]`, `/config`, `/mcp`, `/permissions [reset]`, `/remote`, `/quit`

## Remote Access (Local HTTP + WebSocket)

```powershell
# Alongside interactive CLI
F:\forgecode\forgecode.cmd --remote --remote-port 7878

# Headless daemon mode
F:\forgecode\forgecode.cmd --serve --remote-bind 127.0.0.1 --remote-port 7878 --remote-token "your-strong-token"
```

Open `http://127.0.0.1:7878/?token=your-strong-token` in any browser/phone to stream responses, send prompts, cancel turns, and approve/deny tool calls in real time.

Endpoints (auth via `Authorization: Bearer <token>` or `?token=<token>`, except `/health` and `/`):
- `GET /health`
- `GET /api/state`
- `POST /api/prompt` (`{"text": "..."}`)
- `POST /api/permissions/<id>` (`{"decision": "allow_once" | "allow_session" | "deny"}`)
- `GET /ws` (bidirectional WebSocket: `snapshot`, `event`, `command_result`, `ack`, `error`, `pong` / `prompt`, `permission_response`, `command`, `cancel`, `ping`)

## Running Tests

```powershell
cd F:\forgecode
python -m unittest discover -s tests -v
```
