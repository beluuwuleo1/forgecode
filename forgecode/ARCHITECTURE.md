# Architecture Specification — ForgeCode (Clean-Room, Zero-Dependency Python)

> **Phase 1 (REA) Note:** Neither the `rea-agents` MCP server nor an installed Claude Code CLI binary was present on this machine. Rather than fabricating reverse-engineering evidence or copying proprietary code/prompts, this architecture is built **clean-room** from open public specifications:
> - Anthropic Messages API (`POST /v1/messages`, SSE streaming, `tool_use`/`tool_result`)
> - OpenAI Chat Completions API (`POST /v1/chat/completions`, compatible with OpenRouter, Ollama, vLLM, LM Studio)
> - Model Context Protocol (MCP) JSON-RPC 2.0 over stdio and HTTP/SSE
> - RFC 6455 WebSocket + HTTP local remote control bridge
>
> **Runtime Note:** Per user direction (`just dont use rust and build it in f`), this implementation lives in `F:\forgecode` and uses **pure Python 3.14 standard library only** — zero Rust toolchain, zero Bun/Node.js/JS runtime, zero external pip packages, zero telemetry.

## Module Layout (`F:\forgecode\forgecode\`)
- `config.py` — Layered config resolution (CLI > env > `.forgecode/config.toml` > `~/.config/forgecode/config.toml` > defaults) + `.mcp.json` import.
- `provider.py` — Streaming SSE adapters (`AnthropicProvider`, `OpenAiProvider`) using `http.client`/`ssl`, handling chunked tool calls, reasoning tokens, token usage, and keyless local endpoints.
- `tools.py` — `read_file`, `write_file`, `edit_file` (`difflib.unified_diff`), `glob_search`, `grep_search`, `run_shell` (PowerShell on Windows / `sh` on Unix), `spawn_subagent` schema, and `PermissionGate`.
- `hooks.py` — `PreToolUse`, `PostToolUse`, `UserPromptSubmit`, `Stop` shell hook runner (exit code 2 blocks).
- `context.py` — `FORGE.md`/`CLAUDE.md`/`AGENTS.md` upward discovery, JSONL session persistence, token estimation, and deterministic/LLM-assisted compaction.
- `mcp.py` — `StdioMcpClient` and `HttpSseMcpClient` (Streamable HTTP + legacy SSE `event: endpoint`) with `mcp__<server>__<tool>` routing.
- `agent.py` — `AgentSession` loop, slash commands, thread-safe `PermissionBroker` (race-safe local/remote approval), event pub/sub, and read-only sub-agents.
- `remote.py` — Local token-authenticated HTTP + RFC 6455 WebSocket server (`127.0.0.1` default, random 256-bit bearer token, built-in zero-CDN mobile-friendly HTML client at `/`).
- `cli.py` — ANSI interactive CLI loop, colorized diffs, `y`/`a`/`n` permission prompts, headless `-p` mode, `--serve` daemon mode, `init-config`, and `config`.
