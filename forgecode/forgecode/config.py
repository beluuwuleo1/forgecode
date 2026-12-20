"""Layered configuration loader (CLI > env > project TOML > user TOML > defaults)."""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def normalize_provider(raw: str) -> str:
    val = raw.strip().lower()
    if val in ("anthropic", "claude"):
        return "anthropic"
    if val in ("openai", "openrouter", "openai-compatible", "local", "ollama"):
        return "openai"
    raise ValueError(f"Unknown provider '{raw}'. Use 'anthropic' or 'openai'.")


@dataclass
class PermissionsConfig:
    allow: list[str] = field(default_factory=list)
    deny: list[str] = field(default_factory=list)


@dataclass
class RemoteConfig:
    enabled: bool = False
    bind: str = "127.0.0.1"
    port: int = 7878
    token: str | None = None


@dataclass
class McpServerConfig:
    name: str
    transport: str  # "stdio" or "sse"
    enabled: bool = True
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)


@dataclass
class HookRule:
    event: str  # PreToolUse, PostToolUse, UserPromptSubmit, Stop
    command: str
    matcher: str | None = None
    timeout_secs: int = 10


@dataclass
class CliOverrides:
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    auto_approve: bool = False
    remote_enabled: bool = False
    remote_bind: str | None = None
    remote_port: int | None = None
    remote_token: str | None = None


@dataclass
class AppConfig:
    provider: str = "anthropic"
    model: str = "claude-sonnet-4-20250514"
    base_url: str | None = None
    api_key: str | None = None
    max_tokens: int = 8192
    max_context_tokens: int = 200_000
    compaction_threshold_ratio: float = 0.78
    auto_approve: bool = False
    temperature: float | None = None
    system_prompt: str | None = None
    permissions: PermissionsConfig = field(default_factory=PermissionsConfig)
    remote: RemoteConfig = field(default_factory=RemoteConfig)
    mcp_servers: list[McpServerConfig] = field(default_factory=list)
    hooks: list[HookRule] = field(default_factory=list)

    @staticmethod
    def user_config_path() -> Path:
        return Path.home() / ".config" / "forgecode" / "config.toml"

    @staticmethod
    def sessions_dir() -> Path:
        return Path.home() / ".config" / "forgecode" / "sessions"

    def effective_base_url(self) -> str:
        if self.base_url and self.base_url.strip():
            return self.base_url.strip().rstrip("/")
        if self.provider == "anthropic":
            return "https://api.anthropic.com"
        return "https://api.openai.com/v1"

    def masked_api_key(self) -> str:
        if not self.api_key:
            return "<not set>"
        if len(self.api_key) > 8:
            return f"{self.api_key[:4]}...{self.api_key[-4:]}"
        return "***"

    def sanitized_summary(self) -> str:
        remote_state = "enabled" if self.remote.enabled else "disabled"
        return (
            f"provider   : {self.provider}\n"
            f"model      : {self.model}\n"
            f"base_url   : {self.effective_base_url()}\n"
            f"api_key    : {self.masked_api_key()}\n"
            f"max_tokens : {self.max_tokens}\n"
            f"auto_appr  : {self.auto_approve}\n"
            f"remote     : {remote_state} ({self.remote.bind}:{self.remote.port})"
        )

    def apply_dict(self, data: dict[str, Any]) -> None:
        if "provider" in data:
            self.provider = normalize_provider(str(data["provider"]))
        if "model" in data:
            self.model = str(data["model"])
        if "base_url" in data:
            self.base_url = str(data["base_url"]) if data["base_url"] else None
        if "api_key" in data:
            self.api_key = str(data["api_key"]) if data["api_key"] else None
        if "max_tokens" in data:
            self.max_tokens = int(data["max_tokens"])
        if "max_context_tokens" in data:
            self.max_context_tokens = int(data["max_context_tokens"])
        if "compaction_threshold_ratio" in data:
            self.compaction_threshold_ratio = float(data["compaction_threshold_ratio"])
        if "auto_approve" in data:
            self.auto_approve = bool(data["auto_approve"])
        if "temperature" in data:
            self.temperature = float(data["temperature"]) if data["temperature"] is not None else None
        if "system_prompt" in data:
            self.system_prompt = str(data["system_prompt"]) if data["system_prompt"] else None

        if isinstance(data.get("permissions"), dict):
            p = data["permissions"]
            if "allow" in p:
                self.permissions.allow = [str(x) for x in p["allow"]]
            if "deny" in p:
                self.permissions.deny = [str(x) for x in p["deny"]]

        if isinstance(data.get("remote"), dict):
            r = data["remote"]
            if "enabled" in r:
                self.remote.enabled = bool(r["enabled"])
            if "bind" in r:
                self.remote.bind = str(r["bind"])
            if "port" in r:
                self.remote.port = int(r["port"])
            if "token" in r:
                self.remote.token = str(r["token"]) if r["token"] else None

        if isinstance(data.get("mcp_servers"), list):
            for entry in data["mcp_servers"]:
                if not isinstance(entry, dict) or "name" not in entry:
                    continue
                self.mcp_servers.append(
                    McpServerConfig(
                        name=str(entry["name"]),
                        transport=str(entry.get("transport", "stdio")).lower(),
                        enabled=bool(entry.get("enabled", True)),
                        command=entry.get("command"),
                        args=[str(a) for a in entry.get("args", [])],
                        env={str(k): str(v) for k, v in entry.get("env", {}).items()},
                        url=entry.get("url"),
                        headers={str(k): str(v) for k, v in entry.get("headers", {}).items()},
                    )
                )

        if isinstance(data.get("hooks"), list):
            for entry in data["hooks"]:
                if not isinstance(entry, dict) or "event" not in entry or "command" not in entry:
                    continue
                self.hooks.append(
                    HookRule(
                        event=str(entry["event"]),
                        command=str(entry["command"]),
                        matcher=entry.get("matcher"),
                        timeout_secs=int(entry.get("timeout_secs", 10)),
                    )
                )

    def apply_env(self) -> None:
        env = os.environ
        if env.get("FORGE_PROVIDER"):
            try:
                self.provider = normalize_provider(env["FORGE_PROVIDER"])
            except ValueError:
                pass
        model = env.get("FORGE_MODEL") or env.get("MODEL")
        if model and model.strip():
            self.model = model.strip()

        base = env.get("FORGE_BASE_URL") or env.get("BASE_URL")
        if base and base.strip():
            self.base_url = base.strip()
        elif self.provider == "anthropic" and env.get("ANTHROPIC_BASE_URL", "").strip():
            self.base_url = env["ANTHROPIC_BASE_URL"].strip()
        elif self.provider == "openai" and env.get("OPENAI_BASE_URL", "").strip():
            self.base_url = env["OPENAI_BASE_URL"].strip()

        key = env.get("FORGE_API_KEY") or env.get("API_KEY")
        if key and key.strip():
            self.api_key = key.strip()
        elif self.provider == "anthropic" and env.get("ANTHROPIC_API_KEY", "").strip():
            self.api_key = env["ANTHROPIC_API_KEY"].strip()
        elif self.provider == "openai":
            k2 = env.get("OPENAI_API_KEY") or env.get("OPENROUTER_API_KEY")
            if k2 and k2.strip():
                self.api_key = k2.strip()

        if env.get("FORGE_REMOTE_TOKEN", "").strip():
            self.remote.token = env["FORGE_REMOTE_TOKEN"].strip()

    @classmethod
    def load(cls, cwd: Path, overrides: CliOverrides | None = None) -> "AppConfig":
        cfg = cls()
        user_path = cls.user_config_path()
        if user_path.is_file():
            with user_path.open("rb") as f:
                cfg.apply_dict(tomllib.load(f))

        project_path = cwd / ".forgecode" / "config.toml"
        if project_path.is_file():
            with project_path.open("rb") as f:
                cfg.apply_dict(tomllib.load(f))

        mcp_json = cwd / ".mcp.json"
        if mcp_json.is_file():
            try:
                parsed = json.loads(mcp_json.read_text(encoding="utf-8"))
                servers = parsed.get("mcpServers", {})
                if isinstance(servers, dict):
                    existing = {s.name for s in cfg.mcp_servers}
                    for name, entry in servers.items():
                        if name in existing or not isinstance(entry, dict):
                            continue
                        if entry.get("command"):
                            cfg.mcp_servers.append(
                                McpServerConfig(
                                    name=name,
                                    transport="stdio",
                                    command=str(entry["command"]),
                                    args=[str(a) for a in entry.get("args", [])],
                                    env={str(k): str(v) for k, v in entry.get("env", {}).items()},
                                )
                            )
                        elif entry.get("url"):
                            cfg.mcp_servers.append(
                                McpServerConfig(
                                    name=name,
                                    transport="sse",
                                    url=str(entry["url"]),
                                    headers={str(k): str(v) for k, v in entry.get("headers", {}).items()},
                                )
                            )
            except Exception:
                pass

        cfg.apply_env()

        if overrides:
            if overrides.provider:
                cfg.provider = normalize_provider(overrides.provider)
            if overrides.model:
                cfg.model = overrides.model
            if overrides.base_url:
                cfg.base_url = overrides.base_url
            if overrides.api_key:
                cfg.api_key = overrides.api_key
            if overrides.auto_approve:
                cfg.auto_approve = True
            if overrides.remote_enabled:
                cfg.remote.enabled = True
            if overrides.remote_bind:
                cfg.remote.bind = overrides.remote_bind
            if overrides.remote_port is not None:
                cfg.remote.port = overrides.remote_port
            if overrides.remote_token:
                cfg.remote.token = overrides.remote_token

        return cfg

    @staticmethod
    def write_sample_config(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        sample = """# ForgeCode configuration (BYOK - zero OAuth / zero telemetry)
provider = "anthropic" # or "openai" (OpenRouter, Ollama, vLLM, LM Studio)
model = "claude-sonnet-4-20250514"
# base_url = "https://api.anthropic.com"
# api_key = "sk-..." # prefer env vars: ANTHROPIC_API_KEY / OPENAI_API_KEY / OPENROUTER_API_KEY / FORGE_API_KEY
max_tokens = 8192
max_context_tokens = 200000
compaction_threshold_ratio = 0.78
auto_approve = false

[permissions]
allow = []
deny = []

[remote]
enabled = false
bind = "127.0.0.1"
port = 7878
# token = "set-a-strong-random-token"

# Example MCP server (stdio)
# [[mcp_servers]]
# name = "filesystem"
# transport = "stdio"
# command = "npx"
# args = ["-y", "@modelcontextprotocol/server-filesystem", "."]

# Example MCP server (HTTP/SSE)
# [[mcp_servers]]
# name = "local-tools"
# transport = "sse"
# url = "http://127.0.0.1:8000/sse"
"""
        path.write_text(sample, encoding="utf-8")
