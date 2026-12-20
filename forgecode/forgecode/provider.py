"""Unified streaming LLM adapters for Anthropic Messages & OpenAI Chat Completions."""

from __future__ import annotations

import http.client
import json
import ssl
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import urlparse

from .config import AppConfig

ANTHROPIC_VERSION = "2023-06-01"


class ProviderError(RuntimeError):
    """Typed error raised by LLM provider adapters."""


@dataclass
class TurnResult:
    content: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0


def iter_sse_events(resp: http.client.HTTPResponse):
    """Yield (event_name, data_str) tuples from an SSE HTTPResponse."""
    event_name: str | None = None
    data_lines: list[str] = []
    while True:
        raw_line = resp.readline()
        if not raw_line:
            if data_lines:
                yield (event_name, "\n".join(data_lines))
            break
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if line == "":
            if data_lines:
                yield (event_name, "\n".join(data_lines))
                event_name = None
                data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())


def _open_http_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int = 120):
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    if parsed.scheme == "https":
        ctx = ssl.create_default_context()
        conn = http.client.HTTPSConnection(host, port or 443, timeout=timeout, context=ctx)
    else:
        conn = http.client.HTTPConnection(host, port or 80, timeout=timeout)
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
    req_headers.update(headers)
    conn.request("POST", path, body=body, headers=req_headers)
    resp = conn.getresponse()
    return conn, resp


class BaseProvider:
    kind: str
    base_url: str

    def stream_chat(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
        temperature: float | None,
        on_text_delta: Callable[[str], None] | None = None,
        on_thinking_delta: Callable[[str], None] | None = None,
    ) -> TurnResult:
        raise NotImplementedError


class AnthropicProvider(BaseProvider):
    kind = "anthropic"

    def __init__(self, base_url: str, api_key: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def _endpoint(self) -> str:
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/messages"
        return f"{self.base_url}/v1/messages"

    @staticmethod
    def _serialize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for msg in messages:
            blocks = []
            for b in msg.get("content", []):
                btype = b.get("type")
                if btype == "thinking":
                    continue
                if btype == "text":
                    blocks.append({"type": "text", "text": b.get("text", "")})
                elif btype == "tool_use":
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": b["id"],
                            "name": b["name"],
                            "input": b.get("input", {}),
                        }
                    )
                elif btype == "tool_result":
                    blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": b["tool_use_id"],
                            "content": b.get("content", ""),
                            "is_error": bool(b.get("is_error", False)),
                        }
                    )
            out.append({"role": msg["role"], "content": blocks})
        return out

    def stream_chat(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
        temperature: float | None,
        on_text_delta: Callable[[str], None] | None = None,
        on_thinking_delta: Callable[[str], None] | None = None,
    ) -> TurnResult:
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "stream": True,
            "messages": self._serialize_messages(messages),
        }
        if system.strip():
            payload["system"] = system
        if tools:
            payload["tools"] = [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "input_schema": t["input_schema"],
                }
                for t in tools
            ]
        if temperature is not None:
            payload["temperature"] = temperature

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": ANTHROPIC_VERSION,
        }
        conn, resp = _open_http_post(self._endpoint(), headers, payload)
        try:
            if resp.status >= 400:
                body = resp.read().decode("utf-8", errors="replace")
                raise ProviderError(f"HTTP {resp.status}: {body}")

            blocks: dict[int, dict[str, Any]] = {}
            stop_reason: str | None = None
            input_tokens = 0
            output_tokens = 0

            for _ev, data in iter_sse_events(resp):
                if data == "[DONE]":
                    continue
                try:
                    val = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise ProviderError(f"Invalid Anthropic SSE JSON: {exc}") from exc

                etype = val.get("type", "")
                if etype == "message_start":
                    usage = (val.get("message") or {}).get("usage") or {}
                    input_tokens = int(usage.get("input_tokens", input_tokens))
                    output_tokens = int(usage.get("output_tokens", output_tokens))
                elif etype == "content_block_start":
                    idx = int(val.get("index", 0))
                    cb = val.get("content_block") or {}
                    ctype = cb.get("type")
                    if ctype == "text":
                        initial = cb.get("text", "")
                        if initial and on_text_delta:
                            on_text_delta(initial)
                        blocks[idx] = {"type": "text", "text": initial}
                    elif ctype == "thinking":
                        initial = cb.get("thinking", "")
                        if initial and on_thinking_delta:
                            on_thinking_delta(initial)
                        blocks[idx] = {"type": "thinking", "thinking": initial}
                    elif ctype == "tool_use":
                        blocks[idx] = {
                            "type": "tool_use",
                            "id": cb.get("id", f"toolu_{idx}"),
                            "name": cb.get("name", ""),
                            "_args_json": "",
                        }
                elif etype == "content_block_delta":
                    idx = int(val.get("index", 0))
                    delta = val.get("delta") or {}
                    dtype = delta.get("type")
                    if dtype == "text_delta":
                        txt = delta.get("text", "")
                        if idx in blocks:
                            blocks[idx]["text"] += txt
                        if txt and on_text_delta:
                            on_text_delta(txt)
                    elif dtype == "thinking_delta":
                        th = delta.get("thinking", "")
                        if idx in blocks:
                            blocks[idx]["thinking"] += th
                        if th and on_thinking_delta:
                            on_thinking_delta(th)
                    elif dtype == "input_json_delta":
                        if idx in blocks:
                            blocks[idx]["_args_json"] += delta.get("partial_json", "")
                elif etype == "message_delta":
                    stop_reason = (val.get("delta") or {}).get("stop_reason", stop_reason)
                    usage = val.get("usage") or {}
                    if "output_tokens" in usage:
                        output_tokens = int(usage["output_tokens"])
                elif etype == "error":
                    msg = (val.get("error") or {}).get("message", "Unknown Anthropic stream error")
                    raise ProviderError(msg)

            content = []
            for idx in sorted(blocks):
                b = blocks[idx]
                if b["type"] == "tool_use":
                    raw = b.pop("_args_json", "")
                    try:
                        parsed_input = json.loads(raw) if raw.strip() else {}
                    except json.JSONDecodeError:
                        parsed_input = {"_raw": raw}
                    b["input"] = parsed_input
                content.append(b)

            return TurnResult(
                content=content,
                stop_reason=stop_reason,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
        finally:
            conn.close()


class OpenAiProvider(BaseProvider):
    kind = "openai"

    def __init__(self, base_url: str, api_key: str | None) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    @staticmethod
    def _serialize_messages(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if system.strip():
            out.append({"role": "system", "content": system})
        for msg in messages:
            role = msg["role"]
            blocks = msg.get("content", [])
            if role == "user":
                text_parts = []
                tool_results = []
                for b in blocks:
                    if b.get("type") == "text":
                        text_parts.append(b.get("text", ""))
                    elif b.get("type") == "tool_result":
                        body = b.get("content", "")
                        if b.get("is_error"):
                            body = f"[ERROR] {body}"
                        tool_results.append(
                            {
                                "role": "tool",
                                "tool_call_id": b["tool_use_id"],
                                "content": body,
                            }
                        )
                out.extend(tool_results)
                if text_parts:
                    out.append({"role": "user", "content": "\n".join(text_parts)})
            else:
                text_parts = []
                tool_calls = []
                for b in blocks:
                    if b.get("type") == "text":
                        text_parts.append(b.get("text", ""))
                    elif b.get("type") == "tool_use":
                        tool_calls.append(
                            {
                                "id": b["id"],
                                "type": "function",
                                "function": {
                                    "name": b["name"],
                                    "arguments": json.dumps(b.get("input", {})),
                                },
                            }
                        )
                item: dict[str, Any] = {
                    "role": "assistant",
                    "content": "\n".join(text_parts) if text_parts else (None if tool_calls else ""),
                }
                if tool_calls:
                    item["tool_calls"] = tool_calls
                out.append(item)
        return out

    def stream_chat(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
        temperature: float | None,
        on_text_delta: Callable[[str], None] | None = None,
        on_thinking_delta: Callable[[str], None] | None = None,
    ) -> TurnResult:
        payload: dict[str, Any] = {
            "model": model,
            "stream": True,
            "max_tokens": max_tokens,
            "messages": self._serialize_messages(system, messages),
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["input_schema"],
                    },
                }
                for t in tools
            ]
        if temperature is not None:
            payload["temperature"] = temperature

        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        conn, resp = _open_http_post(self._endpoint(), headers, payload)
        try:
            if resp.status >= 400:
                body = resp.read().decode("utf-8", errors="replace")
                raise ProviderError(f"HTTP {resp.status}: {body}")

            full_text: list[str] = []
            full_thinking: list[str] = []
            tool_calls: dict[int, dict[str, str]] = {}
            stop_reason: str | None = None
            input_tokens = 0
            output_tokens = 0

            for _ev, data in iter_sse_events(resp):
                if data == "[DONE]":
                    continue
                try:
                    val = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise ProviderError(f"Invalid OpenAI SSE JSON: {exc}") from exc

                if "error" in val and val["error"]:
                    msg = val["error"].get("message", "Unknown OpenAI stream error")
                    raise ProviderError(msg)

                usage = val.get("usage") or {}
                if "prompt_tokens" in usage:
                    input_tokens = int(usage["prompt_tokens"])
                if "completion_tokens" in usage:
                    output_tokens = int(usage["completion_tokens"])

                choices = val.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    stop_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}

                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if reasoning:
                    full_thinking.append(reasoning)
                    if on_thinking_delta:
                        on_thinking_delta(reasoning)

                text = delta.get("content")
                if text:
                    full_text.append(text)
                    if on_text_delta:
                        on_text_delta(text)

                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0))
                    entry = tool_calls.setdefault(idx, {"id": "", "name": "", "args": ""})
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["args"] += fn["arguments"]

            content: list[dict[str, Any]] = []
            if full_thinking:
                content.append({"type": "thinking", "thinking": "".join(full_thinking)})
            if full_text:
                content.append({"type": "text", "text": "".join(full_text)})
            for idx in sorted(tool_calls):
                tc = tool_calls[idx]
                raw = tc["args"]
                try:
                    parsed = json.loads(raw) if raw.strip() else {}
                except json.JSONDecodeError:
                    parsed = {"_raw": raw}
                content.append(
                    {
                        "type": "tool_use",
                        "id": tc["id"] or f"call_{idx}",
                        "name": tc["name"],
                        "input": parsed,
                    }
                )

            return TurnResult(
                content=content,
                stop_reason=stop_reason,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
        finally:
            conn.close()


def build_provider(cfg: AppConfig) -> BaseProvider:
    base_url = cfg.effective_base_url()
    key = cfg.api_key.strip() if cfg.api_key else None
    if cfg.provider == "anthropic":
        if not key:
            raise ProviderError(
                "Missing API key for anthropic. Set FORGE_API_KEY, API_KEY, ANTHROPIC_API_KEY, or ~/.config/forgecode/config.toml"
            )
        return AnthropicProvider(base_url, key)
    is_local = "127.0.0.1" in base_url or "localhost" in base_url
    if not key and not is_local:
        raise ProviderError(
            "Missing API key for openai. Set FORGE_API_KEY, API_KEY, OPENAI_API_KEY, OPENROUTER_API_KEY, or ~/.config/forgecode/config.toml"
        )
    return OpenAiProvider(base_url, key)
