"""JSON-RPC 2.0 MCP client over stdio and HTTP/SSE (Streamable HTTP + legacy SSE)."""

from __future__ import annotations

import http.client
import json
import os
import re
import ssl
import subprocess
import threading
import urllib.parse
from typing import Any

from .config import McpServerConfig
from .provider import iter_sse_events
from .tools import ToolOutput


def _sanitize_ident(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", raw)


def _extract_call_result(result: dict[str, Any]) -> tuple[str, bool]:
    is_error = bool(result.get("isError", False))
    content = result.get("content")
    if isinstance(content, list):
        parts = [
            item["text"] if isinstance(item, dict) and "text" in item else json.dumps(item)
            for item in content
        ]
        return "\n".join(parts), is_error
    return ("" if result is None else json.dumps(result)), is_error


def _parse_tools_list(result: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for item in result.get("tools", []) or []:
        if not isinstance(item, dict) or "name" not in item:
            continue
        out.append(
            {
                "name": str(item["name"]),
                "description": str(item.get("description", "")),
                "input_schema": item.get("inputSchema") or {"type": "object", "properties": {}},
            }
        )
    return out


class StdioMcpClient:
    def __init__(self, command: str, args: list[str], env: dict[str, str]) -> None:
        merged_env = dict(os.environ)
        merged_env.update(env)
        self._proc = subprocess.Popen(
            [command, *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=merged_env,
        )
        self._lock = threading.Lock()
        self._next_id = 1
        self._pending: dict[int, tuple[threading.Event, list[Any]]] = {}
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

        self.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "forgecode", "version": "0.1.0"},
            },
        )
        self.notify("notifications/initialized", {})

    def _read_loop(self) -> None:
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            s = line.strip()
            if not s:
                continue
            try:
                msg = json.loads(s)
            except json.JSONDecodeError:
                continue
            req_id = msg.get("id")
            if isinstance(req_id, int):
                with self._lock:
                    waiter = self._pending.pop(req_id, None)
                if waiter:
                    ev, box = waiter
                    if "error" in msg and msg["error"]:
                        box.append(RuntimeError(msg["error"].get("message", "MCP JSON-RPC error")))
                    else:
                        box.append(msg.get("result") or {})
                    ev.set()
        # Wake any remaining waiters on EOF
        with self._lock:
            for ev, box in self._pending.values():
                box.append(RuntimeError("MCP stdio server exited"))
                ev.set()
            self._pending.clear()

    def request(self, method: str, params: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
        assert self._proc.stdin is not None
        ev = threading.Event()
        box: list[Any] = []
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            self._pending[req_id] = (ev, box)
        payload = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        self._proc.stdin.write(payload + "\n")
        self._proc.stdin.flush()
        if not ev.wait(timeout):
            with self._lock:
                self._pending.pop(req_id, None)
            raise TimeoutError(f"MCP stdio request '{method}' timed out")
        val = box[0]
        if isinstance(val, Exception):
            raise val
        return val

    def notify(self, method: str, params: dict[str, Any]) -> None:
        assert self._proc.stdin is not None
        payload = json.dumps({"jsonrpc": "2.0", "method": method, "params": params})
        self._proc.stdin.write(payload + "\n")
        self._proc.stdin.flush()

    def list_tools(self) -> list[dict[str, Any]]:
        return _parse_tools_list(self.request("tools/list", {}))

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> ToolOutput:
        res = self.request("tools/call", {"name": tool_name, "arguments": arguments})
        text, is_err = _extract_call_result(res)
        return ToolOutput(content=text, is_error=is_err)

    def close(self) -> None:
        try:
            self._proc.terminate()
            self._proc.wait(timeout=2)
        except Exception:
            try:
                self._proc.kill()
            except OSError:
                pass
        for stream in (self._proc.stdin, self._proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


class HttpSseMcpClient:
    """Supports Streamable HTTP (JSON/SSE POST) and legacy HTTP+SSE (`event: endpoint`)."""

    def __init__(self, url: str, headers: dict[str, str]) -> None:
        self.url = url
        self.headers = dict(headers)
        self.message_endpoint = url
        self._next_id = 1
        self._lock = threading.Lock()
        self._pending: dict[int, tuple[threading.Event, list[Any]]] = {}

        # Attempt direct Streamable HTTP initialize first
        init_payload = {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "forgecode", "version": "0.1.0"},
            },
        }
        try:
            status, _ctype, _body = self._post_raw(url, init_payload)
            if 200 <= status < 300:
                self._notify("notifications/initialized", {})
                return
        except Exception:
            pass

        # Fallback to legacy SSE endpoint discovery
        ready = threading.Event()
        err_box: list[Exception] = []
        threading.Thread(target=self._sse_loop, args=(ready, err_box), daemon=True).start()
        if not ready.wait(10.0):
            raise TimeoutError("Timed out waiting for MCP SSE 'endpoint' event")
        if err_box:
            raise err_box[0]
        self.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "forgecode", "version": "0.1.0"},
            },
        )
        self._notify("notifications/initialized", {})

    def _open_conn(self, target_url: str, timeout: int = 30):
        parsed = urllib.parse.urlparse(target_url)
        host = parsed.hostname or "127.0.0.1"
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        if parsed.scheme == "https":
            conn = http.client.HTTPSConnection(host, parsed.port or 443, timeout=timeout, context=ssl.create_default_context())
        else:
            conn = http.client.HTTPConnection(host, parsed.port or 80, timeout=timeout)
        return conn, path

    def _post_raw(self, target_url: str, payload: dict[str, Any]) -> tuple[int, str, str]:
        conn, path = self._open_conn(target_url)
        try:
            body = json.dumps(payload).encode("utf-8")
            hdrs = {
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                "Content-Length": str(len(body)),
            }
            hdrs.update(self.headers)
            conn.request("POST", path, body=body, headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, resp.getheader("Content-Type") or "", raw
        finally:
            conn.close()

    def _sse_loop(self, ready: threading.Event, err_box: list[Exception]) -> None:
        try:
            conn, path = self._open_conn(self.url, timeout=120)
            hdrs = {"Accept": "text/event-stream"}
            hdrs.update(self.headers)
            conn.request("GET", path, headers=hdrs)
            resp = conn.getresponse()
            if resp.status >= 400:
                raise RuntimeError(f"MCP SSE connect failed with HTTP {resp.status}")
            for ev, data in iter_sse_events(resp):
                if ev == "endpoint":
                    self.message_endpoint = urllib.parse.urljoin(self.url, data.strip())
                    ready.set()
                else:
                    try:
                        msg = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    req_id = msg.get("id")
                    if isinstance(req_id, int):
                        with self._lock:
                            waiter = self._pending.pop(req_id, None)
                        if waiter:
                            ev_obj, box = waiter
                            if "error" in msg and msg["error"]:
                                box.append(RuntimeError(msg["error"].get("message", "MCP SSE error")))
                            else:
                                box.append(msg.get("result") or {})
                            ev_obj.set()
        except Exception as exc:
            err_box.append(exc)
            ready.set()

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        try:
            self._post_raw(
                self.message_endpoint,
                {"jsonrpc": "2.0", "method": method, "params": params},
            )
        except Exception:
            pass

    def request(self, method: str, params: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
        ev = threading.Event()
        box: list[Any] = []
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            self._pending[req_id] = (ev, box)

        status, ctype, raw = self._post_raw(
            self.message_endpoint,
            {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params},
        )
        if status >= 400:
            with self._lock:
                self._pending.pop(req_id, None)
            raise RuntimeError(f"MCP HTTP error {status}: {raw}")

        if "application/json" in ctype:
            with self._lock:
                self._pending.pop(req_id, None)
            msg = json.loads(raw)
            if "error" in msg and msg["error"]:
                raise RuntimeError(msg["error"].get("message", "MCP JSON-RPC error"))
            return msg.get("result") or {}

        if "text/event-stream" in ctype:
            for line in raw.splitlines():
                if line.startswith("data:"):
                    try:
                        msg = json.loads(line[5:].strip())
                    except json.JSONDecodeError:
                        continue
                    if msg.get("id") == req_id:
                        with self._lock:
                            self._pending.pop(req_id, None)
                        if "error" in msg and msg["error"]:
                            raise RuntimeError(msg["error"].get("message", "MCP SSE error"))
                        return msg.get("result") or {}

        if not ev.wait(timeout):
            with self._lock:
                self._pending.pop(req_id, None)
            raise TimeoutError(f"MCP SSE request '{method}' timed out")
        val = box[0]
        if isinstance(val, Exception):
            raise val
        return val

    def list_tools(self) -> list[dict[str, Any]]:
        return _parse_tools_list(self.request("tools/list", {}))

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> ToolOutput:
        res = self.request("tools/call", {"name": tool_name, "arguments": arguments})
        text, is_err = _extract_call_result(res)
        return ToolOutput(content=text, is_error=is_err)

    def close(self) -> None:
        pass


class McpManager:
    def __init__(self) -> None:
        self._clients: dict[str, Any] = {}
        self._tools: dict[str, dict[str, Any]] = {}
        self._errors: dict[str, str] = {}

    def connect_all(self, configs: list[McpServerConfig]) -> None:
        for cfg in configs:
            if not cfg.enabled:
                continue
            try:
                if cfg.transport == "stdio" and cfg.command:
                    client = StdioMcpClient(cfg.command, cfg.args, cfg.env)
                elif cfg.transport in ("sse", "http") and cfg.url:
                    client = HttpSseMcpClient(cfg.url, cfg.headers)
                else:
                    raise ValueError(f"Invalid MCP transport config for '{cfg.name}'")
                self.register_client(cfg.name, client)
            except Exception as exc:
                self._errors[cfg.name] = str(exc)

    def register_client(self, server_name: str, client: Any) -> int:
        listed = client.list_tools()
        self._clients[server_name] = client
        for tool in listed:
            ns = f"mcp__{_sanitize_ident(server_name)}__{_sanitize_ident(tool['name'])}"
            self._tools[ns] = {
                "server_name": server_name,
                "original_name": tool["name"],
                "definition": {
                    "name": ns,
                    "description": f"[MCP:{server_name}] {tool['description']}",
                    "input_schema": tool["input_schema"],
                },
            }
        return len(listed)

    def tool_definitions(self) -> list[dict[str, Any]]:
        return [self._tools[k]["definition"] for k in sorted(self._tools)]

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def call_tool(self, namespaced_name: str, arguments: dict[str, Any]) -> ToolOutput:
        entry = self._tools.get(namespaced_name)
        if not entry:
            return ToolOutput(content=f"Unknown MCP tool '{namespaced_name}'", is_error=True)
        client = self._clients.get(entry["server_name"])
        if not client:
            return ToolOutput(content=f"MCP server '{entry['server_name']}' is not connected", is_error=True)
        try:
            return client.call_tool(entry["original_name"], arguments)
        except Exception as exc:
            return ToolOutput(content=f"MCP tool error: {exc}", is_error=True)

    def status_report(self) -> str:
        if not self._clients and not self._errors:
            return "No MCP servers configured."
        lines: list[str] = []
        for name in sorted(self._clients):
            tools = sorted(k for k, v in self._tools.items() if v["server_name"] == name)
            lines.append(f"- {name}: connected ({len(tools)} tool(s))")
            for t in tools:
                lines.append(f"    • {t}")
        for name, err in sorted(self._errors.items()):
            lines.append(f"- {name}: ERROR ({err})")
        return "\n".join(lines)

    def close_all(self) -> None:
        for client in self._clients.values():
            try:
                client.close()
            except Exception:
                pass
