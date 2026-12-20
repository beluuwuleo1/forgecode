"""End-to-end integration tests for ForgeCode (zero external dependencies)."""

from __future__ import annotations

import base64
import http.client
import json
import os
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgecode.agent import AgentSession, PendingPermission
from forgecode.config import AppConfig, PermissionsConfig
from forgecode.context import ContextManager
from forgecode.mcp import HttpSseMcpClient, McpManager, StdioMcpClient
from forgecode.remote import _ws_read_frame, start_remote_server
from forgecode.tools import PermissionGate, execute_builtin_tool


def _start_mock_http(handler_cls):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return f"http://127.0.0.1:{port}", server


def _ws_client_handshake(host: str, port: int, path: str) -> socket.socket:
    sock = socket.create_connection((host, port), timeout=5)
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    req = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n"
    )
    sock.sendall(req.encode("ascii"))
    resp = b""
    while b"\r\n\r\n" not in resp:
        chunk = sock.recv(1024)
        if not chunk:
            break
        resp += chunk
    if not resp.startswith(b"HTTP/1.1 101"):
        sock.close()
        raise RuntimeError(f"WS upgrade failed: {resp!r}")
    return sock


def _ws_client_send_text(sock: socket.socket, text: str) -> None:
    payload = text.encode("utf-8")
    mask = os.urandom(4)
    header = bytearray([0x81])
    n = len(payload)
    if n < 126:
        header.append(0x80 | n)
    elif n < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", n))
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    sock.sendall(bytes(header) + mask + masked)


class ForgeCodeIntegrationTests(unittest.TestCase):
    def test_streaming_anthropic_tool_call_roundtrip(self) -> None:
        counter = {"n": 0}

        class MockAnthropic(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)
                n = counter["n"]
                counter["n"] += 1
                if n == 0:
                    sse = (
                        "event: message_start\n"
                        'data: {"type":"message_start","message":{"usage":{"input_tokens":42,"output_tokens":1}}}\n\n'
                        "event: content_block_start\n"
                        'data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"read_file"}}\n\n'
                        "event: content_block_delta\n"
                        'data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"path\\":\\""}}\n\n'
                        "event: content_block_delta\n"
                        'data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"hello.txt\\"}"}}\n\n'
                        "event: message_delta\n"
                        'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":12}}\n\n'
                    )
                else:
                    sse = (
                        "event: message_start\n"
                        'data: {"type":"message_start","message":{"usage":{"input_tokens":60,"output_tokens":2}}}\n\n'
                        "event: content_block_start\n"
                        'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
                        "event: content_block_delta\n"
                        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"File says: "}}\n\n'
                        "event: content_block_delta\n"
                        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello from disk"}}\n\n'
                        "event: message_delta\n"
                        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":8}}\n\n'
                    )
                data = sse.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        url, srv = _start_mock_http(MockAnthropic)
        try:
            with tempfile.TemporaryDirectory() as td:
                cwd = Path(td)
                (cwd / "hello.txt").write_text("hello from disk", encoding="utf-8")
                cfg = AppConfig(provider="anthropic", model="mock-claude", base_url=url, api_key="sk-test")
                agent = AgentSession(cfg, cwd, cwd / "sessions")
                reply = agent.run_turn("Read hello.txt")
                self.assertEqual(reply, "File says: hello from disk")
                snap = agent.snapshot()
                self.assertEqual(snap["total_input_tokens"], 102)
                self.assertEqual(snap["total_output_tokens"], 20)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_streaming_openai_openrouter_tool_call_roundtrip(self) -> None:
        counter = {"n": 0}

        class MockOpenAI(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)
                n = counter["n"]
                counter["n"] += 1
                if n == 0:
                    sse = (
                        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"read_file","arguments":"{\\"path\\":\\""}}]}}]}\n\n'
                        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"note.md\\"}"}}]},"finish_reason":"tool_calls"}]}\n\n'
                        "data: [DONE]\n\n"
                    )
                else:
                    sse = (
                        'data: {"choices":[{"delta":{"content":"Got: "}}]}\n\n'
                        'data: {"choices":[{"delta":{"content":"openrouter ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5}}\n\n'
                        "data: [DONE]\n\n"
                    )
                data = sse.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        url, srv = _start_mock_http(MockOpenAI)
        try:
            with tempfile.TemporaryDirectory() as td:
                cwd = Path(td)
                (cwd / "note.md").write_text("openrouter ok", encoding="utf-8")
                cfg = AppConfig(provider="openai", model="anthropic/claude-sonnet-4", base_url=f"{url}/v1", api_key="or-test")
                agent = AgentSession(cfg, cwd, cwd / "sessions")
                reply = agent.run_turn("Read note.md")
                self.assertEqual(reply, "Got: openrouter ok")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_tools_edit_search_shell_and_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cwd = Path(td)
            w = execute_builtin_tool(cwd, "write_file", {"path": "src/main.py", "content": 'print("old")\n'})
            self.assertFalse(w.is_error, w.content)

            e = execute_builtin_tool(cwd, "edit_file", {"path": "src/main.py", "old_text": "old", "new_text": "new"})
            self.assertFalse(e.is_error, e.content)
            self.assertIn('-print("old")', e.content)
            self.assertIn('+print("new")', e.content)

            g = execute_builtin_tool(cwd, "glob_search", {"pattern": "**/*.py"})
            self.assertIn("main.py", g.content)

            gr = execute_builtin_tool(cwd, "grep_search", {"pattern": "print"})
            self.assertIn("new", gr.content)

            sh = execute_builtin_tool(cwd, "run_shell", {"command": "echo forge-ok"})
            self.assertFalse(sh.is_error, sh.content)
            self.assertIn("forge-ok", sh.content)

            gate = PermissionGate(False, PermissionsConfig(allow=["run_shell:^echo "], deny=["run_shell:rm -rf"]))
            self.assertEqual(gate.check(cwd, "read_file", {"path": "src/main.py"}).decision, "allow")
            self.assertEqual(gate.check(cwd, "edit_file", {"path": "src/main.py", "old_text": "new", "new_text": "x"}).decision, "ask")
            self.assertEqual(gate.check(cwd, "run_shell", {"command": "echo hi"}).decision, "allow")
            self.assertEqual(gate.check(cwd, "run_shell", {"command": "rm -rf /"}).decision, "deny")

            gate.allow_for_session("edit_file")
            self.assertEqual(gate.check(cwd, "edit_file", {"path": "src/main.py"}).decision, "allow")

    def test_context_discovers_claude_md_and_compacts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cwd = Path(td)
            (cwd / "CLAUDE.md").write_text("Always write unit tests.", encoding="utf-8")
            ctx = ContextManager(cwd, cwd / "sessions")
            sys_prompt = ctx.build_system_prompt(None)
            self.assertIn("Always write unit tests.", sys_prompt)
            for i in range(10):
                ctx.push_message({"role": "user", "content": [{"type": "text", "text": f"msg {i}"}]})
            summary = ctx.build_deterministic_summary(4)
            removed = ctx.compact_with_summary(summary, 4)
            self.assertEqual(removed, 6)
            self.assertEqual(len(ctx.messages), 5)

    def test_mcp_http_and_stdio_discovery_and_invocation(self) -> None:
        class MockMcpHttp(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                method = body.get("method", "")
                req_id = body.get("id")
                if method == "initialize":
                    res = {"protocolVersion": "2024-11-05", "capabilities": {}, "serverInfo": {"name": "mock-http", "version": "1.0"}}
                elif method == "tools/list":
                    res = {"tools": [{"name": "echo_sum", "description": "Add", "inputSchema": {"type": "object"}}]}
                elif method == "tools/call":
                    args = body["params"]["arguments"]
                    res = {"content": [{"type": "text", "text": f"sum={args['a'] + args['b']}"}]}
                else:
                    res = {}
                raw = json.dumps({"jsonrpc": "2.0", "id": req_id, "result": res}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        url, srv = _start_mock_http(MockMcpHttp)
        mgr = McpManager()
        try:
            http_client = HttpSseMcpClient(f"{url}/mcp", {})
            self.assertEqual(mgr.register_client("calc", http_client), 1)
            out = mgr.call_tool("mcp__calc__echo_sum", {"a": 19, "b": 23})
            self.assertFalse(out.is_error)
            self.assertEqual(out.content, "sum=42")

            script = (
                "import sys, json\n"
                "for line in sys.stdin:\n"
                "    req = json.loads(line)\n"
                "    if 'id' not in req: continue\n"
                "    m = req.get('method')\n"
                "    if m == 'initialize': res = {'protocolVersion': '2024-11-05', 'capabilities': {}, 'serverInfo': {'name': 'py', 'version': '1.0'}}\n"
                "    elif m == 'tools/list': res = {'tools': [{'name': 'ping', 'description': 'pong', 'inputSchema': {'type': 'object'}}]}\n"
                "    elif m == 'tools/call': res = {'content': [{'type': 'text', 'text': 'pong!'}]}\n"
                "    else: res = {}\n"
                "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': res}) + '\\n')\n"
                "    sys.stdout.flush()\n"
            )
            stdio_client = StdioMcpClient(sys.executable, ["-u", "-c", script], {})
            self.assertEqual(mgr.register_client("py", stdio_client), 1)
            out2 = mgr.call_tool("mcp__py__ping", {})
            self.assertFalse(out2.is_error)
            self.assertEqual(out2.content, "pong!")
        finally:
            mgr.close_all()
            srv.shutdown()
            srv.server_close()

    def test_remote_bridge_auth_rest_and_websocket(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cwd = Path(td)
            cfg = AppConfig(provider="openai", model="mock-model")
            agent = AgentSession(cfg, cwd, cwd / "sessions")
            token = "secret-test-token-123"
            (host, port), srv, _t = start_remote_server(agent, "127.0.0.1", 0, token)
            try:
                # /health is public
                conn = http.client.HTTPConnection(host, port, timeout=5)
                conn.request("GET", "/health")
                self.assertEqual(conn.getresponse().status, 200)
                conn.close()

                # /api/state works without auth
                conn = http.client.HTTPConnection(host, port, timeout=5)
                conn.request("GET", "/api/state")
                self.assertEqual(conn.getresponse().status, 200)
                conn.close()

                # WS connects without token and receives Snapshot immediately
                ws = _ws_client_handshake(host, port, "/ws")
                try:
                    op, payload = _ws_read_frame(ws)
                    self.assertEqual(op, 0x1)
                    snap = json.loads(payload.decode("utf-8"))
                    self.assertEqual(snap["type"], "snapshot")

                    # Send prompt over WS
                    _ws_client_send_text(ws, json.dumps({"type": "prompt", "text": "hello ws"}))
                    self.assertEqual(agent.prompt_queue.get(timeout=2), "hello ws")

                    # Approve pending permission over WS
                    ev, box = agent.permissions.register(
                        PendingPermission(id="perm-ws-1", tool_name="write_file", summary="Write", preview="+ok")
                    )
                    _ws_client_send_text(
                        ws,
                        json.dumps({"type": "permission_response", "id": "perm-ws-1", "decision": "allow_session"}),
                    )
                    self.assertTrue(ev.wait(timeout=2))
                    self.assertEqual(box[0], "allow_session")

                    # Receive live broadcast event over WS
                    agent.emit({"type": "system_notice", "text": "ws-sync-ok"})
                    saw = False
                    deadline = time.time() + 2.0
                    while time.time() < deadline:
                        frame = _ws_read_frame(ws)
                        if not frame:
                            break
                        if "ws-sync-ok" in frame[1].decode("utf-8", errors="replace"):
                            saw = True
                            break
                    self.assertTrue(saw, "Expected ws-sync-ok event over WebSocket")
                finally:
                    ws.close()
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
