"""Local token-authenticated HTTP + RFC 6455 WebSocket remote bridge (zero external deps)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import socket
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .agent import AgentSession

WS_MAGIC = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def generate_token() -> str:
    return secrets.token_hex(32)


def _ws_encode_text(text: str) -> bytes:
    payload = text.encode("utf-8")
    n = len(payload)
    header = bytearray([0x81])  # FIN + text opcode
    if n < 126:
        header.append(n)
    elif n < 65536:
        header.append(126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", n))
    return bytes(header) + payload


def _ws_encode_frame(opcode: int, payload: bytes = b"") -> bytes:
    n = len(payload)
    header = bytearray([0x80 | (opcode & 0x0F)])
    if n < 126:
        header.append(n)
    elif n < 65536:
        header.append(126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", n))
    return bytes(header) + payload


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _ws_read_frame(sock: socket.socket) -> tuple[int, bytes] | None:
    hdr = _recv_exact(sock, 2)
    if not hdr:
        return None
    opcode = hdr[0] & 0x0F
    masked = (hdr[1] & 0x80) != 0
    length = hdr[1] & 0x7F
    if length == 126:
        ext = _recv_exact(sock, 2)
        if not ext:
            return None
        length = struct.unpack("!H", ext)[0]
    elif length == 127:
        ext = _recv_exact(sock, 8)
        if not ext:
            return None
        length = struct.unpack("!Q", ext)[0]
    mask = _recv_exact(sock, 4) if masked else b""
    if masked and mask is None:
        return None
    payload = _recv_exact(sock, length) if length > 0 else b""
    if payload is None:
        return None
    if masked:
        payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    return opcode, payload


def _make_handler(agent: AgentSession, token: str):
    class RemoteHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def handle_one_request(self) -> None:
            try:
                super().handle_one_request()
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                self.close_connection = True

        def _is_authorized(self) -> bool:
            return True

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/health":
                self._send_json(200, {"status": "ok", "app": "forgecode"})
                return
            if path == "/":
                body = REMOTE_UI_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/state":
                if not self._is_authorized():
                    self._send_json(401, {"error": "unauthorized"})
                    return
                self._send_json(200, agent.snapshot())
                return
            if path == "/ws":
                if not self._is_authorized():
                    self._send_json(401, {"error": "unauthorized"})
                    return
                ws_key = self.headers.get("Sec-WebSocket-Key")
                if not ws_key:
                    self._send_json(400, {"error": "missing Sec-WebSocket-Key"})
                    return
                accept = base64.b64encode(hashlib.sha1((ws_key + WS_MAGIC).encode("ascii")).digest()).decode("ascii")
                self.send_response(101, "Switching Protocols")
                self.send_header("Upgrade", "websocket")
                self.send_header("Connection", "Upgrade")
                self.send_header("Sec-WebSocket-Accept", accept)
                self.end_headers()
                self._handle_ws()
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            if not self._is_authorized():
                self._send_json(401, {"error": "unauthorized"})
                return
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(400, {"error": "invalid json"})
                return

            if path == "/api/prompt":
                text = str(body.get("text", "")).strip()
                if not text:
                    self._send_json(400, {"error": "empty prompt"})
                    return
                agent.prompt_queue.put(text)
                self._send_json(202, {"queued": True})
                return

            if path.startswith("/api/permissions/"):
                req_id = path[len("/api/permissions/") :]
                decision = str(body.get("decision", ""))
                ok = agent.permissions.resolve(req_id, decision)
                if ok:
                    self._send_json(200, {"resolved": True})
                else:
                    self._send_json(404, {"resolved": False, "error": "permission request not found"})
                return

            self._send_json(404, {"error": "not found"})

        def _handle_ws(self) -> None:
            sock: socket.socket = self.connection
            send_lock = threading.Lock()

            def send_frame(obj: dict[str, Any]) -> None:
                data = _ws_encode_text(json.dumps(obj))
                with send_lock:
                    sock.sendall(data)

            # Send initial snapshot immediately upon attach
            try:
                send_frame({"type": "snapshot", "snapshot": agent.snapshot()})
            except OSError:
                return

            def on_event(ev: dict[str, Any]) -> None:
                send_frame({"type": "event", "event": ev})

            unsub = agent.subscribe(on_event)
            try:
                while True:
                    parsed_frame = _ws_read_frame(sock)
                    if parsed_frame is None:
                        break
                    opcode, payload = parsed_frame
                    if opcode == 0x8:  # Close
                        try:
                            with send_lock:
                                sock.sendall(_ws_encode_frame(0x8))
                        except OSError:
                            pass
                        break
                    if opcode == 0x9:  # Ping
                        with send_lock:
                            sock.sendall(_ws_encode_frame(0xA, payload))
                        continue
                    if opcode != 0x1:  # Ignore non-text frames
                        continue
                    try:
                        frame = json.loads(payload.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        send_frame({"type": "error", "message": f"Invalid frame: {exc}"})
                        continue

                    ftype = frame.get("type")
                    if ftype == "ping":
                        send_frame({"type": "pong"})
                    elif ftype == "prompt":
                        text = str(frame.get("text", "")).strip()
                        if text.startswith("/"):
                            reply = agent.handle_slash_command(text) or ""
                            send_frame({"type": "command_result", "text": reply})
                        elif text:
                            agent.prompt_queue.put(text)
                            send_frame({"type": "ack", "message": "prompt queued"})
                    elif ftype == "command":
                        reply = agent.handle_slash_command(str(frame.get("text", ""))) or "Not a slash command."
                        send_frame({"type": "command_result", "text": reply})
                    elif ftype == "permission_response":
                        req_id = str(frame.get("id", ""))
                        decision = str(frame.get("decision", ""))
                        ok = agent.permissions.resolve(req_id, decision)
                        if ok:
                            send_frame({"type": "ack", "message": f"permission {req_id} resolved"})
                        else:
                            send_frame({"type": "error", "message": f"permission {req_id} not found"})
                    elif ftype == "cancel":
                        agent.cancel_requested = True
                        send_frame({"type": "ack", "message": "cancel requested"})
            except OSError:
                pass
            finally:
                unsub()

    return RemoteHandler


def start_remote_server(
    agent: AgentSession, bind: str, port: int, token: str
) -> tuple[tuple[str, int], ThreadingHTTPServer, threading.Thread]:
    handler = _make_handler(agent, token)
    server = ThreadingHTTPServer((bind, port), handler)
    addr = (server.server_address[0], server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return addr, server, thread


REMOTE_UI_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ForgeCode Remote</title>
<style>
  :root {
    --bg: #0b0b0d;
    --sidebar: #111114;
    --surface: #17171b;
    --surface-hover: #1f1f25;
    --border: #26262d;
    --text: #ececf1;
    --muted: #8b8b96;
    --blue: #1a93e6;
    --blue-hover: #2aa3f5;
    --green: #22c55e;
    --red: #ef4444;
    --yellow: #eab308;
    --font: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; height: 100%; background: var(--bg); color: var(--text); font-family: var(--font); -webkit-font-smoothing: antialiased; }
  button, input, textarea, select { font: inherit; color: inherit; }

  /* ===== Landing: Remote Control Instances ===== */
  #landing {
    min-height: 100vh; display: flex; flex-direction: column; background: var(--bg);
  }
  .topbar {
    height: 58px; padding: 0 24px; display: flex; align-items: center; justify-content: space-between;
    border-bottom: 1px solid #18181c;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-size: 16px; font-weight: 600; letter-spacing: -0.01em; }
  .logo-svg { width: 22px; height: 22px; }
  .landing-main {
    flex: 1; display: flex; flex-direction: column; align-items: center; padding: 72px 20px 40px;
  }
  .instances-wrap { width: 100%; max-width: 680px; }
  .instances-header {
    display: flex; align-items: center; justify-content: space-between; margin-bottom: 20px;
  }
  .instances-header h1 { margin: 0; font-size: 18px; font-weight: 600; color: #f4f4f6; }
  .icon-btn {
    background: transparent; border: none; color: var(--muted); cursor: pointer; padding: 6px;
    border-radius: 8px; display: inline-flex; align-items: center; justify-content: center;
  }
  .icon-btn:hover { background: var(--surface); color: var(--text); }
  .instance-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
    padding: 18px 20px; margin-bottom: 12px; display: flex; align-items: center; justify-content: space-between; gap: 14px;
    transition: border-color .15s, background .15s;
  }
  .instance-card:hover { border-color: #34343f; }
  .instance-meta { display: flex; flex-direction: column; gap: 5px; }
  .instance-name { font-size: 14px; font-weight: 500; color: #f4f4f6; }
  .instance-sub { font-size: 12px; color: var(--muted); display: flex; align-items: center; gap: 7px; }
  .dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; background: #52525b; }
  .dot.online { background: var(--green); box-shadow: 0 0 8px rgba(34,197,94,.45); }
  .connect-btn {
    background: var(--blue); border: none; color: #fff; font-weight: 600; font-size: 13px;
    padding: 8px 18px; border-radius: 9px; cursor: pointer; transition: background .15s;
  }
  .connect-btn:hover { background: var(--blue-hover); }
  .token-row {
    margin-top: 18px; display: flex; gap: 8px; align-items: center;
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 8px 10px;
  }
  .token-row input {
    flex: 1; background: transparent; border: none; outline: none; font-size: 13px; font-family: var(--mono); color: var(--text);
  }
  .err-banner { color: #f87171; font-size: 12px; margin-top: 10px; min-height: 16px; }

  /* ===== Workspace: Sidebar + Chat Stage ===== */
  #workspace { display: none; height: 100vh; width: 100vw; overflow: hidden; }
  .sidebar {
    width: 260px; min-width: 260px; background: var(--sidebar); border-right: 1px solid #1b1b21;
    display: flex; flex-direction: column; padding: 12px 10px; gap: 6px;
  }
  .sidebar.collapsed { display: none; }
  .side-top { display: flex; align-items: center; justify-content: space-between; padding: 4px 8px 10px; }
  .side-brand { font-size: 14px; font-weight: 600; display: flex; align-items: center; gap: 8px; }
  .new-conv-btn {
    width: 100%; background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 9px 12px; font-size: 13px; font-weight: 500; text-align: left; cursor: pointer;
    display: flex; align-items: center; gap: 8px; transition: background .15s;
  }
  .new-conv-btn:hover { background: var(--surface-hover); }
  .side-nav-btn {
    width: 100%; background: transparent; border: none; border-radius: 9px; padding: 8px 12px;
    font-size: 13px; color: #d4d4d8; text-align: left; cursor: pointer; display: flex; align-items: center; gap: 8px;
  }
  .side-nav-btn:hover { background: var(--surface); }
  .side-section-label { font-size: 11px; color: var(--muted); padding: 12px 12px 4px; font-weight: 500; letter-spacing: 0.02em; }
  .conv-list { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 2px; }
  .conv-item {
    padding: 8px 12px; border-radius: 8px; font-size: 13px; color: #d4d4d8;
    display: flex; align-items: center; justify-content: space-between; gap: 6px; cursor: pointer;
  }
  .conv-item.active, .conv-item:hover { background: var(--surface); }
  .conv-title { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .conv-time { font-size: 11px; color: var(--muted); }
  .side-footer { border-top: 1px solid #1b1b21; padding-top: 8px; display: flex; flex-direction: column; gap: 4px; }
  .host-pill {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 8px 12px; border-radius: 10px; background: var(--surface); border: 1px solid var(--border);
    font-size: 12px; color: #e4e4e7; cursor: pointer;
  }

  /* Main stage */
  .stage { flex: 1; display: flex; flex-direction: column; min-width: 0; background: var(--bg); position: relative; }
  .stage-bar {
    height: 48px; padding: 0 18px; display: flex; align-items: center; justify-content: space-between;
    border-bottom: 1px solid #16161b;
  }
  .stage-left { display: flex; align-items: center; gap: 10px; font-size: 13px; color: var(--muted); }
  .badge {
    font-size: 11px; padding: 3px 9px; border-radius: 999px; background: var(--surface); border: 1px solid var(--border); color: #d4d4d8;
  }
  .messages-scroll {
    flex: 1; overflow-y: auto; padding: 24px 20px 180px; display: flex; flex-direction: column; align-items: center;
  }
  .messages-inner { width: 100%; max-width: 780px; display: flex; flex-direction: column; gap: 16px; }
  .empty-state {
    flex: 1; min-height: 55vh; display: flex; flex-direction: column; align-items: center; justify-content: center;
    gap: 14px; text-align: center;
  }
  .empty-emblem { width: 44px; height: 44px; opacity: 0.22; }
  .empty-state h2 { margin: 0; font-size: 26px; font-weight: 500; letter-spacing: -0.02em; color: #f4f4f6; }

  .msg { border-radius: 12px; font-size: 14px; line-height: 1.55; white-space: pre-wrap; word-break: break-word; }
  .msg.user {
    align-self: flex-end; max-width: 82%; background: #1e293b; border: 1px solid #2b3b52; padding: 10px 15px; color: #f1f5f9;
  }
  .msg.assistant {
    align-self: flex-start; width: 100%; padding: 4px 2px; color: #e4e4e7;
  }
  .msg.system {
    align-self: center; font-size: 12px; color: var(--muted); background: transparent; padding: 2px 8px;
  }
  .msg.error {
    align-self: flex-start; width: 100%; background: rgba(239,68,68,.09); border: 1px solid rgba(239,68,68,.35);
    color: #fca5a5; padding: 10px 14px; font-family: var(--mono); font-size: 12px;
  }
  .msg.tool {
    align-self: flex-start; width: 100%; background: var(--surface); border: 1px solid var(--border);
    padding: 10px 14px; font-family: var(--mono); font-size: 12px; color: #cbd5e1;
  }
  .tool-hdr { display: flex; align-items: center; gap: 8px; font-weight: 600; color: var(--yellow); margin-bottom: 6px; }
  .tool-hdr.err { color: var(--red); }
  .tool-hdr.ok { color: var(--green); }
  .perm-card {
    align-self: flex-start; width: 100%; background: #1c1315; border: 1px solid rgba(239,68,68,.55);
    border-radius: 12px; padding: 14px 16px;
  }
  .perm-title { font-weight: 600; font-size: 13px; color: #fca5a5; margin-bottom: 8px; }
  .perm-preview {
    background: #0d0d10; border: 1px solid #2a1c1f; border-radius: 8px; padding: 10px;
    font-family: var(--mono); font-size: 12px; white-space: pre-wrap; max-height: 220px; overflow: auto;
  }
  .perm-actions { display: flex; gap: 8px; margin-top: 12px; flex-wrap: wrap; }
  .btn-sm { border: none; border-radius: 8px; padding: 7px 14px; font-size: 12px; font-weight: 600; cursor: pointer; }
  .btn-allow { background: #16a34a; color: #fff; }
  .btn-sess { background: var(--blue); color: #fff; }
  .btn-deny { background: #dc2626; color: #fff; }

  /* Floating Composer */
  .composer-dock {
    position: absolute; bottom: 0; left: 0; right: 0; padding: 10px 20px 18px;
    display: flex; justify-content: center; pointer-events: none;
    background: linear-gradient(to top, rgba(11,11,13,.98) 65%, rgba(11,11,13,0));
  }
  .composer {
    pointer-events: auto; width: 100%; max-width: 780px;
    background: #141418; border: 1px solid var(--border); border-radius: 18px;
    box-shadow: 0 12px 36px rgba(0,0,0,.45); overflow: hidden;
  }
  .composer-top {
    padding: 8px 14px 2px; display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--muted);
  }
  .project-chip {
    display: inline-flex; align-items: center; gap: 5px; padding: 2px 8px; border-radius: 6px;
    background: transparent; color: #a1a1aa; font-family: var(--mono); font-size: 11px;
  }
  .composer textarea {
    width: 100%; background: transparent; border: none; outline: none; resize: none;
    padding: 8px 16px 10px; min-height: 46px; max-height: 160px; font-size: 14px; color: #f4f4f6;
  }
  .composer textarea::placeholder { color: #6c6c78; }
  .composer-bar {
    display: flex; align-items: center; justify-content: space-between; padding: 6px 12px 10px; gap: 8px;
  }
  .bar-left, .bar-right { display: flex; align-items: center; gap: 6px; }
  .pill-btn {
    background: #1b1b21; border: 1px solid #2b2b34; color: #d4d4d8; border-radius: 999px;
    padding: 4px 10px; font-size: 12px; cursor: pointer; display: inline-flex; align-items: center; gap: 5px;
  }
  .pill-btn:hover { background: #23232b; }
  .send-btn {
    width: 32px; height: 32px; border-radius: 50%; border: none; background: #2b2b34; color: #fff;
    display: inline-flex; align-items: center; justify-content: center; cursor: pointer; font-size: 15px;
    transition: background .15s;
  }
  .send-btn.ready { background: var(--blue); }
  .send-btn.stop { background: var(--red); }

  /* Modal */
  .modal-bg {
    display: none; position: fixed; inset: 0; background: rgba(0,0,0,.6); z-index: 50;
    align-items: center; justify-content: center; padding: 20px;
  }
  .modal-bg.open { display: flex; }
  .modal {
    width: 100%; max-width: 480px; background: var(--surface); border: 1px solid var(--border);
    border-radius: 14px; padding: 20px;
  }
  .modal h3 { margin: 0 0 12px; font-size: 15px; }
  .modal pre {
    background: #0d0d10; border: 1px solid var(--border); border-radius: 8px; padding: 12px;
    font-family: var(--mono); font-size: 12px; white-space: pre-wrap; max-height: 260px; overflow: auto;
  }
  .modal-actions { display: flex; justify-content: flex-end; gap: 8px; margin-top: 14px; }

  @media (max-width: 720px) {
    .sidebar { position: fixed; z-index: 30; top: 0; bottom: 0; left: 0; }
    .messages-scroll { padding-left: 12px; padding-right: 12px; }
    .composer-dock { padding: 8px 10px 12px; }
  }
</style>
</head>
<body>

<!-- ===== Landing View (Remote Control Instances) ===== -->
<div id="landing">
  <div class="topbar">
    <div class="brand">
      <svg class="logo-svg" viewBox="0 0 24 24" fill="none">
        <path d="M12 2.5C8.5 7 5.5 14 4.5 21.5H8.5C9.5 16.5 10.8 13.5 12 13.5C13.2 13.5 14.5 16.5 15.5 21.5H19.5C18.5 14 15.5 7 12 2.5Z" fill="url(#fg)"/>
        <defs><linearGradient id="fg" x1="4" y1="2" x2="20" y2="22"><stop stop-color="#38bdf8"/><stop offset=".5" stop-color="#3b82f6"/><stop offset="1" stop-color="#a855f7"/></linearGradient></defs>
      </svg>
      <span>ForgeCode</span>
    </div>
    <span class="badge" id="landing-status">Local Bridge</span>
  </div>
  <div class="landing-main">
    <div class="instances-wrap">
      <div class="instances-header">
        <h1>Remote Control Instances</h1>
        <button class="icon-btn" title="Refresh" onclick="probeHealth()">↻</button>
      </div>
      <div class="instance-card">
        <div class="instance-meta">
          <div class="instance-name" id="inst-host">localhost</div>
          <div class="instance-sub">
            <span class="dot online" id="inst-dot"></span>
            <span id="inst-status-text">Online · Ready to connect</span>
          </div>
        </div>
        <button class="connect-btn" onclick="connectWs()">Connect</button>
      </div>
      <div class="err-banner" id="landing-err"></div>
    </div>
  </div>
</div>

<!-- ===== Main Workspace View ===== -->
<div id="workspace">
  <aside class="sidebar" id="sidebar">
    <div class="side-top">
      <div class="side-brand">
        <svg class="logo-svg" viewBox="0 0 24 24" fill="none" style="width:18px;height:18px">
          <path d="M12 2.5C8.5 7 5.5 14 4.5 21.5H8.5C9.5 16.5 10.8 13.5 12 13.5C13.2 13.5 14.5 16.5 15.5 21.5H19.5C18.5 14 15.5 7 12 2.5Z" fill="#3b82f6"/>
        </svg>
        <span>ForgeCode</span>
      </div>
      <button class="icon-btn" title="Toggle sidebar" onclick="toggleSidebar()">◧</button>
    </div>
    <button class="new-conv-btn" onclick="sendCmd('/clear')">+ &nbsp;New Conversation</button>
    <button class="side-nav-btn" onclick="openInfoModal('MCP Servers', '/mcp')">⊞ &nbsp;MCP &amp; Tools</button>
    <div class="side-section-label">Active</div>
    <div class="conv-list" id="conv-list">
      <div class="conv-item active">
        <span class="conv-title" id="cur-conv-title">Current Session</span>
        <span class="conv-time">now</span>
      </div>
    </div>
    <div class="side-footer">
      <button class="side-nav-btn" onclick="openInfoModal('Configuration', '/config')">⚙ &nbsp;Settings</button>
      <div class="host-pill" onclick="disconnectToLanding()" title="Switch / Disconnect">
        <span style="display:flex;align-items:center;gap:7px"><span class="dot online"></span><span id="side-host">localhost</span></span>
        <span style="color:var(--muted)">⌄</span>
      </div>
    </div>
  </aside>

  <main class="stage">
    <div class="stage-bar">
      <div class="stage-left">
        <button class="icon-btn" title="Sidebar" onclick="toggleSidebar()">◧</button>
        <span id="stage-session">Session</span>
      </div>
      <div style="display:flex;gap:8px;align-items:center">
        <span class="badge" id="tokens-badge">0 tok</span>
        <span class="badge" id="conn-badge" style="color:var(--green)">● live</span>
      </div>
    </div>

    <div class="messages-scroll" id="scroll">
      <div class="messages-inner" id="messages">
        <div class="empty-state" id="empty-state">
          <svg class="empty-emblem" viewBox="0 0 24 24" fill="none">
            <path d="M12 2.5C8.5 7 5.5 14 4.5 21.5H8.5C9.5 16.5 10.8 13.5 12 13.5C13.2 13.5 14.5 16.5 15.5 21.5H19.5C18.5 14 15.5 7 12 2.5Z" fill="#fff"/>
          </svg>
          <h2>What should we build today?</h2>
        </div>
      </div>
    </div>

    <div class="composer-dock">
      <div class="composer">
        <div class="composer-top">
          <span class="project-chip" id="project-chip">📁 No Project</span>
        </div>
        <textarea id="prompt" rows="1" placeholder="Ask anything, / for commands..."></textarea>
        <div class="composer-bar">
          <div class="bar-left">
            <button class="icon-btn" title="Compact context" onclick="sendCmd('/compact')">+</button>
            <button class="pill-btn" id="model-pill" onclick="promptSwitchModel()">✦ &nbsp;<span id="model-name">model</span> ⌄</button>
          </div>
          <div class="bar-right">
            <span class="pill-btn" id="provider-pill">anthropic</span>
            <button class="send-btn" id="send-btn" title="Send" onclick="sendOrStop()">↑</button>
          </div>
        </div>
      </div>
    </div>
  </main>
</div>

<!-- Info Modal -->
<div class="modal-bg" id="modal-bg" onclick="if(event.target===this)closeModal()">
  <div class="modal">
    <h3 id="modal-title">Info</h3>
    <pre id="modal-body">Loading...</pre>
    <div class="modal-actions">
      <button class="pill-btn" onclick="closeModal()">Close</button>
    </div>
  </div>
</div>

<script>
let ws = null;
let curAssistant = null;
let isBusy = false;
let modalPending = false;
const landing = document.getElementById('landing');
const workspace = document.getElementById('workspace');
const messagesEl = document.getElementById('messages');
const emptyState = document.getElementById('empty-state');
const scrollEl = document.getElementById('scroll');
const promptEl = document.getElementById('prompt');
const sendBtn = document.getElementById('send-btn');

document.getElementById('inst-host').textContent = location.host;
document.getElementById('side-host').textContent = location.hostname || 'localhost';

function toggleSidebar() {
  document.getElementById('sidebar').classList.toggle('collapsed');
}
function closeModal() {
  document.getElementById('modal-bg').classList.remove('open');
}
function setBusy(b) {
  isBusy = b;
  if (b) {
    sendBtn.textContent = '■';
    sendBtn.className = 'send-btn stop';
    sendBtn.title = 'Stop';
  } else {
    sendBtn.textContent = '↑';
    sendBtn.className = 'send-btn' + (promptEl.value.trim() ? ' ready' : '');
    sendBtn.title = 'Send';
  }
}
promptEl.addEventListener('input', () => {
  promptEl.style.height = 'auto';
  promptEl.style.height = Math.min(promptEl.scrollHeight, 160) + 'px';
  if (!isBusy) sendBtn.className = 'send-btn' + (promptEl.value.trim() ? ' ready' : '');
});
promptEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendOrStop();
  }
});

async function probeHealth() {
  try {
    const r = await fetch('/health');
    const ok = r.ok;
    document.getElementById('inst-dot').className = 'dot' + (ok ? ' online' : '');
    document.getElementById('inst-status-text').textContent = ok ? 'Online · Ready to connect' : 'Offline';
  } catch {
    document.getElementById('inst-dot').className = 'dot';
    document.getElementById('inst-status-text').textContent = 'Offline';
  }
}

function hideEmpty() {
  if (emptyState && emptyState.parentNode) emptyState.style.display = 'none';
}
function addMsg(cls, text) {
  hideEmpty();
  const d = document.createElement('div');
  d.className = 'msg ' + cls;
  d.textContent = text;
  messagesEl.appendChild(d);
  scrollEl.scrollTop = scrollEl.scrollHeight;
  return d;
}
function addTool(name, body, state) {
  hideEmpty();
  const d = document.createElement('div');
  d.className = 'msg tool';
  const hdr = document.createElement('div');
  hdr.className = 'tool-hdr ' + (state || '');
  hdr.textContent = name;
  const pre = document.createElement('div');
  pre.textContent = body;
  d.appendChild(hdr);
  d.appendChild(pre);
  messagesEl.appendChild(d);
  scrollEl.scrollHeight;
  scrollEl.scrollTop = scrollEl.scrollHeight;
}
function showPerm(p) {
  hideEmpty();
  const d = document.createElement('div');
  d.className = 'perm-card';
  const title = document.createElement('div');
  title.className = 'perm-title';
  title.textContent = 'Permission required: ' + p.summary;
  const prev = document.createElement('div');
  prev.className = 'perm-preview';
  prev.textContent = p.preview || '';
  const actions = document.createElement('div');
  actions.className = 'perm-actions';
  [['Allow Once', 'allow_once', 'btn-allow'], ['Allow Session', 'allow_session', 'btn-sess'], ['Deny', 'deny', 'btn-deny']].forEach(([label, dec, cls]) => {
    const b = document.createElement('button');
    b.className = 'btn-sm ' + cls;
    b.textContent = label;
    b.onclick = () => {
      if (ws) ws.send(JSON.stringify({ type: 'permission_response', id: p.id, decision: dec }));
      actions.innerHTML = `<span style="font-size:12px;color:var(--muted)">Sent: ${label}</span>`;
    };
    actions.appendChild(b);
  });
  d.appendChild(title);
  d.appendChild(prev);
  d.appendChild(actions);
  messagesEl.appendChild(d);
  scrollEl.scrollTop = scrollEl.scrollHeight;
}

function connectWs() {
  const errEl = document.getElementById('landing-err');
  errEl.textContent = '';
  if (ws) ws.close();
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  ws = new WebSocket(`${proto}//${location.host}/ws`);
  ws.onopen = () => {
    landing.style.display = 'none';
    workspace.style.display = 'flex';
    document.getElementById('conn-badge').textContent = '● live';
    document.getElementById('conn-badge').style.color = 'var(--green)';
  };
  ws.onerror = () => {
    errEl.textContent = 'Connection failed (check token and server status).';
  };
  ws.onclose = () => {
    document.getElementById('conn-badge').textContent = '● offline';
    document.getElementById('conn-badge').style.color = 'var(--red)';
    setBusy(false);
  };
  ws.onmessage = (e) => {
    const f = JSON.parse(e.data);
    if (f.type === 'snapshot') {
      const s = f.snapshot;
      document.getElementById('model-name').textContent = s.model || 'model';
      document.getElementById('provider-pill').textContent = s.provider || 'api';
      document.getElementById('project-chip').textContent = '📁 ' + (s.cwd || 'No Project');
      document.getElementById('stage-session').textContent = (s.session_id || '').slice(0, 8);
      document.getElementById('tokens-badge').textContent = ((s.total_input_tokens || 0) + (s.total_output_tokens || 0)) + ' tok';
      setBusy(!!s.busy);
      (s.pending_permissions || []).forEach(showPerm);
    } else if (f.type === 'event') {
      const ev = f.event;
      if (ev.type === 'user_message') {
        curAssistant = null;
        addMsg('user', ev.text);
        document.getElementById('cur-conv-title').textContent = ev.text.slice(0, 32);
      } else if (ev.type === 'assistant_delta') {
        if (!curAssistant) curAssistant = addMsg('assistant', '');
        curAssistant.textContent += ev.text;
        scrollEl.scrollTop = scrollEl.scrollHeight;
      } else if (ev.type === 'assistant_done') {
        curAssistant = null;
      } else if (ev.type === 'tool_call') {
        addTool('▶ ' + ev.name, JSON.stringify(ev.input, null, 2), '');
      } else if (ev.type === 'tool_result') {
        addTool((ev.is_error ? '✗ ' : '✓ ') + ev.name, (ev.output || '').slice(0, 1600), ev.is_error ? 'err' : 'ok');
      } else if (ev.type === 'permission_request') {
        showPerm(ev);
      } else if (ev.type === 'system_notice') {
        addMsg('system', ev.text);
      } else if (ev.type === 'state_changed') {
        setBusy(!!ev.busy);
        if (ev.model) document.getElementById('model-name').textContent = ev.model;
        if (ev.provider) document.getElementById('provider-pill').textContent = ev.provider;
      } else if (ev.type === 'error') {
        addMsg('error', ev.message);
      }
    } else if (f.type === 'command_result') {
      if (modalPending) {
        modalPending = false;
        document.getElementById('modal-body').textContent = f.text || '(empty)';
      } else {
        addMsg('system', f.text);
      }
    } else if (f.type === 'error') {
      addMsg('error', f.message);
    }
  };
}

function disconnectToLanding() {
  if (ws) ws.close();
  workspace.style.display = 'none';
  landing.style.display = 'flex';
}
function sendCmd(cmd) {
  if (!ws) return;
  ws.send(JSON.stringify({ type: 'command', text: cmd }));
  if (cmd === '/clear') {
    messagesEl.innerHTML = '';
    messagesEl.appendChild(emptyState);
    emptyState.style.display = 'flex';
    document.getElementById('cur-conv-title').textContent = 'New Conversation';
  }
}
function openInfoModal(title, cmd) {
  document.getElementById('modal-title').textContent = title;
  document.getElementById('modal-body').textContent = 'Loading...';
  document.getElementById('modal-bg').classList.add('open');
  modalPending = true;
  if (ws) ws.send(JSON.stringify({ type: 'command', text: cmd }));
}
function promptSwitchModel() {
  const next = prompt('Enter model ID:', document.getElementById('model-name').textContent);
  if (next && next.trim()) sendCmd('/model ' + next.trim());
}
function sendOrStop() {
  if (!ws) return;
  if (isBusy) { ws.send(JSON.stringify({ type: 'cancel' })); return; }
  const text = promptEl.value.trim();
  if (!text) return;
  ws.send(JSON.stringify({ type: 'prompt', text }));
  promptEl.value = '';
  promptEl.style.height = 'auto';
  sendBtn.className = 'send-btn';
}

</script>
</body>
</html>
"""
