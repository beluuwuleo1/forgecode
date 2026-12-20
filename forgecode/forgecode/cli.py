"""Interactive ANSI CLI/TUI loop, headless prompt mode, and remote daemon entrypoint."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

from . import __version__
from .agent import AgentSession
from .config import AppConfig, CliOverrides
from .mcp import McpManager
from .remote import generate_token, start_remote_server


def _enable_ansi_windows() -> None:
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
        except Exception:
            pass


RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
CYAN = "\033[36m"


def _color_diff(text: str) -> str:
    out = []
    for line in text.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            out.append(f"{GREEN}{line}{RESET}")
        elif line.startswith("-") and not line.startswith("---"):
            out.append(f"{RED}{line}{RESET}")
        elif line.startswith("@@"):
            out.append(f"{CYAN}{line}{RESET}")
        else:
            out.append(line)
    return "\n".join(out)


def _prompt_permission_cli(agent: AgentSession, req: dict) -> None:
    print(f"\n{RED}{BOLD}Permission required:{RESET} {YELLOW}{req['summary']}{RESET}")
    print(_color_diff(str(req["preview"])[:2400]))
    print(f"{DIM}[y] Allow once   [a] Allow session   [n] Deny{RESET} ", end="", flush=True)
    while req["id"] in {p["id"] for p in agent.permissions.list_pending()}:
        try:
            choice = input().strip().lower()
        except (EOFError, KeyboardInterrupt):
            choice = "n"
        if choice in ("y", "yes"):
            agent.permissions.resolve(req["id"], "allow_once")
            return
        if choice in ("a", "always", "session"):
            agent.permissions.resolve(req["id"], "allow_session")
            return
        if choice in ("n", "no", "deny", ""):
            agent.permissions.resolve(req["id"], "deny")
            return
        print("Enter y, a, or n: ", end="", flush=True)


def _make_cli_listener(interactive: bool):
    def on_event(ev: dict) -> None:
        etype = ev.get("type")
        if etype == "assistant_delta":
            sys.stdout.write(ev.get("text", ""))
            sys.stdout.flush()
        elif etype == "assistant_done":
            sys.stdout.write("\n")
            sys.stdout.flush()
        elif etype == "tool_call":
            print(f"\n{YELLOW}[tool] {ev.get('name')}{RESET}", flush=True)
        elif etype == "tool_result":
            out = str(ev.get("output", ""))
            if ev.get("is_error"):
                print(f"{RED}[tool error] {ev.get('name')}: {out[:400]}{RESET}", flush=True)
            elif "--- " in out or "@@" in out:
                print(_color_diff(out[:1600]), flush=True)
        elif etype == "permission_request" and not interactive:
            print(
                f"\n{RED}[permission required]{RESET} {ev.get('tool_name')}: {ev.get('summary')} "
                f"(id={ev.get('id')}). Use --auto-approve or approve via --remote.",
                flush=True,
            )
        elif etype == "system_notice":
            print(f"{DIM}• {ev.get('text')}{RESET}", flush=True)
        elif etype == "error":
            print(f"\n{RED}ERROR: {ev.get('message')}{RESET}", flush=True)

    return on_event


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="forgecode",
        description="Clean-room, zero-dependency Python BYOK coding CLI with MCP & local remote access",
    )
    p.add_argument("--version", action="version", version=f"forgecode {__version__}")
    p.add_argument("-p", "--prompt", help="Run a single prompt non-interactively and exit")
    p.add_argument("--provider", help="Provider adapter: anthropic or openai (OpenRouter/Ollama/vLLM)")
    p.add_argument("-m", "--model", help="Model ID")
    p.add_argument("--base-url", help="Custom API base URL")
    p.add_argument("--api-key", help="API key (prefer env vars or config.toml)")
    p.add_argument("-C", "--cwd", help="Working directory override")
    p.add_argument("--auto-approve", action="store_true", help="Auto-approve mutating tool calls")
    p.add_argument("--remote", action="store_true", help="Enable local HTTP/WebSocket remote bridge")
    p.add_argument("--remote-bind", help="Remote bind address (default 127.0.0.1)")
    p.add_argument("--remote-port", type=int, help="Remote port (default 7878)")
    p.add_argument("--remote-token", help="Remote bearer token (auto-generated if omitted)")
    p.add_argument("--serve", action="store_true", help="Headless daemon mode serving remote bridge")
    sub = p.add_subparsers(dest="subcommand")
    sub.add_parser("init-config", help="Write sample ~/.config/forgecode/config.toml")
    sub.add_parser("config", help="Display resolved non-secret config")
    return p


def main(argv: list[str] | None = None) -> int:
    _enable_ansi_windows()
    args = _build_parser().parse_args(argv)
    cwd = Path(args.cwd).resolve() if args.cwd else Path.cwd()

    if args.subcommand == "init-config":
        path = AppConfig.user_config_path()
        if path.exists():
            print(f"Config already exists at {path}")
        else:
            AppConfig.write_sample_config(path)
            print(f"Wrote sample config to {path}")
        return 0

    if args.subcommand == "config":
        print(AppConfig.load(cwd).sanitized_summary())
        return 0

    overrides = CliOverrides(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        auto_approve=args.auto_approve,
        remote_enabled=args.remote or args.serve,
        remote_bind=args.remote_bind,
        remote_port=args.remote_port,
        remote_token=args.remote_token,
    )
    cfg = AppConfig.load(cwd, overrides)
    mcp = McpManager()
    mcp.connect_all(cfg.mcp_servers)
    agent = AgentSession(cfg, cwd, AppConfig.sessions_dir(), mcp=mcp)

    remote_server = None
    remote_url = None
    remote_token = None
    if cfg.remote.enabled:
        remote_token = cfg.remote.token or generate_token()
        (host, port), remote_server, _thread = start_remote_server(
            agent, cfg.remote.bind, cfg.remote.port, remote_token
        )
        remote_url = f"http://{host}:{port}"

    try:
        # Single non-interactive prompt mode
        if args.prompt:
            agent.subscribe(_make_cli_listener(interactive=False))
            agent.run_turn(args.prompt)
            return 0

        # Background worker draining remote/queued prompts
        stop_event = threading.Event()

        def worker() -> None:
            while not stop_event.is_set():
                try:
                    prompt = agent.prompt_queue.get(timeout=0.1)
                except Exception:
                    continue
                try:
                    agent.run_turn(prompt)
                except Exception as exc:
                    print(f"{RED}ERROR: {exc}{RESET}", flush=True)

        t = threading.Thread(target=worker, daemon=True)
        t.start()

        if args.serve:
            print(f"{CYAN}{BOLD}ForgeCode headless daemon listening.{RESET}")
            print(f"  URL   : {remote_url}")
            print("Press Ctrl+C to stop.")
            try:
                while True:
                    time.sleep(0.5)
            except KeyboardInterrupt:
                return 0

        # Interactive CLI loop
        print(f"{CYAN}{BOLD}ForgeCode v{__version__}{RESET}  ({cfg.provider} / {cfg.model})")
        print(f"{DIM}cwd: {cwd} | Type /help for commands, Ctrl+C to exit.{RESET}")
        if remote_url:
            print(f"{GREEN}Remote:{RESET} {remote_url}")

        pending_perms: list[dict] = []

        def on_ev(ev: dict) -> None:
            if ev.get("type") == "permission_request":
                pending_perms.append(ev)
                return
            _make_cli_listener(interactive=True)(ev)

        agent.subscribe(on_ev)

        while True:
            if pending_perms:
                req = pending_perms.pop(0)
                _prompt_permission_cli(agent, req)
                continue
            try:
                raw = input(f"\n{CYAN}forge>{RESET} ")
            except (EOFError, KeyboardInterrupt):
                print("\nBye.")
                break
            text = raw.strip()
            if not text:
                continue
            if text.startswith("/"):
                reply = agent.handle_slash_command(text)
                if reply == "__QUIT__":
                    print("Bye.")
                    break
                if reply:
                    print(reply)
                continue
            try:
                # Run turn in a worker thread so permission prompts stay responsive on stdin
                done = threading.Event()
                err_box: list[Exception] = []

                def run_one() -> None:
                    try:
                        agent.run_turn(text)
                    except Exception as exc:
                        err_box.append(exc)
                    finally:
                        done.set()

                threading.Thread(target=run_one, daemon=True).start()
                while not done.is_set():
                    if pending_perms:
                        req = pending_perms.pop(0)
                        _prompt_permission_cli(agent, req)
                    else:
                        done.wait(timeout=0.05)
                if err_box:
                    print(f"{RED}ERROR: {err_box[0]}{RESET}")
            except KeyboardInterrupt:
                agent.cancel_requested = True
                print(f"\n{DIM}Cancelling...{RESET}")
        stop_event.set()
        return 0
    finally:
        if remote_server:
            remote_server.shutdown()
        mcp.close_all()
