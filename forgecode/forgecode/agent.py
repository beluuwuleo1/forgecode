"""Core agentic turn loop, slash commands, permission broker, event bus, and sub-agents."""

from __future__ import annotations

import queue
import threading
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from .config import AppConfig, normalize_provider
from .context import ContextManager
from .hooks import HookRunner
from .mcp import McpManager
from .provider import BaseProvider, build_provider
from .tools import (
    READ_ONLY_TOOLS,
    PermissionGate,
    ToolOutput,
    builtin_tool_definitions,
    execute_builtin_tool,
)


@dataclass
class PendingPermission:
    id: str
    tool_name: str
    summary: str
    preview: str


class PermissionBroker:
    """Thread-safe race-free approval coordinator (first responder wins: TUI or Remote)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._waiters: dict[str, tuple[threading.Event, list[str]]] = {}
        self._pending: dict[str, PendingPermission] = {}

    def register(self, info: PendingPermission) -> tuple[threading.Event, list[str]]:
        ev = threading.Event()
        box: list[str] = []
        with self._lock:
            self._pending[info.id] = info
            self._waiters[info.id] = (ev, box)
        return ev, box

    def resolve(self, req_id: str, decision: str) -> bool:
        if decision not in ("allow_once", "allow_session", "deny"):
            return False
        with self._lock:
            self._pending.pop(req_id, None)
            waiter = self._waiters.pop(req_id, None)
        if not waiter:
            return False
        ev, box = waiter
        box.append(decision)
        ev.set()
        return True

    def list_pending(self) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(p) for p in self._pending.values()]


class AgentSession:
    def __init__(
        self,
        config: AppConfig,
        cwd: Path,
        sessions_dir: Path,
        mcp: McpManager | None = None,
        provider_override: BaseProvider | None = None,
    ) -> None:
        self.config = config
        self.cwd = cwd
        self.context = ContextManager(cwd, sessions_dir)
        self.mcp = mcp or McpManager()
        self.gate = PermissionGate(config.auto_approve, config.permissions)
        self.hooks = HookRunner(config.hooks)
        self.permissions = PermissionBroker()
        self.provider_override = provider_override
        self.prompt_queue: "queue.Queue[str]" = queue.Queue()
        self.busy = False
        self.cancel_requested = False

        self._sub_lock = threading.Lock()
        self._subscribers: list[Callable[[dict[str, Any]], None]] = []

    def subscribe(self, fn: Callable[[dict[str, Any]], None]) -> Callable[[], None]:
        with self._sub_lock:
            self._subscribers.append(fn)

        def unsubscribe() -> None:
            with self._sub_lock:
                if fn in self._subscribers:
                    self._subscribers.remove(fn)

        return unsubscribe

    def emit(self, event: dict[str, Any]) -> None:
        with self._sub_lock:
            subs = list(self._subscribers)
        for fn in subs:
            try:
                fn(event)
            except Exception:
                pass

    def snapshot(self) -> dict[str, Any]:
        return {
            "session_id": self.context.session_id,
            "model": self.config.model,
            "provider": self.config.provider,
            "base_url": self.config.effective_base_url(),
            "cwd": str(self.cwd),
            "busy": self.busy,
            "total_input_tokens": self.context.total_input_tokens,
            "total_output_tokens": self.context.total_output_tokens,
            "estimated_tokens": self.context.estimated_tokens(),
            "messages": list(self.context.messages),
            "pending_permissions": self.permissions.list_pending(),
            "mcp_status": self.mcp.status_report(),
        }

    def active_provider(self) -> BaseProvider:
        if self.provider_override is not None:
            return self.provider_override
        return build_provider(self.config)

    def handle_slash_command(self, raw: str) -> str | None:
        trimmed = raw.strip()
        if not trimmed.startswith("/"):
            return None
        parts = trimmed.split(None, 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "/help":
            return (
                "Commands:\n"
                "  /help                 Show this help\n"
                "  /clear                Clear conversation and start a new session\n"
                "  /compact [focus]      Compact older turns into a summary\n"
                "  /model [id]           Show or switch active model ID\n"
                "  /provider [name]      Show or switch provider (anthropic | openai)\n"
                "  /config               Display active configuration (API keys masked)\n"
                "  /mcp                  Show connected MCP servers and tools\n"
                "  /permissions [reset]  Show or clear session permission allows\n"
                "  /remote               Show remote bridge status\n"
                "  /quit | /exit         Exit ForgeCode"
            )
        if cmd == "/clear":
            self.context.clear()
            self.emit({"type": "system_notice", "text": f"Cleared session. New ID: {self.context.session_id}"})
            return f"Conversation cleared. New session: {self.context.session_id}"
        if cmd == "/compact":
            removed = self.compact_context(focus=arg or None, keep_recent=6)
            return "Nothing to compact yet." if removed == 0 else f"Compacted {removed} earlier message(s)."
        if cmd == "/model":
            if not arg:
                return f"Active model: {self.config.model} ({self.config.provider})"
            self.config.model = arg
            self.emit({"type": "state_changed", "busy": self.busy, "model": self.config.model, "provider": self.config.provider})
            return f"Switched model to: {self.config.model}"
        if cmd == "/provider":
            if not arg:
                return f"Active provider: {self.config.provider} ({self.config.effective_base_url()})"
            try:
                self.config.provider = normalize_provider(arg)
            except ValueError as exc:
                return str(exc)
            self.emit({"type": "state_changed", "busy": self.busy, "model": self.config.model, "provider": self.config.provider})
            return f"Switched provider to: {self.config.provider}"
        if cmd == "/config":
            return self.config.sanitized_summary()
        if cmd == "/mcp":
            return self.mcp.status_report()
        if cmd == "/permissions":
            if arg.lower() == "reset":
                self.gate.reset_session()
                return "Cleared all session-level allow rules."
            rules = self.gate.session_rules()
            return f"Session-allowed tools: {', '.join(rules)}" if rules else "No session-level allow rules set."
        if cmd == "/remote":
            if self.config.remote.enabled:
                return f"Remote bridge: http://{self.config.remote.bind}:{self.config.remote.port} (auth required)"
            return "Remote bridge disabled. Start with --remote or set [remote] enabled = true."
        if cmd in ("/quit", "/exit"):
            return "__QUIT__"
        return f"Unknown command '{cmd}'. Type /help for options."

    def compact_context(self, focus: str | None = None, keep_recent: int = 6) -> int:
        if len(self.context.messages) <= keep_recent:
            return 0
        fallback = self.context.build_deterministic_summary(keep_recent)
        summary = fallback
        try:
            provider = self.active_provider()
            prompt = (
                "Summarize the following earlier conversation turns concisely so work can continue.\n\n"
                + fallback
            )
            if focus:
                prompt += f"\n\nFocus: {focus}"
            turn = provider.stream_chat(
                model=self.config.model,
                system="You summarize software engineering sessions accurately and concisely.",
                messages=[{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                tools=[],
                max_tokens=1024,
                temperature=0.0,
            )
            txt = "\n".join(b["text"] for b in turn.content if b.get("type") == "text").strip()
            if txt:
                summary = txt
        except Exception:
            summary = fallback
        removed = self.context.compact_with_summary(summary, keep_recent)
        if removed:
            self.emit({"type": "system_notice", "text": f"Compacted {removed} earlier message(s)."})
        return removed

    def run_turn(self, user_prompt: str) -> str:
        hook_res = self.hooks.run("UserPromptSubmit", None, {"prompt": user_prompt})
        if hook_res.blocked:
            msg = hook_res.message or "Prompt blocked by hook."
            self.emit({"type": "error", "message": msg})
            return msg

        self.cancel_requested = False
        self.busy = True
        self.emit({"type": "state_changed", "busy": True, "model": self.config.model, "provider": self.config.provider})
        try:
            return self._run_turn_inner(user_prompt)
        finally:
            self.busy = False
            self.emit({"type": "state_changed", "busy": False, "model": self.config.model, "provider": self.config.provider})
            self.emit({"type": "turn_complete"})
            self.hooks.run("Stop", None, {"prompt": user_prompt})

    def _run_turn_inner(self, user_prompt: str) -> str:
        provider = self.active_provider()
        self.emit({"type": "user_message", "text": user_prompt})

        if self.context.needs_compaction(self.config.max_context_tokens, self.config.compaction_threshold_ratio):
            self.compact_context(keep_recent=6)

        self.context.push_message({"role": "user", "content": [{"type": "text", "text": user_prompt}]})
        last_text = ""

        for _step in range(25):
            if self.cancel_requested:
                self.emit({"type": "system_notice", "text": "Turn cancelled."})
                break

            system = self.context.build_system_prompt(self.config.system_prompt)
            tools = builtin_tool_definitions(include_subagent=True) + self.mcp.tool_definitions()

            try:
                turn = provider.stream_chat(
                    model=self.config.model,
                    system=system,
                    messages=self.context.messages,
                    tools=tools,
                    max_tokens=self.config.max_tokens,
                    temperature=self.config.temperature,
                    on_text_delta=lambda t: self.emit({"type": "assistant_delta", "text": t}),
                    on_thinking_delta=lambda t: self.emit({"type": "thinking_delta", "text": t}),
                )
            except Exception as exc:
                self.emit({"type": "error", "message": str(exc)})
                raise

            assistant_text = "\n".join(b["text"] for b in turn.content if b.get("type") == "text")
            if assistant_text:
                last_text = assistant_text
            self.context.total_input_tokens += turn.input_tokens
            self.context.total_output_tokens += turn.output_tokens
            self.context.push_message({"role": "assistant", "content": turn.content})
            self.emit(
                {
                    "type": "assistant_done",
                    "text": assistant_text,
                    "input_tokens": turn.input_tokens,
                    "output_tokens": turn.output_tokens,
                }
            )

            tool_uses = [b for b in turn.content if b.get("type") == "tool_use"]
            if not tool_uses:
                break

            result_blocks: list[dict[str, Any]] = []
            for tu in tool_uses:
                tid = tu["id"]
                name = tu["name"]
                tinput = tu.get("input") or {}
                if self.cancel_requested:
                    result_blocks.append({"type": "tool_result", "tool_use_id": tid, "content": "Cancelled.", "is_error": True})
                    continue
                self.emit({"type": "tool_call", "id": tid, "name": name, "input": tinput})
                out = self._execute_with_guards(provider, name, tinput)
                self.emit(
                    {
                        "type": "tool_result",
                        "id": tid,
                        "name": name,
                        "output": out.content,
                        "is_error": out.is_error,
                    }
                )
                result_blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tid,
                        "content": out.content,
                        "is_error": out.is_error,
                    }
                )

            self.context.push_message({"role": "user", "content": result_blocks})

        return last_text

    def _execute_with_guards(self, provider: BaseProvider, name: str, tool_input: dict[str, Any]) -> ToolOutput:
        pre = self.hooks.run("PreToolUse", name, {"tool_name": name, "input": tool_input})
        if pre.blocked:
            return ToolOutput(content=pre.message or f"Blocked by PreToolUse hook: {name}", is_error=True)

        check = self.gate.check(self.cwd, name, tool_input)
        if check.decision == "deny":
            return ToolOutput(content=check.reason, is_error=True)
        if check.decision == "ask":
            req_id = str(uuid.uuid4())
            info = PendingPermission(id=req_id, tool_name=name, summary=check.summary, preview=check.preview)
            ev, box = self.permissions.register(info)
            self.emit(
                {
                    "type": "permission_request",
                    "id": req_id,
                    "tool_name": name,
                    "summary": check.summary,
                    "preview": check.preview,
                }
            )
            ev.wait(timeout=600)
            decision = box[0] if box else "deny"
            self.emit({"type": "permission_resolved", "id": req_id, "decision": decision})
            if decision == "allow_session":
                self.gate.allow_for_session(name)
            elif decision != "allow_once":
                return ToolOutput(content=f"User denied permission to run '{name}'.", is_error=True)

        if name == "spawn_subagent":
            out = self._run_subagent(provider, tool_input)
        elif self.mcp.has_tool(name):
            out = self.mcp.call_tool(name, tool_input)
        else:
            out = execute_builtin_tool(self.cwd, name, tool_input)

        self.hooks.run("PostToolUse", name, {"tool_name": name, "input": tool_input, "is_error": out.is_error})
        return out

    def _run_subagent(self, provider: BaseProvider, tool_input: dict[str, Any]) -> ToolOutput:
        prompt = tool_input.get("prompt")
        if not prompt:
            return ToolOutput(content="Missing required field 'prompt'", is_error=True)
        system = str(
            tool_input.get("system_prompt")
            or "You are a focused research sub-agent. Use read/search tools to answer concisely."
        )
        max_turns = max(1, min(20, int(tool_input.get("max_turns") or 8)))
        allowed_defs = [t for t in builtin_tool_definitions(include_subagent=False) if t["name"] in READ_ONLY_TOOLS]
        messages: list[dict[str, Any]] = [{"role": "user", "content": [{"type": "text", "text": str(prompt)}]}]
        final_text = ""

        for _ in range(max_turns):
            try:
                turn = provider.stream_chat(
                    model=self.config.model,
                    system=system,
                    messages=messages,
                    tools=allowed_defs,
                    max_tokens=min(4096, self.config.max_tokens),
                    temperature=self.config.temperature,
                )
            except Exception as exc:
                return ToolOutput(content=f"Sub-agent error: {exc}", is_error=True)

            txt = "\n".join(b["text"] for b in turn.content if b.get("type") == "text")
            if txt:
                final_text = txt
            messages.append({"role": "assistant", "content": turn.content})
            calls = [b for b in turn.content if b.get("type") == "tool_use"]
            if not calls:
                break
            results = []
            for c in calls:
                if c["name"] in READ_ONLY_TOOLS:
                    r = execute_builtin_tool(self.cwd, c["name"], c.get("input") or {})
                else:
                    r = ToolOutput(content=f"Sub-agent restricted to read-only tools; '{c['name']}' denied.", is_error=True)
                results.append({"type": "tool_result", "tool_use_id": c["id"], "content": r.content, "is_error": r.is_error})
            messages.append({"role": "user", "content": results})

        return ToolOutput(content=final_text or "(Sub-agent completed without text output.)", is_error=False)
