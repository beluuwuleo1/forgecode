"""Context management: CLAUDE.md/FORGE.md discovery, JSONL history, compaction."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

INSTRUCTION_FILENAMES = (
    "FORGE.md",
    "CLAUDE.md",
    "AGENTS.md",
    os.path.join(".forgecode", "instructions.md"),
)


def discover_instructions(start_dir: Path) -> list[tuple[Path, str]]:
    dirs: list[Path] = []
    cur: Path | None = start_dir.resolve()
    while cur is not None:
        dirs.append(cur)
        parent = cur.parent
        cur = None if parent == cur else parent
    dirs.reverse()

    found: list[tuple[Path, str]] = []
    for d in dirs:
        for rel in INSTRUCTION_FILENAMES:
            cand = d / rel
            if cand.is_file():
                try:
                    text = cand.read_text(encoding="utf-8")
                    if text.strip():
                        found.append((cand, text))
                except OSError:
                    continue
    return found


def default_system_prompt(cwd: Path) -> str:
    shell_name = "PowerShell" if os.name == "nt" else "sh"
    return (
        "You are ForgeCode, a concise, accurate autonomous software engineering assistant running locally.\n"
        f"Current working directory: `{cwd}`\n"
        f"Operating system: {os.name} (default shell: {shell_name})\n\n"
        "Guidelines:\n"
        "- Inspect files before editing them.\n"
        "- Prefer targeted `edit_file` patches over rewriting entire files.\n"
        "- Run relevant builds or tests with `run_shell` to verify changes.\n"
        "- Never fabricate tool output or claim verification you did not run."
    )


class ContextManager:
    def __init__(self, cwd: Path, sessions_dir: Path) -> None:
        self.session_id = str(uuid.uuid4())
        self.cwd = cwd
        self.sessions_dir = sessions_dir
        self.history_path = sessions_dir / f"{self.session_id}.jsonl"
        self.instructions = discover_instructions(cwd)
        self.messages: list[dict[str, Any]] = []
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def build_system_prompt(self, custom_prompt: str | None) -> str:
        parts = [custom_prompt.strip() if custom_prompt and custom_prompt.strip() else default_system_prompt(self.cwd)]
        if self.instructions:
            parts.append("## Project Instructions")
            for path, content in self.instructions:
                parts.append(f"### From `{path}`\n{content.strip()}")
        return "\n\n".join(parts)

    def push_message(self, msg: dict[str, Any]) -> None:
        self.messages.append(msg)
        self._append_jsonl({"timestamp": datetime.now(timezone.utc).isoformat(), "message": msg})

    def clear(self) -> None:
        self.session_id = str(uuid.uuid4())
        self.history_path = self.sessions_dir / f"{self.session_id}.jsonl"
        self.messages = []
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def estimated_tokens(self) -> int:
        chars = 0
        for msg in self.messages:
            for b in msg.get("content", []):
                bt = b.get("type")
                if bt == "text":
                    chars += len(b.get("text", ""))
                elif bt == "thinking":
                    chars += len(b.get("thinking", ""))
                elif bt == "tool_use":
                    chars += len(b.get("name", "")) + len(json.dumps(b.get("input", {})))
                elif bt == "tool_result":
                    chars += len(b.get("content", ""))
            chars += 16
        return chars // 4

    def needs_compaction(self, max_context_tokens: int, threshold_ratio: float) -> bool:
        ratio = max(0.2, min(0.95, threshold_ratio))
        return self.estimated_tokens() > int(max_context_tokens * ratio) and len(self.messages) > 6

    def _safe_split(self, idx: int) -> int:
        while idx > 0 and idx < len(self.messages):
            has_tool_result = any(
                b.get("type") == "tool_result" for b in self.messages[idx].get("content", [])
            )
            if has_tool_result:
                idx -= 1
            else:
                break
        return idx

    def build_deterministic_summary(self, keep_recent: int) -> str:
        if len(self.messages) <= keep_recent:
            return "No earlier messages to summarize."
        split = self._safe_split(len(self.messages) - keep_recent)
        lines: list[str] = []
        for msg in self.messages[:split]:
            role = msg.get("role", "unknown")
            for b in msg.get("content", []):
                bt = b.get("type")
                if bt == "text":
                    snippet = b.get("text", "").strip()[:180]
                    if snippet:
                        lines.append(f"- {role}: {snippet}")
                elif bt == "tool_use":
                    lines.append(f"- {role} called tool `{b.get('name', '')}`")
                elif bt == "tool_result" and b.get("is_error"):
                    lines.append("- Tool returned error")
        if len(lines) > 24:
            dropped = len(lines) - 24
            lines = lines[:24] + [f"- ... ({dropped} more items omitted)"]
        return "\n".join(lines)

    def compact_with_summary(self, summary: str, keep_recent: int) -> int:
        if len(self.messages) <= keep_recent:
            return 0
        split = self._safe_split(len(self.messages) - keep_recent)
        tail = self.messages[split:]
        self.messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"[Compacted conversation summary ({split} earlier messages)]\n{summary}",
                    }
                ],
            },
            *tail,
        ]
        self._rewrite_jsonl()
        return split

    def _append_jsonl(self, record: dict[str, Any]) -> None:
        try:
            self.sessions_dir.mkdir(parents=True, exist_ok=True)
            with self.history_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except OSError:
            pass

    def _rewrite_jsonl(self) -> None:
        try:
            self.sessions_dir.mkdir(parents=True, exist_ok=True)
            now = datetime.now(timezone.utc).isoformat()
            with self.history_path.open("w", encoding="utf-8") as f:
                for msg in self.messages:
                    f.write(json.dumps({"timestamp": now, "message": msg}) + "\n")
        except OSError:
            pass
