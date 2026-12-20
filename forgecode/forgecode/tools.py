"""Built-in tools (file read/write/edit with unified diff, glob/grep, shell) and PermissionGate."""

from __future__ import annotations

import difflib
import fnmatch
import json
import os
import re
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import PermissionsConfig

READ_ONLY_TOOLS = {"read_file", "glob_search", "grep_search"}
SKIP_DIRS = {".git", "target", "node_modules", ".venv", "__pycache__"}
MAX_RESULTS = 200
MAX_READ_BYTES = 128 * 1024
MAX_OUTPUT_CHARS = 32_000


@dataclass
class ToolOutput:
    content: str
    is_error: bool = False


@dataclass
class PermissionCheck:
    decision: str  # "allow" | "deny" | "ask"
    reason: str = ""
    summary: str = ""
    preview: str = ""


def resolve_path(cwd: Path, raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else cwd / p


def unified_diff(label: str, old: str, new: str) -> str:
    lines = list(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=f"a/{label}",
            tofile=f"b/{label}",
            n=3,
        )
    )
    if not lines:
        return "(no changes)"
    text = "".join(lines)
    if len(text) > 16_000:
        return text[:16_000] + "\n... [diff truncated]"
    return text


def apply_edit(current: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
    if not old_text:
        raise ValueError("'old_text' must not be empty")
    count = current.count(old_text)
    if count == 0:
        raise ValueError("Target 'old_text' not found in file")
    if not replace_all and count > 1:
        raise ValueError(
            f"Target 'old_text' matched {count} times. Provide more context or set replace_all=true."
        )
    return current.replace(old_text, new_text) if replace_all else current.replace(old_text, new_text, 1)


def _rule_matches(rule: str, tool_name: str, tool_input: dict[str, Any]) -> bool:
    r = rule.strip()
    if r == "*" or r == tool_name:
        return True
    if r.startswith("run_shell:") and tool_name == "run_shell":
        pat = r[len("run_shell:") :]
        cmd = str(tool_input.get("command", ""))
        try:
            return re.search(pat, cmd) is not None
        except re.error:
            return pat in cmd
    if r.endswith("*"):
        return tool_name.startswith(r[:-1])
    return False


def build_approval_preview(cwd: Path, tool_name: str, tool_input: dict[str, Any]) -> tuple[str, str]:
    if tool_name == "write_file":
        raw_path = str(tool_input.get("path", "<missing>"))
        content = str(tool_input.get("content", ""))
        resolved = resolve_path(cwd, raw_path)
        old = resolved.read_text(encoding="utf-8", errors="replace") if resolved.is_file() else ""
        return (f"Write file: {raw_path}", unified_diff(str(resolved), old, content))
    if tool_name == "edit_file":
        raw_path = str(tool_input.get("path", "<missing>"))
        old_text = str(tool_input.get("old_text", ""))
        new_text = str(tool_input.get("new_text", ""))
        replace_all = bool(tool_input.get("replace_all", False))
        resolved = resolve_path(cwd, raw_path)
        try:
            current = resolved.read_text(encoding="utf-8")
            updated = apply_edit(current, old_text, new_text, replace_all)
            diff = unified_diff(str(resolved), current, updated)
        except Exception as exc:
            diff = f"(Edit preview failed: {exc})"
        return (f"Edit file: {raw_path}", diff)
    if tool_name == "run_shell":
        cmd = str(tool_input.get("command", "<missing>"))
        cwd_opt = tool_input.get("cwd")
        label = f"Run shell command (cwd: {cwd_opt})" if cwd_opt else "Run shell command"
        return (label, cmd)
    if tool_name == "spawn_subagent":
        return ("Spawn sub-agent", str(tool_input.get("prompt", ""))[:600])
    return (f"Call tool: {tool_name}", json.dumps(tool_input, indent=2))


class PermissionGate:
    def __init__(self, auto_approve: bool, config: PermissionsConfig) -> None:
        self.auto_approve = auto_approve
        self.config = config
        self._lock = threading.Lock()
        self._session_allowed: set[str] = set()

    def allow_for_session(self, tool_name: str) -> None:
        with self._lock:
            self._session_allowed.add(tool_name)

    def session_rules(self) -> list[str]:
        with self._lock:
            return sorted(self._session_allowed)

    def reset_session(self) -> None:
        with self._lock:
            self._session_allowed.clear()

    def check(self, cwd: Path, tool_name: str, tool_input: dict[str, Any]) -> PermissionCheck:
        for rule in self.config.deny:
            if _rule_matches(rule, tool_name, tool_input):
                return PermissionCheck(decision="deny", reason=f"Denied by permission rule: '{rule}'")
        if tool_name in READ_ONLY_TOOLS:
            return PermissionCheck(decision="allow")
        if self.auto_approve:
            return PermissionCheck(decision="allow")
        for rule in self.config.allow:
            if _rule_matches(rule, tool_name, tool_input):
                return PermissionCheck(decision="allow")
        with self._lock:
            if tool_name in self._session_allowed:
                return PermissionCheck(decision="allow")
        summary, preview = build_approval_preview(cwd, tool_name, tool_input)
        return PermissionCheck(decision="ask", summary=summary, preview=preview)


def builtin_tool_definitions(include_subagent: bool = True) -> list[dict[str, Any]]:
    defs = [
        {
            "name": "read_file",
            "description": "Read a UTF-8 text file with optional 1-based line range.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                "required": ["path"],
            },
        },
        {
            "name": "write_file",
            "description": "Create or overwrite a file (creates parent directories) and return a unified diff.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
        {
            "name": "edit_file",
            "description": "Replace exact text inside an existing file and return a unified diff.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                    "replace_all": {"type": "boolean"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
        {
            "name": "glob_search",
            "description": "Find files matching a glob pattern (e.g. '**/*.py').",
            "input_schema": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["pattern"],
            },
        },
        {
            "name": "grep_search",
            "description": "Search file contents with a regular expression.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                    "include": {"type": "string"},
                    "case_insensitive": {"type": "boolean"},
                },
                "required": ["pattern"],
            },
        },
        {
            "name": "run_shell",
            "description": "Execute a shell command (PowerShell on Windows, sh on Unix) with a timeout.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "cwd": {"type": "string"},
                    "timeout_secs": {"type": "integer", "minimum": 1, "maximum": 600},
                },
                "required": ["command"],
            },
        },
    ]
    if include_subagent:
        defs.append(
            {
                "name": "spawn_subagent",
                "description": "Launch an isolated read-only sub-agent to research or summarize part of the task.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string"},
                        "system_prompt": {"type": "string"},
                        "max_turns": {"type": "integer", "minimum": 1, "maximum": 20},
                    },
                    "required": ["prompt"],
                },
            }
        )
    return defs


def _read_file(cwd: Path, args: dict[str, Any]) -> str:
    raw = args.get("path")
    if not raw:
        raise ValueError("Missing required field 'path'")
    path = resolve_path(cwd, str(raw))
    content = path.read_text(encoding="utf-8")
    lines = content.splitlines()
    total = len(lines)
    if total == 0:
        return f"[{path}] (empty file)"
    start = max(1, int(args.get("start_line") or 1))
    end = min(total, int(args.get("end_line") or total))
    out = [f"[{path}] (lines {start}-{end} of {total})"]
    size = 0
    for idx in range(start - 1, end):
        row = f"{idx + 1:>5}| {lines[idx]}"
        out.append(row)
        size += len(row) + 1
        if size > MAX_READ_BYTES:
            out.append("... [truncated at 128 KiB; specify start_line/end_line]")
            break
    return "\n".join(out)


def _write_file(cwd: Path, args: dict[str, Any]) -> str:
    raw = args.get("path")
    if not raw or "content" not in args:
        raise ValueError("Missing required field 'path' or 'content'")
    content = str(args["content"])
    path = resolve_path(cwd, str(raw))
    old = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    diff = unified_diff(str(path), old, content)
    return f"Wrote {len(content.encode('utf-8'))} bytes to '{path}'.\n\n{diff}"


def _edit_file(cwd: Path, args: dict[str, Any]) -> str:
    raw = args.get("path")
    if not raw or "old_text" not in args or "new_text" not in args:
        raise ValueError("Missing required field 'path', 'old_text', or 'new_text'")
    path = resolve_path(cwd, str(raw))
    current = path.read_text(encoding="utf-8")
    updated = apply_edit(current, str(args["old_text"]), str(args["new_text"]), bool(args.get("replace_all", False)))
    path.write_text(updated, encoding="utf-8")
    diff = unified_diff(str(path), current, updated)
    return f"Updated '{path}'.\n\n{diff}"


def _glob_search(cwd: Path, args: dict[str, Any]) -> str:
    pattern = str(args.get("pattern", "")).replace("\\", "/")
    if not pattern:
        raise ValueError("Missing required field 'pattern'")
    root = resolve_path(cwd, str(args["path"])) if args.get("path") else cwd
    matches: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            full = Path(dirpath) / fn
            rel = str(full.relative_to(root)).replace("\\", "/")
            if fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(fn, pattern) or (
                pattern.startswith("**/") and fnmatch.fnmatch(rel, pattern[3:])
            ):
                matches.append(rel)
                if len(matches) >= MAX_RESULTS:
                    break
        if len(matches) >= MAX_RESULTS:
            break
    matches.sort()
    if not matches:
        return f"No files matched '{pattern}' under '{root}'."
    out = "\n".join(matches)
    if len(matches) >= MAX_RESULTS:
        out += f"\n... [capped at {MAX_RESULTS} results]"
    return out


def _grep_search(cwd: Path, args: dict[str, Any]) -> str:
    pattern = args.get("pattern")
    if not pattern:
        raise ValueError("Missing required field 'pattern'")
    root = resolve_path(cwd, str(args["path"])) if args.get("path") else cwd
    include = str(args.get("include") or "").strip()
    flags = re.IGNORECASE if args.get("case_insensitive") else 0
    regex = re.compile(str(pattern), flags)

    def iter_files():
        if root.is_file():
            yield root
            return
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for fn in filenames:
                yield Path(dirpath) / fn

    hits: list[str] = []
    for path in iter_files():
        if include and not fnmatch.fnmatch(path.name, include):
            continue
        try:
            if path.stat().st_size > 2 * 1024 * 1024:
                continue
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        disp = path.relative_to(root) if root.is_dir() else path
        for idx, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                hits.append(f"{disp}:{idx}: {line[:240]}")
                if len(hits) >= MAX_RESULTS:
                    break
        if len(hits) >= MAX_RESULTS:
            break

    if not hits:
        return f"No matches for '{pattern}' in '{root}'."
    out = "\n".join(hits)
    if len(hits) >= MAX_RESULTS:
        out += f"\n... [capped at {MAX_RESULTS} matches]"
    return out


def _run_shell(cwd: Path, args: dict[str, Any]) -> str:
    command = args.get("command")
    if not command:
        raise ValueError("Missing required field 'command'")
    work_dir = resolve_path(cwd, str(args["cwd"])) if args.get("cwd") else cwd
    timeout_secs = max(1, min(600, int(args.get("timeout_secs") or 60)))
    if os.name == "nt":
        argv = ["powershell", "-NoProfile", "-NonInteractive", "-Command", str(command)]
        use_shell = False
    else:
        argv = str(command)  # type: ignore[assignment]
        use_shell = True

    proc = subprocess.run(
        argv,
        cwd=str(work_dir),
        shell=use_shell,
        capture_output=True,
        text=True,
        timeout=timeout_secs,
    )
    parts = [f"exit_code: {proc.returncode}"]
    if proc.stdout.strip():
        parts.append("--- stdout ---\n" + proc.stdout[: MAX_OUTPUT_CHARS // 2])
    if proc.stderr.strip():
        parts.append("--- stderr ---\n" + proc.stderr[: MAX_OUTPUT_CHARS // 2])
    combined = "\n".join(parts)
    if proc.returncode != 0:
        raise RuntimeError(combined)
    return combined


def execute_builtin_tool(cwd: Path, name: str, args: dict[str, Any]) -> ToolOutput:
    handlers = {
        "read_file": _read_file,
        "write_file": _write_file,
        "edit_file": _edit_file,
        "glob_search": _glob_search,
        "grep_search": _grep_search,
        "run_shell": _run_shell,
    }
    fn = handlers.get(name)
    if fn is None:
        return ToolOutput(content=f"Unknown built-in tool '{name}'", is_error=True)
    try:
        return ToolOutput(content=fn(cwd, args), is_error=False)
    except Exception as exc:
        return ToolOutput(content=str(exc), is_error=True)
