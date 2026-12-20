"""Shell hook runner for PreToolUse, PostToolUse, UserPromptSubmit, and Stop."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from typing import Any

from .config import HookRule


@dataclass
class HookResult:
    blocked: bool = False
    message: str | None = None


class HookRunner:
    def __init__(self, rules: list[HookRule]) -> None:
        self.rules = rules

    def run(self, event: str, tool_name: str | None, payload: dict[str, Any]) -> HookResult:
        raw_payload = json.dumps(payload)
        for rule in self.rules:
            if rule.event != event:
                continue
            if rule.matcher:
                target = tool_name or ""
                try:
                    if not re.search(rule.matcher, target):
                        continue
                except re.error:
                    if rule.matcher != target:
                        continue
            try:
                proc = subprocess.run(
                    rule.command,
                    shell=True,
                    input=raw_payload,
                    text=True,
                    capture_output=True,
                    timeout=max(1, rule.timeout_secs),
                )
                # Exit code 2 blocks the action with stderr surfaced as feedback
                if proc.returncode == 2:
                    msg = proc.stderr.strip() or proc.stdout.strip() or f"Blocked by hook: {rule.command}"
                    return HookResult(blocked=True, message=msg)
            except (subprocess.TimeoutExpired, OSError):
                continue
        return HookResult()
