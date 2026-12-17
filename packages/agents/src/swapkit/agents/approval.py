"""Approval gates, asked before any tool marked `needs_approval`.

auto       approve everything (tests, trusted sandboxes)
deny       approve nothing that needs approval
allowlist  approve only the tools named in `tools`
console    ask on the terminal, y/N
"""

from __future__ import annotations

import json
from collections.abc import Callable

from swapkit.agents.base import ToolCall


class AutoApprove:
    """Approve every call. Only for tests and trusted sandboxes."""

    def approve(self, call: ToolCall) -> bool:
        return True


class DenyAll:
    """Refuse every call that needs approval."""

    def approve(self, call: ToolCall) -> bool:
        return False


class Allowlist:
    """Approve the listed tools only."""

    def __init__(self, tools: list[str] | None = None):
        self.tools = set(tools or [])

    def approve(self, call: ToolCall) -> bool:
        return call.tool in self.tools


class ConsoleApproval:
    """Ask on the terminal before each call that needs approval."""

    def __init__(self, ask: Callable[[str], str] = input):
        self.ask = ask

    def approve(self, call: ToolCall) -> bool:
        question = f"{call.agent} wants to run {call.tool}({json.dumps(call.args)}). Allow? [y/N] "
        return self.ask(question).strip().lower() in ("y", "yes")
