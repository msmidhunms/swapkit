"""agents: runtimes, tools and approval gates, picked in config.

from swapkit.agents import AgentSpec, open_runtime, tool

@tool
def search_docs(query: str) -> str:
    "Search the project documents."
    ...

runtime = open_runtime(config.section("agents"), llm=llm)
result = runtime.run("What does the README say?", [AgentSpec("helper", "Be brief.", [search_docs])])
"""

from __future__ import annotations

from typing import Any

from swapkit.agents.base import (
    AgentSpec,
    ApprovalGate,
    RunResult,
    Runtime,
    Step,
    Tool,
    ToolCall,
    gates,
    runtimes,
    tool,
)
from swapkit.agents.memory_tools import memory_tools
from swapkit.core import LLM


def open_runtime(section: dict[str, Any] | None, llm: LLM) -> Runtime:
    """The runtime and approval gate a config section picks.

        [agents.runtime]
        backend = "single"          # single | handoff
        [agents.approval]
        backend = "allowlist"       # auto | deny | allowlist | console
        [agents.approval.allowlist]
        tools = ["search_docs"]

    With no approval section, every tool that needs approval is refused.
    """
    section = section or {}
    gate = gates.from_config(section.get("approval") or "deny")
    return runtimes.from_config(section.get("runtime") or "single", llm=llm, gate=gate)


__all__ = [
    "AgentSpec",
    "ApprovalGate",
    "RunResult",
    "Runtime",
    "Step",
    "Tool",
    "ToolCall",
    "gates",
    "memory_tools",
    "open_runtime",
    "runtimes",
    "tool",
]
__version__ = "0.4.0"
