"""The agents interfaces.

    Tool            a named function an agent may call, with a flag for "ask first"
    ApprovalGate    approve(call) -> bool, asked before any tool that needs approval
    Runtime         run(task, team) -> RunResult, the loop that drives agents

A runtime talks to the model through the swapkit LLM interface and a plain JSON
protocol (shown in `PROTOCOL`), so it works with any provider, including the
offline `scripted` LLM in tests. A runtime that uses a provider's native tool
calling can be added as another backend without changing apps.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from swapkit.core import Registry


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., Any]
    parameters: dict[str, str] = field(default_factory=dict)  # argument -> description
    needs_approval: bool = False

    def __call__(self, **kwargs: Any) -> Any:
        return self.func(**kwargs)

    def spec(self) -> str:
        params = ", ".join(f"{k}: {v}" if v else k for k, v in self.parameters.items())
        flag = " (asks the user first)" if self.needs_approval else ""
        return f"- {self.name}({params}){flag}: {self.description}"


def tool(
    func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    needs_approval: bool = False,
):
    """Make a Tool from a function: its name, first docstring line and arguments."""

    def make(f: Callable[..., Any]) -> Tool:
        doc = (inspect.getdoc(f) or "").strip()
        params = {
            p: (a.annotation.__name__ if isinstance(a.annotation, type) else "")
            for p, a in inspect.signature(f).parameters.items()
        }
        return Tool(
            name or f.__name__, doc.splitlines()[0] if doc else "", f, params, needs_approval
        )

    return make(func) if func is not None else make


@dataclass(frozen=True)
class ToolCall:
    agent: str
    tool: str
    args: dict[str, Any]


@dataclass
class AgentSpec:
    name: str
    instructions: str
    tools: list[Tool] = field(default_factory=list)
    description: str = ""  # what a manager is told about this agent


@dataclass(frozen=True)
class Step:
    agent: str
    kind: str  # "tool", "result", "denied", "error", "handoff", "answer"
    content: str


@dataclass
class RunResult:
    answer: str
    agent: str
    steps: list[Step] = field(default_factory=list)
    finished: bool = True  # False if it stopped at max_steps


@runtime_checkable
class ApprovalGate(Protocol):
    def approve(self, call: ToolCall) -> bool:
        """True to let the call run."""
        ...


@runtime_checkable
class Runtime(Protocol):
    def run(self, task: str, team: list[AgentSpec]) -> RunResult:
        """Work on `task` with `team` (the first agent leads) until an answer."""
        ...


runtimes: Registry[Runtime] = Registry("agents runtime", "swapkit.agents.runtimes", Runtime)
gates: Registry[ApprovalGate] = Registry("approval gate", "swapkit.agents.approval", ApprovalGate)
