"""The chat interface: one turn of a conversation, with tools and token counts.

    run(prompt, session_id, tools, system, on_text, cancel) -> Reply

`swapkit.core.LLM` is text in, text out. A chat backend also continues a conversation,
lets the model call the app's tools, and reports what the turn used.
"""

from __future__ import annotations

import os
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from swapkit.core import Registry

DEFAULT_SYSTEM = "You are a concise, helpful assistant."
_SECRET_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD)S?$", re.IGNORECASE)
_LOGINS = {"CLAUDE_CODE_OAUTH_TOKEN"}  # a login on a machine with no browser, not an API key


OnText = Callable[[str], None]  # gets the answer so far, as the model writes it


class Cancelled(RuntimeError):
    """The turn was stopped through `cancel` before it finished; there is no reply."""


def check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled("the turn was cancelled")


@dataclass(frozen=True)
class Reply:
    text: str
    session_id: str  # pass it back to continue the conversation
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class ToolServer:
    """An MCP server the backend starts for the turn, talking over stdin and stdout."""

    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Tools:
    """What the model may call. Fill in `server`, or `functions` and `call`, or both.

    The command-line backends need `server`. `openai_compat` needs the other two.
    """

    server: ToolServer | None = None
    functions: list[dict[str, Any]] = field(default_factory=list)  # OpenAI function schemas
    call: Callable[[str, str], str] | None = None  # (name, JSON arguments) -> result


@runtime_checkable
class Chat(Protocol):
    def run(
        self,
        prompt: str,
        session_id: str | None = None,
        tools: Tools | None = None,
        system: str | None = None,
        on_text: OnText | None = None,
        cancel: threading.Event | None = None,
    ) -> Reply:
        """Run one turn. Without a `session_id` a new conversation starts.

        `system` takes effect when a conversation starts. `on_text`, if given, is called
        with the answer so far each time the model writes more; after a tool call it starts
        again with the next message. Setting `cancel` stops the turn and raises Cancelled:
        `claude_cli` and streamed `openai_compat` stop at once, the others before or after
        their call. Raises RuntimeError if the model gives no answer.
        """
        ...


chats: Registry[Chat] = Registry("chat", protocol=Chat)


def server_of(tools: Tools, backend: str) -> ToolServer:
    if tools.server is None:
        raise ValueError(f"{backend} needs the tools as an MCP server: set Tools(server=...)")
    return tools.server


def safe_environment() -> dict[str, str]:
    """This process's environment without API keys and other secrets.

    The model can steer the process that gets it. It also means a command-line backend
    uses your login rather than an API key that happens to be set.
    """
    return {k: v for k, v in os.environ.items() if k in _LOGINS or not _SECRET_NAME.search(k)}
