"""chat: conversations with a model, with the backend picked in config.

from swapkit.chat import open_chat

chat = open_chat(config.section("chat"))        # backend = "claude_cli"
first = chat.run("My dog is called Biscuit", system="Be brief.")
second = chat.run("What is my dog called?", session_id=first.session_id)
second.text, second.input_tokens, second.output_tokens
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from swapkit.chat.base import Cancelled, Chat, Reply, Tools, ToolServer, chats


def open_chat(section: Mapping[str, Any] | str, **extra: Any) -> Chat:
    """The chat backend a config section picks.

        [chat]
        backend = "claude_cli"      # claude_cli | codex_cli | openai_compat | echo
        [chat.claude_cli]
        model = "haiku"

    `extra` is for options an app sets in code, such as `environment`.
    """
    return chats.from_config(section, **extra)


__all__ = ["Cancelled", "Chat", "Reply", "ToolServer", "Tools", "chats", "open_chat"]
__version__ = "0.5.0"
