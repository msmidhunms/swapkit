"""An offline stand-in, for tests and for running an app without a model."""

from __future__ import annotations

from swapkit.chat.base import Reply, Tools


class EchoChat:
    """Offline stand-in that repeats the prompt back."""

    def run(
        self,
        prompt: str,
        session_id: str | None = None,
        tools: Tools | None = None,
        system: str | None = None,
    ) -> Reply:
        return Reply(f"echo: {prompt}", session_id or "echo")
