"""An offline stand-in, for tests and for running an app without a model."""

from __future__ import annotations

import threading

from swapkit.chat.base import OnText, Reply, Tools, check_cancel


class EchoChat:
    """Offline stand-in that repeats the prompt back."""

    def run(
        self,
        prompt: str,
        session_id: str | None = None,
        tools: Tools | None = None,
        system: str | None = None,
        on_text: OnText | None = None,
        cancel: threading.Event | None = None,
    ) -> Reply:
        check_cancel(cancel)
        if on_text:
            on_text(f"echo: {prompt}")
        return Reply(f"echo: {prompt}", session_id or "echo")
