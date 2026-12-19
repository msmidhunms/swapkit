"""OpenAI's Codex through the `codex` command and the login it already has, so no API key.

Like `claude_cli`, the command is started so that it can only answer and call the app's
own tools: your Codex config, rules, hooks and plugins are not loaded, its shell, browser,
apps and image tools are off, the sandbox is read-only and it works in an empty folder.

Written against codex-cli 0.178. The MCP server is passed with `-c`, which Codex marks as
deprecated but still honours; a later release may need a config file instead.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

from swapkit.chat.base import (
    DEFAULT_SYSTEM,
    OnText,
    Reply,
    Tools,
    ToolServer,
    check_cancel,
    safe_environment,
    server_of,
)

# switched off for every run, so the model cannot reach past the assistant's own tools
DISABLED = (
    "shell_tool",
    "unified_exec",
    "apps",
    "plugins",
    "hooks",
    "browser_use",
    "browser_use_external",
    "in_app_browser",
    "computer_use",
    "image_generation",
    "view_image",
    "tool_suggest",
)
WORKDIR = Path(tempfile.gettempdir()) / "swapkit-codex-empty"


class CodexCLIChat:
    """OpenAI Codex through a logged-in `codex` command, no API key needed."""

    def __init__(
        self,
        model: str | None = None,  # None uses your Codex default
        timeout: float = 300.0,
        environment: Callable[[], dict[str, str]] = safe_environment,
    ):
        self.model, self.timeout, self.environment = model, timeout, environment

    def complete(self, prompt: str, system: str | None = None) -> str:
        return self.run(prompt, system=system).text

    def run(
        self,
        prompt: str,
        session_id: str | None = None,
        tools: Tools | None = None,
        system: str | None = None,
        on_text: OnText | None = None,
        cancel: threading.Event | None = None,
    ) -> Reply:
        check_cancel(cancel)  # shortcut: not stopped mid-call; use Popen like claude_cli if needed
        common = ["--json", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules"]
        for feature in DISABLED:
            common += ["--disable", feature]
        common += ["-c", 'web_search="disabled"']
        if self.model:
            common += ["--model", self.model]
        if tools:
            common += _mcp_overrides(server_of(tools, "codex_cli"))
        if session_id:
            command = ["codex", "exec", "resume", session_id, *common, "-"]
        else:
            # Codex has no system prompt flag, so a new thread starts with the instructions,
            # which it keeps when resumed.
            prompt = f"{system or DEFAULT_SYSTEM}\n\n---\n\n{prompt}"
            WORKDIR.mkdir(exist_ok=True)
            command = ["codex", "exec", *common, "--sandbox", "read-only", "-C", str(WORKDIR), "-"]
        # the prompt goes through stdin so message text is never parsed as a flag
        result = subprocess.run(
            command,
            input=prompt,
            capture_output=True,
            text=True,
            timeout=self.timeout,
            env=self.environment(),
        )
        check_cancel(cancel)
        text, thread, tokens_in, tokens_out = parse(result.stdout)
        if result.returncode and not text:
            detail = (result.stderr or result.stdout).strip()[-500:]
            raise RuntimeError(f"codex exited {result.returncode}: {detail}")
        if on_text and text:
            # shortcut: codex exec --json gives whole messages only, so the answer comes at once
            on_text(text)
        return Reply(text, thread or session_id or "", tokens_in, tokens_out)


def _toml(value) -> str:
    """A value as TOML for `-c`: strings, lists of strings, and string tables."""
    if isinstance(value, dict):
        return "{" + ", ".join(f"{key} = {_toml(item)}" for key, item in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(_toml(item) for item in value) + "]"
    return json.dumps(str(value))  # a JSON string is a valid TOML basic string


def _mcp_overrides(server: ToolServer) -> list[str]:
    prefix = f"mcp_servers.{server.name}"
    values = {"command": server.command, "args": server.args, "env": server.env}
    # nobody is there to approve a call, so without this Codex refuses the app's own tools
    values["default_tools_approval_mode"] = "approve"
    return [part for key, v in values.items() for part in ("-c", f"{prefix}.{key}={_toml(v)}")]


def parse(stdout: str) -> tuple[str, str | None, int, int]:
    """The reply, thread id and token counts from `codex exec --json` output."""
    text, thread, tokens_in, tokens_out, failure = "", None, 0, 0, None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue  # Codex may print a warning line before the events
        kind = event.get("type")
        if kind == "thread.started":
            thread = event.get("thread_id")
        elif kind == "item.completed":
            item = event.get("item") or {}
            if item.get("type") == "agent_message":
                text = item.get("text", "")  # the last message is the answer
        elif kind == "turn.completed":
            usage = event.get("usage") or {}
            tokens_in += usage.get("input_tokens", 0)
            tokens_out += usage.get("output_tokens", 0)
        elif kind == "turn.failed":
            failure = (event.get("error") or {}).get("message", "turn failed")
        elif kind == "error":
            failure = event.get("message", "error")
    if failure and not text:
        raise RuntimeError(f"codex failed: {failure}")
    return text, thread, tokens_in, tokens_out
