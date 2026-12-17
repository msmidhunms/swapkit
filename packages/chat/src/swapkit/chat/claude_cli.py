"""Claude through the `claude` command and the login it already has, so no API key.

The command is started so that it can only answer and call the app's own tools: your
Claude settings, plugins, hooks, slash commands and built-in tools (files, shell, web)
are all left out.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable

from swapkit.chat.base import DEFAULT_SYSTEM, Reply, Tools, safe_environment, server_of


class ClaudeCLIChat:
    """Claude through a logged-in `claude` command (Claude Code), no API key needed."""

    def __init__(
        self,
        model: str = "sonnet",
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
    ) -> Reply:
        # Not --safe-mode, which would also block the app's own MCP server.
        command = ["claude", "-p", "--output-format", "json", "--model", self.model]
        command += ["--restricted", "--strict-mcp-config", "--disable-slash-commands"]
        command += ["--tools", "", "--system-prompt", system or DEFAULT_SYSTEM]
        if tools:
            server = server_of(tools, "claude_cli")
            spec = {"command": server.command, "args": server.args, "env": server.env}
            command += ["--mcp-config", json.dumps({"mcpServers": {server.name: spec}})]
            command += ["--allowedTools", f"mcp__{server.name}"]
        if session_id:
            command += ["--resume", session_id]
        # the prompt goes through stdin so message text is never parsed as a flag
        result = subprocess.run(
            command,
            input=prompt,
            capture_output=True,
            text=True,
            timeout=self.timeout,
            env=self.environment(),
        )
        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError:
            raise RuntimeError(
                f"claude exited {result.returncode}: {result.stderr or result.stdout}"
            ) from None
        if result.returncode or data.get("is_error"):
            raise RuntimeError(f"claude failed: {data.get('result') or result.stderr}")
        usage = data["usage"]
        return Reply(
            text=data["result"],
            session_id=data["session_id"],
            input_tokens=usage["input_tokens"]
            + usage.get("cache_creation_input_tokens", 0)
            + usage.get("cache_read_input_tokens", 0),
            output_tokens=usage["output_tokens"],
        )
