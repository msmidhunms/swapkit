"""Claude through the `claude` command and the login it already has, so no API key.

The command is started so that it can only answer and call the app's own tools: your
Claude settings, plugins, hooks, slash commands and built-in tools (files, shell, web)
are all left out.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import threading
from collections.abc import Callable

from swapkit.chat.base import (
    DEFAULT_SYSTEM,
    OnText,
    Reply,
    Tools,
    check_cancel,
    safe_environment,
    server_of,
)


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
        on_text: OnText | None = None,
        cancel: threading.Event | None = None,
    ) -> Reply:
        check_cancel(cancel)
        streamed = bool(on_text or cancel)  # a running process can only be stopped this way
        # Not --safe-mode, which would also block the app's own MCP server.
        stream = ["stream-json", "--verbose", "--include-partial-messages"]
        output = stream if streamed else ["json"]
        command = ["claude", "-p", "--output-format", *output, "--model", self.model]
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
        if streamed:
            result = _stream(
                command, prompt, self.timeout, self.environment(), on_text or _ignore, cancel
            )
        else:
            result = subprocess.run(
                command,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=self.environment(),
            )
        # streamed, the last line is the result: the same object that `json` prints
        last = result.stdout.strip().rpartition("\n")[2] if streamed else result.stdout
        try:
            data = json.loads(last)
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


def _ignore(_text: str) -> None:
    pass


def _stream(
    command: list[str],
    prompt: str,
    timeout: float,
    env: dict[str, str],
    on_text: OnText,
    cancel: threading.Event | None = None,
) -> subprocess.CompletedProcess:
    """Run `claude` with stream-json output, passing on the answer as it grows. Killed as
    soon as `cancel` is set."""
    timed_out = threading.Event()
    # stderr goes to a file, so a chatty one cannot fill its pipe and stall the command
    with tempfile.TemporaryFile("w+") as errors:
        with subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
            env=env,
        ) as process:
            timer = threading.Timer(timeout, lambda: (timed_out.set(), process.kill()))
            timer.start()
            if cancel is not None:

                def watch() -> None:  # ends with the process
                    while process.poll() is None:
                        if cancel.wait(0.05):
                            process.kill()
                            return

                threading.Thread(target=watch, daemon=True).start()
            try:
                process.stdin.write(prompt)
                process.stdin.close()
                lines, so_far = [], ""
                for line in process.stdout:
                    lines.append(line)
                    so_far = _grow(line, so_far, on_text)
                process.wait()
            finally:
                timer.cancel()
        check_cancel(cancel)
        if timed_out.is_set():
            raise subprocess.TimeoutExpired(command, timeout)
        errors.seek(0)
        return subprocess.CompletedProcess(
            command, process.returncode, "".join(lines), errors.read()
        )


def _grow(line: str, so_far: str, on_text: OnText) -> str:
    """The answer so far, after one line of stream-json output."""
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return so_far
    event = event.get("event") if isinstance(event, dict) else None
    if not isinstance(event, dict):
        return so_far
    if event.get("type") == "message_start":
        return ""  # the reply is the last message, so each message starts afresh
    delta = event.get("delta") or {}
    if event.get("type") == "content_block_delta" and delta.get("type") == "text_delta":
        so_far += delta.get("text", "")
        on_text(so_far)
    return so_far
