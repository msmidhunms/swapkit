import io
import json
import subprocess
import sys
import threading
import time
import tomllib
import urllib.request

import pytest

from swapkit.chat import Cancelled, Chat, Tools, ToolServer, chats, open_chat
from swapkit.core import llms

SERVER = ToolServer("app", "python", ["-m", "app.tools"], {"APP_DB": 'a "quoted" path'})
TOOLS = Tools(server=SERVER)
CLAUDE = {
    "result": "hi",
    "session_id": "s-1",
    "usage": {"input_tokens": 2, "cache_read_input_tokens": 3, "output_tokens": 4},
}
CODEX = [
    {"type": "thread.started", "thread_id": "s-1"},
    {"type": "item.completed", "item": {"type": "reasoning", "text": "thinking"}},
    {"type": "item.completed", "item": {"type": "agent_message", "text": "hi"}},
    {"type": "turn.completed", "usage": {"input_tokens": 5, "output_tokens": 4}},
]


def jsonl(events):
    return "WARNING: something harmless\n" + "\n".join(json.dumps(e) for e in events)


GOOD = {"claude_cli": json.dumps(CLAUDE), "codex_cli": jsonl(CODEX)}
cli = pytest.mark.parametrize("name", list(GOOD))


@pytest.fixture
def ran(monkeypatch):
    """Stand in for the commands: set `ran.stdout`, then read `ran.command` and `ran.kwargs`."""

    class Ran:
        stdout, stderr, returncode = "", "", 0

        def __call__(self, command, **kwargs):
            self.command, self.kwargs = command, kwargs
            return subprocess.CompletedProcess(command, self.returncode, self.stdout, self.stderr)

    fake = Ran()
    monkeypatch.setattr(subprocess, "run", fake)
    return fake


def values(command, flag):
    return [command[i + 1] for i, part in enumerate(command) if part == flag]


def test_every_backend_is_registered_and_fits_the_interface():
    assert {"claude_cli", "codex_cli", "openai_compat", "echo"} <= set(chats.names())
    for name in ("claude_cli", "codex_cli", "echo"):
        assert isinstance(open_chat(name), Chat)


def test_echo_keeps_the_session():
    echo = open_chat({"backend": "echo"})
    assert echo.run("hi").text == "echo: hi"
    assert echo.run("hi", session_id="mine").session_id == "mine"


# ---- the command-line backends


@cli
def test_a_reply_has_text_session_and_tokens(ran, name):
    ran.stdout = GOOD[name]
    reply = open_chat(name).run("--help", system="Be brief.")
    assert (reply.text, reply.session_id) == ("hi", "s-1")
    assert (reply.input_tokens, reply.output_tokens) == (5, 4)
    # through stdin, so a message can never be read as a flag
    assert ran.kwargs["input"].endswith("--help") and "--help" not in ran.command


@cli
def test_secrets_stay_out_of_the_environment(ran, name, monkeypatch):
    for secret in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "BOT_TOKEN", "DB_PASSWORD"):
        monkeypatch.setenv(secret, "x")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "login")
    ran.stdout = GOOD[name]
    open_chat(name).run("hi")
    env = ran.kwargs["env"]
    assert "PATH" in env and env["CLAUDE_CODE_OAUTH_TOKEN"] == "login"
    assert not {"ANTHROPIC_API_KEY", "OPENAI_API_KEY", "BOT_TOKEN", "DB_PASSWORD"} & set(env)
    open_chat(name, environment=lambda: {"PATH": "/bin"}).run("hi")
    assert ran.kwargs["env"] == {"PATH": "/bin"}


@cli
def test_tools_must_come_as_a_server(name):
    with pytest.raises(ValueError, match="MCP server"):
        open_chat(name).run("hi", tools=Tools(functions=[{}], call=lambda n, a: ""))


@cli
def test_it_works_as_a_plain_swapkit_llm(ran, name):
    ran.stdout = GOOD[name]
    llm = llms.from_config({"backend": name, name: {"model": "m"}})
    assert llm.complete("hi", system="Be brief.") == "hi"
    assert values(ran.command, "--model") == ["m"]


def test_claude_can_only_use_the_apps_tools(ran):
    ran.stdout = GOOD["claude_cli"]
    open_chat("claude_cli").run("hi", session_id="s-1", tools=TOOLS, system="Be brief.")
    command = ran.command
    assert {"--restricted", "--strict-mcp-config", "--disable-slash-commands"} <= set(command)
    assert values(command, "--tools") == [""]  # no built-in tools
    assert values(command, "--allowedTools") == ["mcp__app"]
    assert values(command, "--system-prompt") == ["Be brief."]
    assert values(command, "--resume") == ["s-1"]
    servers = json.loads(values(command, "--mcp-config")[0])["mcpServers"]
    assert servers == {"app": {"command": "python", "args": SERVER.args, "env": SERVER.env}}


def test_codex_can_only_use_the_apps_tools(ran):
    ran.stdout = GOOD["codex_cli"]
    open_chat("codex_cli").run("hi", tools=TOOLS, system="Be brief.")
    command = ran.command
    assert ran.kwargs["input"].startswith("Be brief.")
    assert values(command, "--sandbox") == ["read-only"] and "--model" not in command
    assert {"--ignore-user-config", "--ignore-rules"} <= set(command)
    assert {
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
    } == set(values(command, "--disable"))
    settings = tomllib.loads("\n".join(values(command, "-c")))
    assert settings["web_search"] == "disabled"
    assert settings["mcp_servers"] == {
        "app": {
            "command": "python",
            "args": SERVER.args,
            "env": SERVER.env,
            "default_tools_approval_mode": "approve",
        }
    }


def test_codex_resumes_without_repeating_the_instructions(ran):
    ran.stdout = GOOD["codex_cli"]
    open_chat("codex_cli").run("and then?", session_id="s-1", system="Be brief.")
    assert ran.command[:4] == ["codex", "exec", "resume", "s-1"]
    assert ran.kwargs["input"] == "and then?"


@pytest.mark.parametrize(
    "name, stdout, returncode, message",
    [
        ("claude_cli", "not json", 1, "exited 1: boom"),
        ("claude_cli", json.dumps({"is_error": True, "result": "limit reached"}), 0, "limit"),
        ("codex_cli", "", 1, "exited 1: boom"),
        ("codex_cli", jsonl([{"type": "turn.failed", "error": {"message": "limit"}}]), 1, "limit"),
        ("codex_cli", jsonl([{"type": "error", "message": "disconnected"}]), 1, "disconnected"),
    ],
)
def test_no_answer_raises(ran, name, stdout, returncode, message):
    ran.stdout, ran.returncode, ran.stderr = stdout, returncode, "boom"
    with pytest.raises(RuntimeError, match=message):
        open_chat(name).run("hi")


# ---- openai_compat


def serve(monkeypatch, messages):
    """A fake API: returns the messages in order and records each request body."""
    requests, replies = [], iter(messages)

    def urlopen(request, timeout):
        requests.append(json.loads(request.data))
        data = {
            "choices": [{"message": next(replies)}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        }
        return io.BytesIO(json.dumps(data).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return requests


def says(text):
    return {"role": "assistant", "content": text}


CALL = {
    "role": "assistant",
    "content": None,
    "tool_calls": [{"id": "c1", "function": {"name": "add", "arguments": '{"a": 1}'}}],
}
FUNCTIONS = [{"type": "function", "function": {"name": "add", "parameters": {}}}]


def test_openai_compat_continues_a_conversation(monkeypatch):
    requests = serve(monkeypatch, [says("one"), says("two"), says("new")])
    chat = open_chat("openai_compat", model="m")
    first = chat.run("first", system="Be brief.")
    second = chat.run("second", session_id=first.session_id)
    assert second.session_id == first.session_id and second.text == "two"
    assert [m["content"] for m in requests[1]["messages"]] == [
        "Be brief.",
        "first",
        "one",
        "second",
    ]
    assert chat.run("other").session_id != first.session_id
    assert len(requests[2]["messages"]) == 2 and "tools" not in requests[2]


def test_openai_compat_calls_tools_and_adds_up_tokens(monkeypatch):
    requests = serve(monkeypatch, [CALL, says("It is 1.")])
    called = []
    tools = Tools(functions=FUNCTIONS, call=lambda name, args: called.append((name, args)) or "1")
    reply = open_chat("openai_compat", model="m").run("add", tools=tools)
    assert called == [("add", '{"a": 1}')]
    assert requests[0]["tools"] == FUNCTIONS
    assert requests[1]["messages"][-1] == {"role": "tool", "tool_call_id": "c1", "content": "1"}
    assert (reply.text, reply.input_tokens, reply.output_tokens) == ("It is 1.", 20, 4)


def test_openai_compat_stops_endless_tool_calls(monkeypatch):
    serve(monkeypatch, [CALL] * 3)
    tools = Tools(functions=FUNCTIONS, call=lambda name, args: "1")
    with pytest.raises(RuntimeError, match="after 2 rounds"):
        open_chat("openai_compat", model="m", max_tool_rounds=2).run("add", tools=tools)


def test_openai_compat_needs_functions():
    with pytest.raises(ValueError, match="functions"):
        open_chat("openai_compat", model="m").run("hi", tools=TOOLS)


# ---- streaming: on_text gets the answer so far


def partial(event):
    return {"type": "stream_event", "event": event}


def text(piece):
    return partial({"type": "content_block_delta", "delta": {"type": "text_delta", "text": piece}})


STREAM = [
    {"type": "system", "subtype": "init", "session_id": "s-1"},
    partial({"type": "message_start"}),
    text("Let me check."),
    partial({"type": "message_start"}),  # after a tool call, the next message
    text("It is "),
    text("1."),
    {"type": "assistant", "message": {"content": [{"type": "text", "text": "It is 1."}]}},
    {**CLAUDE, "type": "result", "result": "It is 1."},
]


@pytest.fixture
def popen(monkeypatch):
    """Stand in for a streaming `claude`: set `popen.lines`, then read `popen.command`."""

    class Process:
        returncode = 0

        def __init__(self, command, stdin, stdout, stderr, text, env):
            popen.command, popen.env = command, env
            self.stdin = io.StringIO()
            self.stdout = io.StringIO("".join(json.dumps(e) + "\n" for e in popen.lines))
            self.returncode = popen.returncode

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def wait(self):
            return self.returncode

        def kill(self):
            pass

    class Popen:
        lines, returncode = STREAM, 0

    popen = Popen()
    monkeypatch.setattr(subprocess, "Popen", Process)
    return popen


def test_claude_streams_the_answer_as_it_grows(popen):
    seen = []
    reply = open_chat("claude_cli").run("hi", on_text=seen.append)
    assert seen == ["Let me check.", "It is ", "It is 1."]
    assert (reply.text, reply.session_id, reply.input_tokens, reply.output_tokens) == (
        "It is 1.",
        "s-1",
        5,
        4,
    )
    assert values(popen.command, "--output-format") == ["stream-json"]
    assert {"--verbose", "--include-partial-messages", "--restricted"} <= set(popen.command)


def test_a_streamed_claude_error_raises(popen):
    popen.lines = [{"type": "result", "is_error": True, "result": "limit reached"}]
    popen.returncode = 1
    with pytest.raises(RuntimeError, match="limit"):
        open_chat("claude_cli").run("hi", on_text=lambda so_far: None)


def test_codex_and_echo_give_the_whole_answer_at_once(ran):
    ran.stdout = GOOD["codex_cli"]
    seen = []
    open_chat("codex_cli").run("hi", on_text=seen.append)
    open_chat("echo").run("hi", on_text=seen.append)
    assert seen == ["hi", "echo: hi"]


def sse(*chunks):
    lines = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks] + ["data: [DONE]\n\n"]
    return io.BytesIO("".join(lines).encode())


def test_openai_compat_streams_and_still_calls_tools(monkeypatch):
    requests, usage = [], {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}

    def delta(**fields):
        return {"choices": [{"delta": fields}]}

    def piece(**function):
        return delta(tool_calls=[{"index": 0, "function": function}])

    first = {"index": 0, "id": "c1", "type": "function", "function": {"name": "add"}}
    rounds = iter(
        [
            sse(delta(tool_calls=[first]), piece(arguments='{"a"'), piece(arguments=": 1}"), usage),
            sse(delta(content="It is "), delta(content="1."), usage),
        ]
    )

    def urlopen(request, timeout):
        requests.append(json.loads(request.data))
        return next(rounds)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    called, seen = [], []
    tools = Tools(functions=FUNCTIONS, call=lambda name, args: called.append((name, args)) or "1")
    reply = open_chat("openai_compat", model="m").run("add", tools=tools, on_text=seen.append)
    assert called == [("add", '{"a": 1}')] and seen == ["It is ", "It is 1."]
    assert requests[0]["stream"] is True
    assert requests[1]["messages"][-2]["tool_calls"][0]["id"] == "c1"
    assert (reply.text, reply.input_tokens, reply.output_tokens) == ("It is 1.", 20, 4)


def test_cancel_kills_a_running_claude_at_once(monkeypatch):
    real = subprocess.Popen
    script = "import sys, time; sys.stdin.read(); time.sleep(30)"  # thinks for a long time

    def slow(command, **options):
        return real([sys.executable, "-c", script], **options)

    monkeypatch.setattr(subprocess, "Popen", slow)
    cancel = threading.Event()
    threading.Timer(0.2, cancel.set).start()
    started = time.monotonic()
    with pytest.raises(Cancelled):
        open_chat("claude_cli").run("hi", cancel=cancel)  # no on_text: still stoppable
    assert time.monotonic() - started < 3


@pytest.mark.parametrize("backend", ["echo", "claude_cli", "codex_cli"])
def test_an_already_cancelled_turn_never_starts(backend, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("started"))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("started"))
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        open_chat(backend).run("hi", cancel=cancel)
