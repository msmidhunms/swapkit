# chat

Talk to a model, keep the conversation going, let it call your tools, and see what each
turn used. The backend is picked in config:

| backend | what it is | needs |
|---|---|---|
| `claude_cli` | Claude through the `claude` command and the login it already has | Claude Code, logged in |
| `codex_cli` | OpenAI's Codex through the `codex` command and the login it already has | Codex CLI, logged in |
| `openai_compat` | any OpenAI-compatible API: OpenAI, Ollama, OpenRouter, vLLM | a server, and a key if it wants one |
| `echo` | repeats the prompt | nothing: offline |

Use it when an app needs more than `core`'s `LLM`, which is one question and one answer.

## Installation

See [Installation](../../README.md#installation) in the main README. In short:

```sh
# inside a clone of swapkit
uv sync --all-packages

# or in your own project
uv add "swapkit-chat @ git+https://github.com/msmidhunms/swapkit#subdirectory=packages/chat"
```

`swapkit-chat` needs only `swapkit-core`. For the command-line backends, install and log in to
[Claude Code](https://code.claude.com/docs) or the [Codex CLI](https://github.com/openai/codex)
first. Their messages count against your own plan.

## Quick start

```python
from swapkit.chat import open_chat

chat = open_chat({"backend": "claude_cli", "claude_cli": {"model": "haiku"}})
first = chat.run("My dog is called Biscuit", system="Be brief.")
second = chat.run("What is my dog called?", session_id=first.session_id)
print(second.text, second.input_tokens, second.output_tokens)
```

## Using it from config

```toml
# settings.toml
[chat]
backend = "claude_cli"                    # the one line to change

[chat.claude_cli]
model = "haiku"

[chat.codex_cli]                          # no model: your Codex default

[chat.openai_compat]
model = "llama3.2"
base_url = "http://localhost:11434/v1"    # Ollama
api_key_env = ""                          # the name of the variable with the key, if any
```

```python
from swapkit.core import load_config
from swapkit.chat import open_chat

chat = open_chat(load_config("settings.toml").section("chat"))
```

`claude_cli` and `codex_cli` are also `[llm]` backends, so the rest of swapkit can run on
the same login, for example the `llm_judge` evaluator or memory consolidation:

```toml
[llm]
backend = "claude_cli"
```

## The interface

```python
chat.run(prompt, session_id=None, tools=None, system=None, on_text=None, cancel=None) -> Reply
```

- **`session_id`**: pass the one from the last `Reply` to continue. Without it a new
  conversation starts.
- **`system`**: the instructions. They take effect when a conversation starts.
- **`Reply`**: `text`, `session_id`, `input_tokens` and `output_tokens`. Input tokens
  include cached ones.
- **`on_text`**: called with the answer so far each time the model writes more, to show
  it growing. After a tool call it starts again with the next message. `claude_cli` and
  `openai_compat` stream; `codex_cli` and `echo` call it once with the whole answer.
- **`cancel`**: a `threading.Event`. Set it from another thread to stop the turn, for
  example when the user has moved on: `run` raises `Cancelled` and gives no reply.
  `claude_cli` kills its process at once, and `openai_compat` stops between streamed
  pieces and tool rounds; `codex_cli` and `echo` check it before and after the call.
- A turn with no answer raises `RuntimeError` (`Cancelled` is one too).

Claude and Codex keep their conversations on disk, so a session can continue after a
restart. `openai_compat` keeps them in memory: after a restart, an old `session_id` starts
an empty conversation.

## Tools

The backend is one setting, but only the app knows its tools, so it passes them in. How
depends on the backend, and an app that wants to switch freely gives both:

```python
from swapkit.chat import Tools, ToolServer

tools = Tools(
    # claude_cli and codex_cli: an MCP server, started for the turn
    server=ToolServer("myapp", "python", ["-m", "myapp.tools"], env={"MYAPP_DB": "app.db"}),
    # openai_compat: function schemas, and what to call with (name, JSON arguments)
    functions=[{"type": "function", "function": {"name": "weather", ...}}],
    call=lambda name, arguments: ...,
)
chat.run("How is the weather?", tools=tools)
```

**Every tool you pass may run without asking.** There is nobody to ask in the middle of a
turn, so check inputs and permissions inside the tool.

## What the model can reach

Both commands normally act as coding agents with access to your files. Here they are
started so that they can't:

- **`claude_cli`**: no built-in tools (files, shell, web), no settings, plugins, hooks or
  slash commands of yours. Only the tools you pass.
- **`codex_cli`**: your config, rules, hooks and plugins are not loaded. Shell, browser,
  apps, image tools and web search are off, and the sandbox is read-only. Codex still has
  a few tools of its own that can't be switched off, including one that starts sub-agents.
- **Secrets**: variables whose names end in `KEY`, `TOKEN`, `SECRET` or `PASSWORD` are not
  passed to the command. This also means your login is used, not an API key that happens to
  be set. Pass `environment=` (a function that returns the variables) to decide yourself.

## Adding your own backend

Any class with the `run` method above:

```python
from swapkit.chat import Reply, chats

@chats.register("mine")
class MyChat:
    """One line for a settings page."""

    def run(self, prompt, session_id=None, tools=None, system=None):
        return Reply("...", session_id or "new")
```

## Demo

[`examples/demo.py`](examples/demo.py) runs offline: `openai_compat` talks to a small
scripted server that the demo starts, so the replies show the plumbing, not a real model.

```sh
uv run python packages/chat/examples/demo.py                    # offline
uv run python packages/chat/examples/demo.py claude_cli haiku   # your Claude login
uv run python packages/chat/examples/demo.py codex_cli          # your Codex login
```

Offline output:

```text
backends: claude_cli, codex_cli, echo, openai_compat

=== a conversation: the second turn knows the first ===
reply  : ok
reply  : Biscuit
tokens : 52 in, 3 out

=== the same question in a new conversation ===
reply  : I don't know

=== a tool call ===
tool   : weather({"city": "Kochi"})
reply  : It is 29 degrees in Kochi.
```

With the real `codex_cli`, the second turn used about 18,000 input tokens, against about 640
for Claude Haiku, because Codex sends its own long instructions every time.

## Tests

```sh
uv run pytest packages/chat
```

They run offline with stand-ins for the commands and the API. On 17 December 2026 both
commands were also run for real on macOS (Claude Code 2.1.351, Codex CLI 0.172.0): a
conversation, tool calls in new and continued conversations, and for Codex, attempts to
read and write a file, which failed as they should.
