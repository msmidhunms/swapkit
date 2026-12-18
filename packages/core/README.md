# core

What every other swapkit package builds on: config loading, the backend registry, and a
small LLM interface. No required dependencies (PyYAML only if you load YAML files).

## Installation

See [Installation](../../README.md#installation) in the main README. Every other
package depends on `swapkit-core`, so you rarely add it yourself. For YAML config files:

```sh
uv add "swapkit-core[yaml] @ git+https://github.com/msmidhunms/swapkit#subdirectory=packages/core"
```

## Config

```python
from swapkit.core import load_config

config = load_config("settings.toml")      # .toml, .yaml / .yml or .json
config.get("memory.backend")               # "files"; get("a.b", default) for missing keys
config.section("memory")                   # the whole [memory] table as a dict ({} if missing)
config.set("memory.backend", "sqlite")     # what a settings page does
config.save()                              # writes settings.toml back
```

`load_config(path, defaults={...})` merges the file over defaults; a missing file gives
just the defaults.

### Environment overrides

An environment variable overrides one value without editing the file. The name is
`SWAPKIT__` followed by the dotted key, with `__` between the parts:

```sh
SWAPKIT__MEMORY__BACKEND=sqlite uv run python app.py
SWAPKIT__RAG__HYBRID__RRF_K=30 uv run python app.py          # read as the number 30
SWAPKIT__EVALS__BACKENDS='["retrieval"]' uv run python app.py  # read as a list
```

Values are read as JSON when they parse (numbers, `true`/`false`, lists), otherwise as
text. Overrides apply to what you read, never to what `save()` writes, so a temporary
override cannot end up in the file. `config.overrides()` lists the ones in effect, so a
settings page can show which values came from the environment.

`save()` writes the values but not the comments in the file. Keep explanations in docs
rather than in a file the app saves.

## Registry

Every swappable part has a `Registry` that maps a backend name to a class. Config then
picks one by name:

```toml
[memory]
backend = "sqlite"          # the one line to change

[memory.sqlite]             # options for that backend only
path = "data/memory.db"

[memory.files]              # kept, so switching back is one line too
directory = "data/memory/{agent}"
```

```python
from swapkit.memory import memories

store = memories.from_config(config.section("memory"), agent="planner")
```

- `from_config(section, **extra)` reads `backend`, and passes the table named after
  it as keyword options. `section` can also be just a name: `from_config("sqlite")`.
- `extra` keywords are passed on only if the backend takes them, and string extras
  fill `{name}` placeholders in the options, so `{agent}` above becomes `planner`.
- The new object is checked against the registry's interface, so a backend missing a
  method fails at start-up, not halfway through a request.
- An unknown name raises `RegistryError` listing the choices. A backend whose optional
  dependency is not installed raises `ImportError` when it is created; install the
  extra its package README names.

A backend gets into a registry in one of two ways:

- **Entry points**, for packages. They are read without importing anything, so a
  backend with heavy dependencies costs nothing until it is picked:

  ```toml
  [project.entry-points."swapkit.memory"]
  sqlite = "swapkit.memory.sqlite:SqliteMemory"
  ```

- **The `register` decorator**, for code in your app:

  ```python
  @memories.register("redis")
  class RedisMemory: ...
  ```

See [Adding a backend](../../docs/adding-a-backend.md) for the full steps and every
registry's group.

### For settings pages

```python
for backend in memories.describe():
    print(backend.name, backend.summary, backend.options)
# files   Markdown notes in a folder: easy to read, edit and back up by hand.  {'directory': 'data/memory', 'backups': 7}
# sqlite  Notes in a single SQLite database, searched with FTS5 (BM25).          {'path': 'data/memory.db', 'agent': 'default'}
```

`describe()` gives each backend's name, the first line of its docstring, and its
options with their defaults: enough to draw a drop-down and a form.
`describe(load=False)` lists the names without importing anything.

## LLM

The smallest possible interface, text in and text out, shared by memory consolidation,
the LLM judge in `eval`, and agents:

```python
class LLM(Protocol):
    def complete(self, prompt: str, system: str | None = None) -> str: ...
```

```python
from swapkit.core import llms

llm = llms.from_config(config.section("llm"))
print(llm.complete("Summarise this in one line: ...", system="Be brief."))
```

| backend | what it is | options |
|---|---|---|
| `anthropic` | the Anthropic Messages API | `model`, `api_key_env` (`ANTHROPIC_API_KEY`), `max_tokens` (1024), `timeout` |
| `openai_compat` | any OpenAI-compatible API: OpenAI, Ollama, OpenRouter, vLLM | `model`, `base_url` (OpenAI), `api_key_env` (`OPENAI_API_KEY`; `""` for none), `temperature` (0), `max_tokens`, `timeout` |
| `scripted` | returns fixed replies in order and records the prompts; offline | `replies` |
| `echo` | returns the prompt; for wiring tests | `prefix` |

```toml
[llm]
backend = "openai_compat"

[llm.openai_compat]
model = "llama3.2"                        # free and local with Ollama
base_url = "http://localhost:11434/v1"
api_key_env = ""
```

The two API backends use only the standard library, so no provider SDK is installed.
`model` has no default, so the config always says which model runs; leaving it out
fails when the LLM is created. Keys are read from the environment variable named in
`api_key_env`, never from the config file.

`swapkit.core.llm.extract_json(reply)` pulls the JSON object out of a model reply, even with
text or a code fence around it.

`ask_json(llm, prompt, check, system=None, attempts=2)` asks for JSON that `check` accepts.
`check` returns the result or raises `ValueError`, and its message is shown to the model on
the next try.

## Vault

Secrets in one JSON file only you can read, kept out of everything a model can see:

```python
from swapkit.core import Vault

vault = Vault("~/.config/myapp/vault.json", known={"BOT_TOKEN": "the bot's token"})
vault.set("MY_API_KEY", "...")
vault.load_into_environment()               # for the code that needs the key
subprocess.run(cmd, env=vault.clean_env())  # but not for a process a model can steer
vault.redact(text)                          # before text is saved, logged or shown
vault.protect_logs()                        # on every log line and traceback
```

`redact` removes stored values and anything shaped like a well-known key (OpenAI, GitHub,
Slack, AWS, Google, Telegram, JWTs, private keys, bearer tokens). It is a safety net, not a
guarantee: a key in an unfamiliar format that was never stored can slip through.
`redact_shapes(text)` does the shape part without a vault.

## Tests

```sh
uv run pytest packages/core
```
