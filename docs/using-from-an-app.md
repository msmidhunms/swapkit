# Using swapkit from an app

An app installs only the packages it needs, straight from GitHub, and picks every
backend in one settings file.

## Install

```sh
uv add "swapkit-memory @ git+https://github.com/msmidhunms/swapkit#subdirectory=packages/memory"
uv add "swapkit-rag @ git+https://github.com/msmidhunms/swapkit#subdirectory=packages/rag"
```

uv fetches `swapkit-core` and any other swapkit package a package depends on from the same
repository. Extras go before the `@`: `"swapkit-rag[local] @ git+..."`. To pin a version, add a
tag or commit before the `#`: `git+https://github.com/msmidhunms/swapkit@v0.2.0#...`.

Use uv rather than pip: the packages are not on PyPI, and pip does not know
that a dependency such as `swapkit-core` comes from the same repository.

## The pattern

1. **Keep one settings file.** Each part has a `backend` line and a table of options
   per backend.
2. **Build each part from its section**, with the package's `open_*` helper or its
   registry's `from_config`. The app never imports a backend class, so changing a
   backend never changes app code.
3. **A settings screen** lists `registry.describe()` for each part, shows
   `config.get(...)` as the current choice, and saves a change with `config.set(...)`
   and `config.save()`.
4. **Rebuild the part after a change**, or restart. Nothing else in the app changes.

```toml
# settings.toml
[memory]
backend = "files"

[memory.files]
directory = "data/memory/{agent}"

[memory.sqlite]
path = "data/memory.db"

[rag]
backend = "hybrid"

[llm]
backend = "anthropic"

[llm.anthropic]
model = "claude-haiku-5-5"
```

```python
from swapkit.core import llms, load_config
from swapkit.memory import memories, open_memory
from swapkit.rag import open_rag

config = load_config("settings.toml")
llm = llms.from_config(config.section("llm"))
notes = open_memory(config.section("memory"), agent="helper")
search = open_rag(config.section("rag"))

# a settings tab
choices = [backend.name for backend in memories.describe()]  # ["files", "sqlite"]
current = config.get("memory.backend")                       # "files"
config.set("memory.backend", "sqlite")
config.save()
notes = open_memory(config.section("memory"), agent="helper")  # rebuilt with the new choice
```

## Deploying

An environment variable overrides one value without editing the file, which suits
containers and CI:

```sh
SWAPKIT__MEMORY__BACKEND=sqlite uv run python app.py
```

API keys never go in the settings file: the LLM and embedding backends read them from
the environment variable named in their `api_key_env` option.

## Wiring the parts together

The packages do not import each other; they meet in your app through small functions:

- **Agents with memory**: `agents.memory_tools(store)` turns any memory store into
  `remember` and `recall` tools.
- **Agents with search**: wrap `rag.retrieve` in a `@tool` function.
- **Voice with an agent**: pass `respond=lambda text: runtime.run(text, team).answer`
  to `open_voice`.
- **Evaluating the app**: give `eval`'s runner an `answer` function that calls your
  app, and the same test set measures every backend choice.

[examples/demo_app](../examples/demo_app) is a complete app built this way, from six of the
packages. The [voice demo](../packages/voice/examples/demo.py) wires voice, agents and
memory together into an assistant you can talk to.
