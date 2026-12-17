# swapkit

[![CI](https://github.com/msmidhunms/swapkit/actions/workflows/ci.yml/badge.svg)](https://github.com/msmidhunms/swapkit/actions/workflows/ci.yml)
[![Python 3.14](https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Building blocks for AI agents (memory, retrieval, evals, agent runtimes and voice), each
behind one small interface, with backends you pick in a settings file. Change one line of
config and the app runs on another memory store, retriever, evaluator, agent runtime or
speech engine, with no code change. Each package lives in `packages/` and can be
installed on its own.

```mermaid
flowchart LR
    subgraph app["Your app"]
        settings["settings.toml<br/>backend = &quot;...&quot; per part"]
        code["app code<br/>(never names a backend)"]
    end

    subgraph core["core"]
        config["Config<br/>file + SWAPKIT__* env overrides"]
        registry["Registry<br/>name → backend, via entry points"]
        llm["LLM<br/>anthropic · openai_compat · scripted · echo"]
    end

    subgraph parts["Packages, one interface each"]
        memory["memory<br/>MemoryStore<br/>files · sqlite"]
        rag["rag<br/>Retriever · Embedder · Chunker<br/>bm25 · dense · hybrid"]
        eval["eval<br/>Evaluator<br/>retrieval · answer_match · llm_judge · ragas"]
        agents["agents<br/>Runtime · ApprovalGate<br/>single · handoff"]
        voice["voice<br/>SpeechToText · SpeakerGate · TextToSpeech<br/>faster_whisper · wake_phrase · piper"]
    end

    settings --> config
    code --> config
    config -->|section| registry
    registry -->|from_config| memory & rag & eval & agents & voice
    llm -.-> eval & agents & memory
```

## Packages

| package | what it does | interface | backends |
|---|---|---|---|
| [core](packages/core) | config, the backend registry, a small LLM interface | `Config`, `Registry`, `LLM` | anthropic, openai_compat, scripted, echo |
| [memory](packages/memory) | per-agent memory: save, search, consolidate | `MemoryStore` | files, sqlite |
| [rag](packages/rag) | ingest documents, retrieve passages | `Retriever`, `Embedder`, `Chunker` | bm25, dense, hybrid; hashing, sentence_transformers, openai_compat; paragraph, window |
| [eval](packages/eval) | score an app with several evaluators at once | `Evaluator` | retrieval, answer_match, llm_judge, ragas |
| [agents](packages/agents) | agents that call tools, with approval gates | `Runtime`, `ApprovalGate` | single, handoff; deny, allowlist, console, auto |
| [voice](packages/voice) | one voice turn: hear, decide, reply, speak | `SpeechToText`, `SpeakerGate`, `TextToSpeech` | faster_whisper, scripted; allow_all, loudness, wake_phrase, speaker_id; piper, silence |

Every package has a backend that runs offline with no model and no key, so every test
runs in CI in a few seconds.

## How switching works

```toml
# settings.toml
[memory]
backend = "files"              # change to "sqlite": that is the whole switch

[memory.files]
directory = "data/memory/{agent}"

[memory.sqlite]
path = "data/memory.db"
```

```python
from core import load_config
from memory import open_memory

config = load_config("settings.toml")
notes = open_memory(config.section("memory"), agent="helper")
```

Each package registers its backends by name through Python entry points, so an installed
package, or an app with `@memories.register("redis")`, adds a choice without changing
anything here. `registry.describe()` lists every choice with its options, which is what a
settings screen needs. An environment variable such as `SWAPKIT__MEMORY__BACKEND=sqlite`
overrides the file for one run or one deployment.

## Installation

You need **Python 3.14** and **[uv](https://docs.astral.sh/uv/)**.

```sh
# macOS
brew install uv            # or: curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.14     # if you don't have it yet
```

### Work on swapkit itself

```sh
git clone https://github.com/msmidhunms/swapkit.git
cd swapkit
uv sync --all-packages     # every package, plus pytest and ruff
uv run pytest              # run all tests
```

Optional extras, such as the voice models, are left out unless you ask for them:
`uv sync --all-packages --extra whisper --extra piper`. Each package's README lists its
extras. A later sync without the `--extra` flags removes them again.

### Use a package in your own project

Add the package straight from GitHub. uv fetches the packages it depends on (such as
`core`) from the same repository.

```sh
uv add "memory @ git+https://github.com/msmidhunms/swapkit#subdirectory=packages/memory"
```

Swap `memory` for any other package name in both places. For YAML config files, also
add `core[yaml]` the same way (`#subdirectory=packages/core`).

Install with uv, not pip: the packages are not on PyPI, and pip would look up a
dependency such as `core` there and install an unrelated package with the same name.

## Guides and demos

- [Using swapkit from an app](docs/using-from-an-app.md): one settings file, a settings
  screen, deploying, and wiring the packages together.
- [Adding a backend](docs/adding-a-backend.md): write a class, give it a name, pick it
  in config, and run the contract tests.
- [Demo app](examples/demo_app): a small app built from all six packages, where one
  settings file picks every backend.
- [Voice assistant](packages/voice/examples/demo.py): talk to it through the microphone,
  with free local models (Whisper and Piper).
- Each package's README covers its interface, config options and an offline demo.

## Development

```sh
uv run pytest                  # every package and the demo app, offline
uv run pytest packages/memory  # one package
uv run ruff check . && uv run ruff format --check .
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs on every push and pull
request:

- **lint**: `ruff check` and `ruff format --check`.
- **test**: each package on its own, with only its own dependencies installed, so a
  package that quietly relies on another one's dependency fails.
- **demo**: the demo app's tests.

## What is and is not tested

- **In CI**: every package with its offline backends, and the demo app.
- **By hand, on macOS with Apple Silicon and Python 3.14**: `faster_whisper` and
  `piper` (through the voice demo, on recorded speech); `speaker_id`'s library
  installs and imports; the `ragas` extra installs.
- **Not run yet**: the `anthropic` and `openai_compat` LLMs, the `ragas` metrics,
  `sentence_transformers` and `openai_compat` embeddings, and `speaker_id`'s voice
  matching. They follow their libraries' and APIs' documented interfaces but need a
  key, a running server, or a large download.

## License

MIT, see [LICENSE](LICENSE).
