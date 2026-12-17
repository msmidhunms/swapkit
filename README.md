# swapkit

[![CI](https://github.com/msmidhunms/swapkit/actions/workflows/ci.yml/badge.svg)](https://github.com/msmidhunms/swapkit/actions/workflows/ci.yml)
[![Python 3.14](https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**Building blocks for AI agents (memory, retrieval, evals, agent runtimes and voice), where
every part is swapped by changing one line of config.** Each part sits behind one small
interface. The app picks a backend by name in a settings file and never imports a backend
class, so moving from a folder of notes to SQLite, from keyword search to hybrid search,
or from a paid API to a free local model is a config change, not a code change.

<p align="center">
  <img src="docs/assets/architecture.svg" alt="A settings file picks each backend by name. core reads it, and its registry builds the chosen backend for each package. Changing memory from files to sqlite switches the store without touching the app." width="100%">
</p>

## Highlights

- **Seven packages, one pattern.** `core`, `chat`, `memory`, `rag`, `eval`, `agents` and
  `voice`, each installable on its own, with 39 backends between them.
- **Plugin architecture.** Backends are found through Python entry points and checked
  against a runtime protocol, so a third-party package adds a choice without editing
  swapkit. `describe()` lists every choice and its options for a settings screen.
- **Runs offline, for free.** Every part has a backend that needs no key and no download.
  The voice assistant uses local open models: Whisper for speech to text, Piper for
  speech, and optionally Ollama for replies.
- **Tested in isolation.** 127 tests run in about two seconds. CI tests each package with only
  its own dependencies installed, so a hidden cross-package dependency fails the build.
- **Safe by default.** Agent tools that act on the world need approval, and the default
  gate refuses. Memory redacts secrets before saving. Environment overrides are never
  written back to the settings file.

## See it run

Real output, from a MacBook with Apple Silicon.

**One app, backends switched from the command line.** The [demo app](examples/demo_app)
answers questions about these docs using six of the packages. The last line shows which
backends served the answer:

```console
$ SWAPKIT__MEMORY__BACKEND=sqlite SWAPKIT__RAG__BACKEND=bm25 uv run python app.py ask "Which embedder works offline?"
`rag` needs `core` and numpy. Everything works offline with the default `hashing`
embedder. For local neural embeddings, add the `local` extra, which installs
sentence-transformers and PyTorch, a large download:

(memory: sqlite, rag: bm25, llm: rule_based, runtime: single)
```

**The same app, scored.** `app.py eval` runs the retrieval and answer evaluators over a
[test set](examples/demo_app/testset.jsonl) and writes a report:

```text
| metric                     | mean  |
|----------------------------|-------|
| retrieval.hit_at_k         | 1.000 |
| retrieval.recall_at_k      | 1.000 |
| retrieval.mrr              | 0.917 |
| answer_match.item_coverage | 0.250 |
```

Retrieval finds the right passage every time. Answer coverage is low because the demo's
offline model returns a whole paragraph rather than writing an answer; the report makes
that visible, which is what it is for.

**A voice assistant on free local models.** [The voice demo](packages/voice/README.md)
chains Whisper, a gate, an agent with memory tools, and Piper. Speech to text takes about
a quarter of a second, on the CPU:

```text
[q2.wav]
  you    : Remember that my sister's birthday is on 9 March.
  reply  : Okay, I'll remember that.
  timing : hear 0.26s, think 0.00s, speak 0.05s

[q3.wav]
  you    : Hey computer, what did I tell you about my sister?
  reply  : You told me: my sister's birthday is on 9 March.
  timing : hear 0.32s, think 0.00s, speak 0.13s
```

Each package's README has its own demo with its real output.

## Packages

| package | what it does | interface | backends |
|---|---|---|---|
| [core](packages/core) | config, the backend registry, a small LLM interface | `Config`, `Registry`, `LLM` | anthropic, openai_compat, scripted, echo |
| [chat](packages/chat) | conversations with a model: sessions, tool calls, token counts | `Chat` | claude_cli, codex_cli, openai_compat, echo |
| [memory](packages/memory) | per-agent memory: save, search, consolidate | `MemoryStore` | files, sqlite |
| [rag](packages/rag) | ingest documents, retrieve passages | `Retriever`, `Embedder`, `Chunker` | bm25, dense, hybrid; hashing, sentence_transformers, openai_compat; paragraph, window |
| [eval](packages/eval) | score an app with several evaluators at once | `Evaluator` | retrieval, answer_match, classification, key_facts, banned_phrases, llm_judge, ragas |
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
from swapkit.core import load_config
from swapkit.memory import open_memory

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
`swapkit-core`) from the same repository.

```sh
uv add "swapkit-memory @ git+https://github.com/msmidhunms/swapkit#subdirectory=packages/memory"
```

Swap `memory` for any other package name in both places. The import is
`swapkit.memory`. For YAML config files, also
add `swapkit-core[yaml]` the same way (`#subdirectory=packages/core`).

Install with uv, not pip: the packages are not on PyPI, and pip does not know
that a dependency such as `swapkit-core` comes from the same repository.

## Guides and demos

- [Using swapkit from an app](docs/using-from-an-app.md): one settings file, a settings
  screen, deploying, and wiring the packages together.
- [Adding a backend](docs/adding-a-backend.md): write a class, give it a name, pick it
  in config, and run the contract tests.
- [Demo app](examples/demo_app): a small app built from six of the packages, where one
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
- **By hand, on macOS with Apple Silicon and Python 3.14**: `claude_cli` and `codex_cli`
  on real logins (see the [chat README](packages/chat/README.md#tests)); `faster_whisper` and
  `piper` (through the voice demo, on recorded speech); `speaker_id`'s library
  installs and imports; the `ragas` extra installs.
- **Not run yet**: the `anthropic` and `openai_compat` LLMs, the `ragas` metrics,
  `sentence_transformers` and `openai_compat` embeddings, and `speaker_id`'s voice
  matching. They follow their libraries' and APIs' documented interfaces but need a
  key, a running server, or a large download.

## License

MIT, see [LICENSE](LICENSE).
