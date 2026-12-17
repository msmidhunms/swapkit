# swapkit

Building blocks for AI agents where every part can be swapped by changing one line of
config. Each package lives in `packages/` and can be installed on its own.

| package | what it does | status |
|---|---|---|
| [core](packages/core) | config loading, the backend registry, a small LLM interface | ready |
| [memory](packages/memory) | per-agent memory: save, search, consolidate (`files`, `sqlite`) | ready |
| [rag](packages/rag) | ingest and retrieve: `bm25`, `dense`, `hybrid` retrievers, swappable embedders and chunkers | ready |
| [agents](packages/agents) | agent runtimes (`single`, `handoff`), tools and approval gates | ready |
| [eval](packages/eval) | one runner, many evaluators: `retrieval`, `answer_match`, `llm_judge`, `ragas` | ready |
| [voice](packages/voice) | one voice turn: speech to text, a gate (owner, wake phrase, loudness), your reply, text to speech | ready |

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

## Guides

- [Using swapkit from an app](docs/using-from-an-app.md): one settings file, a settings
  screen, deploying, and wiring the packages together.
- [Adding a backend](docs/adding-a-backend.md): write a class, give it a name, pick it
  in config, and run the contract tests.
- [Demo app](examples/demo_app): a small app built from all six packages, where one
  settings file picks every backend.
- Each package's README covers its interface, config options and a demo.

## Development

```sh
uv run pytest                  # tests for every package
uv run pytest packages/memory  # one package
uv run ruff check packages     # lint
```

## License

MIT, see [LICENSE](LICENSE).
