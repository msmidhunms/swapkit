# Adding a backend

A new backend is one class with the interface's methods, and one line that gives it a
name. No other code changes: config picks it like any built-in one.

## 1. Write the class

It needs only the methods of the interface. It does not inherit from anything.

```python
# my_package/memory.py
class RedisMemory:
    """Notes in Redis, one hash per agent."""

    def __init__(self, url: str = "redis://localhost:6379/0", agent: str = "default"):
        ...

    def save(self, text, topic="general", summary="", replace=False): ...
    def search(self, query, k=5): ...
    def consolidate(self, today=None, llm=None): ...
```

- The first line of the docstring is the summary `describe()` gives a settings page.
- The `__init__` arguments and their defaults are its options, set in config.
- Import heavy libraries inside `__init__`, not at the top of the file, so the backend
  costs nothing until someone picks it.

## 2. Give it a name

From a separate package, add an entry point in that package's `pyproject.toml`, under
the registry's group:

```toml
[project.entry-points."swapkit.memory"]
redis = "my_package.memory:RedisMemory"
```

Inside an app, the decorator is enough:

```python
from memory import memories

@memories.register("redis")
class RedisMemory: ...
```

| registry | entry point group | interface (methods to write) |
|---|---|---|
| `core.llms` | `swapkit.llm` | `LLM`: `complete` |
| `memory.memories` | `swapkit.memory` | `MemoryStore`: `save`, `search`, `consolidate` |
| `rag.retrievers` | `swapkit.rag` | `Retriever`: `ingest`, `retrieve` |
| `rag.embedders` | `swapkit.rag.embedders` | `Embedder`: `name`, `embed_documents`, `embed_query` |
| `rag.chunkers` | `swapkit.rag.chunkers` | `Chunker`: `split` |
| `eval.evaluators` | `swapkit.evals` | `Evaluator`: `name`, `evaluate` |
| `agents.runtimes` | `swapkit.agents.runtimes` | `Runtime`: `run` |
| `agents.gates` | `swapkit.agents.approval` | `ApprovalGate`: `approve` |
| `voice.stt` | `swapkit.voice.stt` | `SpeechToText`: `transcribe` |
| `voice.tts` | `swapkit.voice.tts` | `TextToSpeech`: `synthesize` |
| `voice.gates` | `swapkit.voice.gate` | `SpeakerGate`: `accept` |

Each package's README describes its interface in detail.

## 3. Pick it in config

```toml
[memory]
backend = "redis"

[memory.redis]
url = "redis://cache:6379/1"
```

When the backend is created, it is checked against the interface, so a missing method
fails at start-up with a clear error.

## 4. Run the contract tests

Each package's tests are written against the interface, not against one backend. In
this repo, add the new name to the test fixture's `params` and its options to the
fixture's config, and the same tests run against it. For memory, that is the `store`
fixture in [`packages/memory/tests/test_memory.py`](../packages/memory/tests/test_memory.py).
