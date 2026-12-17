# Demo app: one settings file picks every backend

A small app that answers questions about swapkit's own documentation. It uses all six
packages and never names a backend class: [settings.toml](settings.toml) picks each
one, so every part can be swapped without touching [app.py](app.py).

- **rag** indexes the main README, the guides and every package README.
- **agents** runs an assistant with a `search_docs` tool.
- **memory** keeps every question asked.
- **eval** scores the app on [testset.jsonl](testset.jsonl).
- **voice** gives it a spoken front end.
- **core** loads the settings and picks each backend.

It runs offline with no key: the model is a small rule-based stand-in (see below).

```sh
uv sync --all-packages                    # from the repo root
cd examples/demo_app
uv run python app.py backends             # every part, its current choice and the others
uv run python app.py ask "How do environment variables override settings?"
uv run python app.py eval                 # scores testset.jsonl, writes data/eval-report/
uv run python app.py voice                # one voice turn
```

## Switching a backend

Any of these three, with no code change:

1. **Edit one line** of `settings.toml`, for example `backend = "sqlite"` under
   `[memory]`.
2. **Save it the way a Settings tab would**:
   `uv run python app.py set memory.backend sqlite`. This rewrites `settings.toml`
   without its comments; `git checkout settings.toml` brings them back. To leave the
   committed file alone, copy it and pass `--settings my-settings.toml`.
3. **Override it for one run**:
   `SWAPKIT__MEMORY__BACKEND=sqlite uv run python app.py ask "..."`. The file is not
   changed.

`backends` shows what a Settings tab would draw: each part's current choice, marked
with `*`, and the alternatives, from each registry's `describe()`.

The answer line ends with the backends that produced it, such as
`(memory: sqlite, rag: bm25, llm: rule_based, runtime: single)`, so you can see a
switch take effect.

## The offline model

`settings.toml` picks `backend = "rule_based"` under `[llm]`. That model is not part of
swapkit: `app.py` registers it itself with `@llms.register("rule_based")`, to show that
an app can add a backend of its own to any registry. It calls the search tool once and
answers with the prose paragraph that shares the most words with the question. That
is enough to show every part working, but it is not a real model: answers are whole
paragraphs and sometimes miss.

For real answers, change `[llm]`:

- **Free and local**: `backend = "openai_compat"` uses Ollama (install it from
  [ollama.com](https://ollama.com), then `ollama pull llama3.2`). The options are
  already in `settings.toml`.
- **Anthropic**: `backend = "anthropic"` with `ANTHROPIC_API_KEY` set.

With a real model, you can also add `"llm_judge"` to `[evals] backends`.

## The voice command

`voice` runs one turn through the configured voice stages. It feeds in a one-second test
tone in place of a microphone recording, so it uses the `scripted` speech-to-text, which
"hears" the sentence in `[voice.stt.scripted]`. The wake-phrase gate checks that the
sentence starts with "hey computer", and the app answers the rest of it. For a voice
assistant you can talk to, see the [voice demo](../../packages/voice/examples/demo.py).

## Tests

```sh
uv run pytest test_demo_app.py     # from this folder
uv run pytest examples             # or from the repo root
```

[test_demo_app.py](test_demo_app.py) runs the app with each memory store and each
retriever, checks that an environment override leaves the file unchanged, and runs
`eval` and `voice`.
