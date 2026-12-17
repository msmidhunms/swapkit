# memory

Per-agent memory behind one small interface: `save`, `search`, `consolidate`.
Two stores ship with it, and config picks one:

| store | keeps notes in | search | good for |
|---|---|---|---|
| `files` | a folder of Markdown files plus `index.md` | offline TF-IDF over words and letter trigrams | reading and editing notes by hand, git, backups |
| `sqlite` | one SQLite file, one table per agent | SQLite full-text search (FTS5, BM25) | one file to copy, several processes, many agents |

Switching stores is one line of config; your code stays the same.

## Installation

See [Installation](../../README.md#installation) in the main README. In short:

```sh
# inside a clone of swapkit
uv sync --all-packages

# or in your own project
uv add "swapkit-memory @ git+https://github.com/msmidhunms/swapkit#subdirectory=packages/memory"
```

`swapkit-memory` needs only `swapkit-core` and the Python standard library.

## Quick start

```python
from swapkit.memory import open_memory

store = open_memory(
    {"backend": "files", "files": {"directory": "data/memory/{agent}"}},
    agent="assistant",
)

store.save("Prefers aisle seats", topic="travel", summary="Travel preferences")
store.save("Flies from Hyderabad", topic="travel")   # appends to the same note

for hit in store.search("seat preference"):
    print(hit.topic, hit.text, hit.score)
```

## How it works

A **note** is a topic name, a one-line summary, and text with **one fact per line**.
Search returns lines, not whole notes, so an agent gets only the facts that match.

- Topic names use lowercase letters, digits and hyphens (up to 64), such as `travel`
  or `work-projects`.
- A note can hold up to 8,000 characters, and a store up to 200 notes.
- Text that looks like a secret (API keys, tokens, private keys) is replaced with
  `[secret removed]` before it is saved. This is a safety net, not a guarantee.

## Using it from config

Put a `[memory]` section in your settings file:

```toml
# settings.toml
[memory]
backend = "files"                        # the one line to change: "files" or "sqlite"

[memory.files]
directory = "data/memory/{agent}"        # {agent} gives each agent its own folder

[memory.sqlite]
path = "data/memory.db"                  # one file; each agent gets its own table
```

```python
from swapkit.core import load_config
from swapkit.memory import open_memory

config = load_config("settings.toml")
store = open_memory(config.section("memory"), agent="planner")
```

Options for the store you are not using stay in the file, so switching back is the
same one-line change. An environment variable overrides the file without editing it:

```sh
SWAPKIT__MEMORY__BACKEND=sqlite uv run python app.py
```

## The interface

Every store has these three methods (the `MemoryStore` protocol):

```python
store.save(text, topic="general", summary="", replace=False)
store.search(query, k=5) -> list[Hit]          # Hit(topic, text, score, modified)
store.consolidate(today=None, llm=None) -> Report
```

- `save` appends `text` to the note `topic`, creating it if needed. `replace=True`
  overwrites the note. `summary` is the note's line in the index; if you leave it
  out, the first line of the note is used.
- `search` returns the `k` best-matching lines, best first. Among close matches the
  newer line ranks higher, so an update beats what it replaced.
- `consolidate` is the nightly tidy-up (see below).

Both stores also have these (the `NoteStore` protocol), for agent tools such as
"read a note":

```python
store.topics() -> list[str]
store.read(topic) -> str        # KeyError if there is no such note
store.delete(topic)             # KeyError if there is no such note
store.index() -> str            # one line per note, shown to an agent at session start
store.notes() -> list[Note]     # topic, summary, content and modified date
store.fingerprint() -> str      # changes whenever a note or summary changes
```

Their `save` also takes `modified=date(...)`, which keeps a note's old date when you
import it from somewhere else.

## Consolidation

Run `consolidate` once a day, from a scheduled job.

1. **Expiry.** A line ending in `(expires: YYYY-MM-DD)` is dropped once that date has
   passed. A note left empty is deleted.

   ```python
   store.save("In Lisbon this week (expires: 2026-12-24)", topic="trip")
   ```

2. **LLM tidy-up (optional).** Given an LLM, the store asks it to merge duplicate
   notes, keep the newer of two contradicting facts, and drop obsolete ones. The
   model replies with a JSON plan, which is checked and then applied all at once or
   not at all. If the plan is invalid, would delete every note, or the notes changed
   meanwhile, only the expiry step is applied.

```python
from swapkit.core import llms

llm = llms.from_config({"backend": "anthropic", "anthropic": {"model": "claude-haiku-5-5"}})
report = store.consolidate(llm=llm)
print(report.expired_lines, report.notes_before, report.notes_after, report.consolidated)
print(report.problem)   # why the LLM plan was not applied, if it was not
```

The `files` store backs up its notes to `.backups/` before each consolidation and
keeps the last 7.

## Several agents

`{agent}` in a path is filled from `open_memory(..., agent=...)`, so one config gives
every agent its own notes:

```python
planner = open_memory(config.section("memory"), agent="planner")
worker = open_memory(config.section("memory"), agent="worker")
planner.save("Deadline is Friday", topic="project")
worker.topics()   # [] — the worker can't see the planner's notes
```

With `sqlite`, all agents share one file, with one table each. Names that differ in any
way, including case, are different agents.

Up to 0.1.0, `sqlite` gave names such as `trip-a` and `trip_a` the same table. Names made
only of `a-z` and `0-9` keep their notes. Any other name starts with an empty table in
0.2.0; its old notes are still in the file, in the table `notes_trip_a`.

## Adding your own store

Any class with `save`, `search` and `consolidate` works. Register it in your app:

```python
from swapkit.memory import memories

@memories.register("redis")
class RedisMemory:
    def __init__(self, url: str = "redis://localhost"): ...
    def save(self, text, topic="general", summary="", replace=False): ...
    def search(self, query, k=5): ...
    def consolidate(self, today=None, llm=None): ...
```

Or, from a separate package, declare it as an entry point in that package's
`pyproject.toml`:

```toml
[project.entry-points."swapkit.memory"]
redis = "my_package.redis_memory:RedisMemory"
```

Then `backend = "redis"` picks it. To check a new store, run the tests in
[`tests/test_memory.py`](tests/test_memory.py) against it: add its name to the
`store` fixture's `params` and its options to the fixture's `section`.

## Demo

[`examples/demo.py`](examples/demo.py) runs the same code against both stores,
offline. A scripted LLM stands in for the real one, so no API key is needed.

```sh
uv run python packages/memory/examples/demo.py             # notes go to a temporary folder
uv run python packages/memory/examples/demo.py data/demo   # or keep them in a folder
```

It saves a few notes, reads them back, searches, consolidates (one expired line and
one merge), and shows that a second agent starts empty.

Output on macOS:

```text
=== backend = 'files' ===
topics: ['drinks', 'drinks-2', 'health', 'keys', 'travel', 'trip']
travel note: ['Prefers aisle seats', 'Flies from Hyderabad']
keys note: api key [secret removed]
search 'peanut allergy': health: Allergic to peanuts
search 'where do they fly from': nothing
search 'seat': travel: Prefers aisle seats
consolidate: 1 expired line(s) dropped, notes 6 -> 4, llm plan applied: True
topics now: ['drinks', 'health', 'keys', 'travel']
drinks note: Likes green tea, no sugar
planner agent's topics: [] (each agent has its own notes)

=== backend = 'sqlite' ===
topics: ['drinks', 'drinks-2', 'health', 'keys', 'travel', 'trip']
travel note: ['Prefers aisle seats', 'Flies from Hyderabad']
keys note: api key [secret removed]
search 'peanut allergy': health: Allergic to peanuts
search 'where do they fly from': travel: Flies from Hyderabad
search 'seat': travel: Prefers aisle seats
consolidate: 1 expired line(s) dropped, notes 6 -> 4, llm plan applied: True
topics now: ['drinks', 'health', 'keys', 'travel']
drinks note: Likes green tea, no sugar
planner agent's topics: [] (each agent has its own notes)

files store index (<temp folder>/files/assistant/index.md):
- [drinks](notes/drinks.md) — What they drink
- [health](notes/health.md) — Allergic to peanuts
- [keys](notes/keys.md) — api key [secret removed]
- [travel](notes/travel.md) — Travel preferences

notes kept in <temp folder>
```

`<temp folder>` is a new temporary folder on each run, unless you pass one.

The two stores search differently. For "where do they fly from", the `files` store
ignores common words like "from" and finds "fly" too weak a match for "Flies", so it
returns nothing. `sqlite` matches any word of the query, so "from" alone finds
"Flies from Hyderabad".

## Tests

```sh
uv run pytest packages/memory
```

The same tests run against both stores.
