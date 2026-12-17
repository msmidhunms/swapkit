"""Memory demo: the same code against both stores, picked by one config line.

    uv run python packages/memory/examples/demo.py            # notes go to a temporary folder
    uv run python packages/memory/examples/demo.py data/demo  # or keep them in a folder

Offline: consolidation uses a scripted LLM, so no API key is needed.
"""

import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

from swapkit.core.llm import ScriptedLLM
from swapkit.memory import open_memory

root = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="memory-demo-"))
yesterday = (date.today() - timedelta(days=1)).isoformat()

config = {
    "backend": "files",  # the one line to change: "files" or "sqlite"
    "files": {"directory": str(root / "files" / "{agent}")},
    "sqlite": {"path": str(root / "memory.db")},
}

# the merge an LLM would propose: fold "drinks-2" into "drinks"
plan = (
    '{"write": [{"name": "drinks", "summary": "What they drink",'
    ' "content": "Likes green tea, no sugar\\n"}], "delete": ["drinks-2"]}'
)

for backend in ("files", "sqlite"):
    config["backend"] = backend
    print(f"\n=== backend = {backend!r} ===")
    store = open_memory(config, agent="assistant")

    store.save("Prefers aisle seats", topic="travel", summary="Travel preferences")
    store.save("Flies from Hyderabad", topic="travel")
    store.save("Allergic to peanuts", topic="health")
    store.save(f"In Lisbon this week (expires: {yesterday})", topic="trip")
    store.save("Likes tea", topic="drinks")
    store.save("Likes green tea, no sugar", topic="drinks-2")
    store.save("api key sk-abcdefghijklmnopqrstuvwxyz123456", topic="keys")

    print("topics:", store.topics())
    print("travel note:", store.read("travel").splitlines())
    print("keys note:", store.read("keys").strip())
    for query in ("peanut allergy", "where do they fly from", "seat"):
        hits = store.search(query, k=1)
        print(f"search {query!r}:", f"{hits[0].topic}: {hits[0].text}" if hits else "nothing")

    report = store.consolidate(llm=ScriptedLLM([plan]))
    print(
        f"consolidate: {report.expired_lines} expired line(s) dropped, "
        f"notes {report.notes_before} -> {report.notes_after}, "
        f"llm plan applied: {report.consolidated}"
    )
    print("topics now:", store.topics())
    print("drinks note:", store.read("drinks").strip())

    other = open_memory(config, agent="planner")
    print("planner agent's topics:", other.topics(), "(each agent has its own notes)")

    for opened in (store, other):
        if hasattr(opened, "close"):
            opened.close()

print(f"\nfiles store index ({root / 'files' / 'assistant' / 'index.md'}):")
print((root / "files" / "assistant" / "index.md").read_text(), end="")
print(f"\nnotes kept in {root}")
