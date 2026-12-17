"""memory: per-agent memory behind save / search / consolidate.

    from swapkit.memory import memories, open_memory

    store = open_memory(config.section("memory"), agent="planner")
    store.save("Prefers aisle seats", topic="travel")
    store.search("seat preference")

Backends: `files` (Markdown notes in a folder) and `sqlite` (one database file).
"""

from __future__ import annotations

from typing import Any

from swapkit.memory.base import Hit, MemoryStore, Note, NoteStore, Report, memories


def open_memory(section: dict[str, Any] | str, agent: str = "default") -> MemoryStore:
    """The store a config section picks, for one agent.

    Paths may contain `{agent}`, e.g. directory = "data/memory/{agent}", so every
    agent gets its own notes from one config.
    """
    return memories.from_config(section, agent=agent)


__all__ = ["Hit", "MemoryStore", "Note", "NoteStore", "Report", "memories", "open_memory"]
__version__ = "0.2.0"
