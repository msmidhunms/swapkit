"""Tools that give an agent its memory, for any store with save and search.

This module does not import memory: any object with `save(text, topic=...)`
and `search(query, k=...)` works, so agents and memory stay independent packages.
"""

from __future__ import annotations

from typing import Any

from swapkit.agents.base import Tool


def memory_tools(store: Any, k: int = 5) -> list[Tool]:
    def remember(fact: str, topic: str = "general") -> str:
        store.save(fact, topic=topic)
        return f"saved to {topic}"

    def recall(query: str) -> str:
        hits = store.search(query, k=k)
        if not hits:
            return "nothing found"
        return "\n".join(f"- [{h.topic}] {h.text}" for h in hits)

    return [
        Tool(
            "remember",
            "Save one lasting fact about the user or the work.",
            remember,
            {"fact": "str", "topic": "lowercase-with-hyphens"},
        ),
        Tool("recall", "Find saved facts that match a query.", recall, {"query": "str"}),
    ]
