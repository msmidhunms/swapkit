"""The memory interface and what every store shares.

A store keeps one agent's notes. A note is a topic name, a one-line summary and
text with one fact per line. Three methods are the whole contract:

    save(text, topic="general", summary="", replace=False)   add facts (or replace a note)
    search(query, k=5) -> list[Hit]                           best-matching lines, best first
    consolidate(today=None, llm=None) -> Report               nightly tidy-up

Stores here also offer `topics`, `read`, `delete`, `index`, `notes` and `fingerprint`
(the `NoteStore` protocol), which agent tools such as "read a note" use. A store that
cannot list topics, such as a pure vector database, only needs the three methods.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Protocol, runtime_checkable

from swapkit.core import LLM, Registry

TOPIC = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
NOTE_MAX_CHARS = 8000
MAX_NOTES = 200
SUMMARY_MAX_CHARS = 150

# shapes of common secret keys; saved text never keeps them (a safety net, not a guarantee)
SECRET_SHAPES = re.compile(
    r"\bsk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"
    r"|xox[abprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}"
    r"|\b\d{8,10}:[A-Za-z0-9_-]{35}\b|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
    r"|(?i:bearer)\s+[A-Za-z0-9._~+/=-]{24,}"
)
SECRET_MARKER = "[secret removed]"


@dataclass(frozen=True)
class Note:
    topic: str
    summary: str
    content: str
    modified: date


@dataclass(frozen=True)
class Hit:
    topic: str
    text: str
    score: float
    modified: date


@dataclass
class Report:
    """What one consolidation did."""

    expired_lines: int = 0
    notes_before: int = 0
    notes_after: int = 0
    chars_before: int = 0
    chars_after: int = 0
    consolidated: bool = False  # True if an LLM plan was applied
    problem: str = ""  # why a plan was not applied, if it was not


@runtime_checkable
class MemoryStore(Protocol):
    def save(self, text: str, topic: str = "general", summary: str = "", replace: bool = False):
        """Append `text` to the note `topic` (or replace the note), creating it if needed."""
        ...

    def search(self, query: str, k: int = 5) -> list[Hit]:
        """The `k` best-matching lines across all notes, best first."""
        ...

    def consolidate(self, today: date | None = None, llm: LLM | None = None) -> Report:
        """Drop expired lines and, given an LLM, merge duplicates and fix contradictions."""
        ...


@runtime_checkable
class NoteStore(MemoryStore, Protocol):
    def save(
        self,
        text: str,
        topic: str = "general",
        summary: str = "",
        replace: bool = False,
        modified: date | None = None,
    ):
        """As in MemoryStore. `modified` dates the note, e.g. when importing; default today."""
        ...

    def topics(self) -> list[str]: ...
    def read(self, topic: str) -> str: ...
    def delete(self, topic: str) -> None: ...
    def index(self) -> str:
        """One line per note: what an agent is shown at the start of a session."""
        ...

    def notes(self) -> list[Note]: ...
    def fingerprint(self) -> str:
        """Changes whenever any note or summary changes."""
        ...


memories: Registry[MemoryStore] = Registry("memory", protocol=MemoryStore)


def check_topic(topic: str) -> str:
    if not TOPIC.fullmatch(topic):
        raise ValueError("topics use lowercase letters, digits and hyphens, up to 64")
    return topic


def redact(text: str) -> str:
    return SECRET_SHAPES.sub(SECRET_MARKER, text)


def one_line(summary: str) -> str:
    return redact(" ".join(summary.split()))[:SUMMARY_MAX_CHARS]


def merged_content(old: str | None, text: str, replace: bool) -> str:
    text = redact(text.strip())
    if replace or not old:
        content = text + "\n"
    else:
        content = old.rstrip("\n") + "\n" + text + "\n"
    if len(content) > NOTE_MAX_CHARS:
        raise ValueError(f"note would be {len(content)} characters; the limit is {NOTE_MAX_CHARS}")
    return content


def default_summary(text: str) -> str:
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return one_line(first.lstrip("-* "))
