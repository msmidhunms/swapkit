"""Notes in one SQLite file, with full-text search.

The same notes model as `files`, kept in a database instead of a folder: one file
to copy, safe to share between processes, and searched with SQLite's FTS5 index
(BM25 ranking) when the Python build has it. Without FTS5 it falls back to the
same offline line search that `files` uses.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from datetime import date
from pathlib import Path

from swapkit.memory.base import (
    MAX_NOTES,
    Hit,
    Note,
    check_topic,
    default_summary,
    merged_content,
    one_line,
    redact,
)
from swapkit.memory.consolidate import Consolidating, MemoryChanged
from swapkit.memory.search import lines_of, search_notes

WORD = re.compile(r"[A-Za-z0-9]+")
SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
    topic TEXT PRIMARY KEY,
    summary TEXT NOT NULL,
    content TEXT NOT NULL,
    modified TEXT NOT NULL
);
"""


class SqliteMemory(Consolidating):
    """Notes in a single SQLite database, searched with FTS5 (BM25)."""

    def __init__(self, path: str = "data/memory.db", agent: str = "default"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.agent = agent  # one database can hold the notes of many agents
        self.db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self.db.executescript(SCHEMA.replace("notes (", f"{self._table} ("))
        self.fts = self._try_fts()

    @property
    def _table(self) -> str:
        # "trip-a" -> "notes_trip_2d_a": no two agents share a table, and none can be named like
        # another's search tables ("notes_trip_fts", "notes_trip_fts_data", ...)
        return "notes_" + re.sub(r"[^a-z0-9]", lambda c: f"_{ord(c[0]):x}_", self.agent)

    def _try_fts(self) -> bool:
        try:
            self.db.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS {self._table}_fts USING fts5(topic, line)"
            )
            return True
        except sqlite3.OperationalError:
            return False

    # --------------------------------------------------------------- interface
    def save(
        self,
        text: str,
        topic: str = "general",
        summary: str = "",
        replace: bool = False,
        modified: date | None = None,
    ):
        check_topic(topic)
        with self._transaction():
            row = self.db.execute(
                f"SELECT content, summary FROM {self._table} WHERE topic = ?", (topic,)
            ).fetchone()
            if row is None and len(self.topics()) >= MAX_NOTES:
                raise ValueError(f"limit of {MAX_NOTES} notes reached; delete or merge some")
            content = merged_content(row[0] if row else None, text, replace)
            summary = summary or (row[1] if row else "") or default_summary(content)
            self._write(topic, content, summary, modified)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if not self.fts:
            return search_notes(self.notes(), query, k)
        words = [w for w in WORD.findall(query) if len(w) > 1]
        if not words:
            return []
        match = " OR ".join(f'"{w}"*' for w in words)
        rows = self.db.execute(
            f"SELECT f.topic, f.line, bm25({self._table}_fts) AS rank, n.modified "
            f"FROM {self._table}_fts f JOIN {self._table} n ON n.topic = f.topic "
            f"WHERE {self._table}_fts MATCH ? ORDER BY rank LIMIT ?",
            (match, k),
        ).fetchall()
        # bm25() is lower-is-better and negative; report a positive score
        return [Hit(t, line, round(-rank, 3), date.fromisoformat(m)) for t, line, rank, m in rows]

    def topics(self) -> list[str]:
        rows = self.db.execute(f"SELECT topic FROM {self._table} ORDER BY topic")
        return [r[0] for r in rows]

    def read(self, topic: str) -> str:
        row = self.db.execute(
            f"SELECT content FROM {self._table} WHERE topic = ?", (check_topic(topic),)
        ).fetchone()
        if row is None:
            raise KeyError(f"no note named {topic}")
        return row[0]

    def delete(self, topic: str) -> None:
        with self._transaction():
            self._delete(topic)

    def index(self) -> str:
        rows = self.db.execute(f"SELECT topic, summary FROM {self._table} ORDER BY topic")
        return "".join(f"- [{t}] — {s}\n" for t, s in rows)

    def close(self) -> None:
        self.db.close()

    # ------------------------------------------------------ for consolidation
    def notes(self) -> list[Note]:
        rows = self.db.execute(
            f"SELECT topic, summary, content, modified FROM {self._table} ORDER BY topic"
        )
        return [Note(t, s, c, date.fromisoformat(m)) for t, s, c, m in rows]

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for note in self.notes():
            digest.update(f"\0{note.topic}\0{note.summary}\0{note.content}".encode())
        return digest.hexdigest()

    def apply(self, writes, deletes, expect=None, allow_empty=False) -> None:
        with self._transaction():
            if expect is not None and self.fingerprint() != expect:
                raise MemoryChanged
            had_notes = bool(self.topics())
            for topic in deletes:
                self._delete(topic)
            for topic, content, summary in writes:
                self._write(check_topic(topic), redact(content), summary)
            if had_notes and not allow_empty and not self.topics():
                raise ValueError("this would delete every note")

    # ---------------------------------------------------------------- helpers
    def _transaction(self):
        return _Transaction(self.db)

    def _write(self, topic: str, content: str, summary: str, modified: date | None = None) -> None:
        self.db.execute(
            f"INSERT INTO {self._table} (topic, summary, content, modified) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(topic) DO UPDATE SET summary = excluded.summary, "
            "content = excluded.content, modified = excluded.modified",
            (topic, one_line(summary), content, (modified or date.today()).isoformat()),
        )
        if self.fts:
            self.db.execute(f"DELETE FROM {self._table}_fts WHERE topic = ?", (topic,))
            note = Note(topic, "", content, date.today())
            self.db.executemany(
                f"INSERT INTO {self._table}_fts (topic, line) VALUES (?, ?)",
                [(topic, line) for line in lines_of(note)],
            )

    def _delete(self, topic: str) -> None:
        deleted = self.db.execute(f"DELETE FROM {self._table} WHERE topic = ?", (topic,))
        if deleted.rowcount == 0:
            raise KeyError(f"no note named {topic}")
        if self.fts:
            self.db.execute(f"DELETE FROM {self._table}_fts WHERE topic = ?", (topic,))


class _Transaction:
    """BEGIN IMMEDIATE ... COMMIT, or ROLLBACK on any error."""

    def __init__(self, db: sqlite3.Connection):
        self.db = db

    def __enter__(self):
        self.db.execute("BEGIN IMMEDIATE")
        return self.db

    def __exit__(self, kind, error, trace):
        self.db.execute("ROLLBACK" if kind else "COMMIT")
        return False
