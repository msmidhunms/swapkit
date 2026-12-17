"""Notes as Markdown files: `index.md` plus one file per topic in `notes/`.

The index is what an agent sees at session start; notes are read on demand. Changes
to several notes at once are all-or-nothing, with a backup of the last few states.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
from datetime import date, datetime, time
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
from swapkit.memory.search import search_notes

try:  # file locks are Unix-only; on Windows changes are simply not locked
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

INDEX_LINE = re.compile(r"- \[([a-z0-9-]+)\]\(notes/[a-z0-9-]+\.md\) — (.*)")
INDEX_MAX_CHARS = 6000
BACKUPS_KEPT = 7


class FileMemory(Consolidating):
    """Markdown notes in a folder: easy to read, edit and back up by hand."""

    def __init__(self, directory: str = "data/memory", backups: int = BACKUPS_KEPT):
        self.directory = Path(directory).resolve()
        (self.directory / "notes").mkdir(parents=True, exist_ok=True)
        self._index = self.directory / "index.md"
        self.backups = backups

    # --------------------------------------------------------------- interface
    def save(
        self,
        text: str,
        topic: str = "general",
        summary: str = "",
        replace: bool = False,
        modified: date | None = None,
    ):
        with self.lock():
            path = self._path(topic)
            old = path.read_text() if path.exists() else None
            if old is None and len(self.topics()) >= MAX_NOTES:
                raise ValueError(f"limit of {MAX_NOTES} notes reached; delete or merge some")
            content = merged_content(old, text, replace)
            summary = summary or self._summaries().get(topic) or default_summary(content)
            self._write(topic, content, summary)
            if modified is not None:
                stamp = datetime.combine(modified, time(12)).timestamp()
                os.utime(path, (stamp, stamp))

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return search_notes(self.notes(), query, k)

    def topics(self) -> list[str]:
        return sorted(path.stem for path in (self.directory / "notes").glob("*.md"))

    def read(self, topic: str) -> str:
        path = self._path(topic)
        if not path.exists():
            raise KeyError(f"no note named {topic}")
        return path.read_text()

    def delete(self, topic: str) -> None:
        with self.lock():
            self._delete(topic)

    def index(self) -> str:
        """One line per note: what an agent is shown at the start of a session."""
        return self._index.read_text() if self._index.exists() else ""

    # ------------------------------------------------------ for consolidation
    def notes(self) -> list[Note]:
        summaries = self._summaries()
        return [
            Note(
                topic,
                summaries.get(topic, ""),
                self.read(topic),
                datetime.fromtimestamp(self._path(topic).stat().st_mtime).date(),
            )
            for topic in self.topics()
        ]

    def fingerprint(self) -> str:
        digest = hashlib.sha256(self.index().encode())
        for topic in self.topics():
            digest.update(f"\0{topic}\0{self.read(topic)}".encode())
        return digest.hexdigest()

    def apply(self, writes, deletes, expect=None, allow_empty=False) -> None:
        """Change several notes at once, or none. `writes` are (topic, content, summary)."""
        with self.lock():
            if expect is not None and self.fingerprint() != expect:
                raise MemoryChanged
            had_notes = bool(self.topics())
            label = datetime.now().strftime("%Y-%m-%dT%H-%M-%S-%f")
            self._backup(label)
            try:
                for topic in deletes:
                    self._delete(topic)
                for topic, content, summary in writes:
                    self._write(topic, redact(content), summary)
                if len(self.index()) > INDEX_MAX_CHARS:
                    raise ValueError("the index would be too long; merge or shorten notes")
                if had_notes and not allow_empty and not self.topics():
                    raise ValueError("this would delete every note")
            except Exception:
                self._restore(label)
                raise

    # ---------------------------------------------------------------- helpers
    @contextlib.contextmanager
    def lock(self):
        """Hold while changing several notes, so two runs cannot interleave."""
        with open(self.directory / ".lock", "w") as handle:
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def _path(self, topic: str) -> Path:
        return self.directory / "notes" / f"{check_topic(topic)}.md"

    def _summaries(self) -> dict[str, str]:
        found = map(INDEX_LINE.fullmatch, self.index().splitlines())
        return {m[1]: m[2] for m in found if m}

    def _write(self, topic: str, content: str, summary: str) -> None:
        _atomic_write(self._path(topic), content)
        self._set_index_line(topic, one_line(summary))

    def _delete(self, topic: str) -> None:
        path = self._path(topic)
        if not path.exists():
            raise KeyError(f"no note named {topic}")
        path.unlink()
        self._set_index_line(topic, None)

    def _set_index_line(self, topic: str, summary: str | None) -> None:
        prefix = f"- [{topic}]("
        lines = [line for line in self.index().splitlines() if not line.startswith(prefix)]
        if summary is not None:
            lines.append(f"{prefix}notes/{topic}.md) — {summary}")
        _atomic_write(self._index, "\n".join(sorted(lines)) + "\n" if lines else "")

    def _backup(self, label: str) -> None:
        root = self.directory / ".backups"
        target = root / label
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True)
        shutil.copytree(self.directory / "notes", target / "notes")
        if self._index.exists():
            shutil.copy2(self._index, target / "index.md")
        for old in sorted(root.iterdir())[: -max(self.backups, 1)]:
            shutil.rmtree(old)

    def _restore(self, label: str) -> None:
        source = self.directory / ".backups" / label
        shutil.rmtree(self.directory / "notes")
        shutil.copytree(source / "notes", self.directory / "notes")
        self._index.unlink(missing_ok=True)
        if (source / "index.md").exists():
            shutil.copy2(source / "index.md", self._index)


def _atomic_write(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)
