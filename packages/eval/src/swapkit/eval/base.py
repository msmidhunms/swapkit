"""The evals interface: an evaluator scores one sample; a runner holds several.

    evaluate(sample) -> {"metric": score, ...}      scores in 0..1, None if not scored

A `Sample` carries what any RAG or agent eval needs. Field names follow Ragas
where they overlap (`user_input` is accepted for `question`).
"""

from __future__ import annotations

import json
import zlib
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from swapkit.core import Registry


@dataclass(frozen=True)
class Sample:
    id: str
    question: str
    response: str = ""
    contexts: list[str] = field(default_factory=list)  # retrieved passages, best first
    reference: str = ""  # a reference answer
    reference_items: list[str] = field(default_factory=list)  # things a good answer names
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> Sample:
        row = dict(row)
        if "question" not in row and "user_input" in row:
            row["question"] = row.pop("user_input")
        if "contexts" not in row and "retrieved_contexts" in row:
            row["contexts"] = row.pop("retrieved_contexts")
        known = {f for f in cls.__dataclass_fields__}
        extra = {k: v for k, v in row.items() if k not in known}
        row = {k: v for k, v in row.items() if k in known}
        row.setdefault("id", f"q{zlib.crc32(row.get('question', '').encode()):08x}")
        row["metadata"] = {**row.get("metadata", {}), **extra}
        return cls(**row)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


Scores = dict[str, float | None]


@runtime_checkable
class Evaluator(Protocol):
    name: str

    def evaluate(self, sample: Sample) -> Scores:
        """Scores for one sample, each in 0..1 (or None when it could not be scored)."""
        ...


evaluators: Registry[Evaluator] = Registry("evals", protocol=Evaluator)


def load_samples(path: str | Path, limit: int | None = None) -> list[Sample]:
    """Samples from a JSONL file, one object per line."""
    with open(path) as f:
        rows = [Sample.from_dict(json.loads(line)) for line in f if line.strip()]
    return rows[:limit] if limit else rows


def as_samples(rows: Iterable[Sample | dict[str, Any]]) -> list[Sample]:
    return [r if isinstance(r, Sample) else Sample.from_dict(r) for r in rows]
