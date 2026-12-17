"""The rag interface: put documents in, get passages out.

    ingest(documents) -> int          chunk and index documents; returns the chunk count
    retrieve(query, k=5) -> [Hit]     best passages first

Three parts can each be swapped in config:

    retriever   bm25 | dense | hybrid              how passages are scored
    embedder    hashing | sentence_transformers | openai_compat   (dense and hybrid)
    chunker     paragraph | window                 how documents are cut
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from swapkit.core import Registry


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "doc_id": self.doc_id, "text": self.text, "metadata": self.metadata}


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int
    debug: dict[str, Any] = field(default_factory=dict)  # e.g. per-retriever ranks


@runtime_checkable
class Retriever(Protocol):
    def ingest(self, documents: Iterable[Document]) -> int:
        """Chunk and index `documents`, adding to what is there. Returns chunks added."""
        ...

    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        """The `k` best chunks for `query`, best first."""
        ...


@runtime_checkable
class Embedder(Protocol):
    """Turns text into L2-normalised float32 vectors, so cosine similarity is a dot product."""

    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


@runtime_checkable
class Chunker(Protocol):
    def split(self, document: Document) -> list[Chunk]: ...


retrievers: Registry[Retriever] = Registry("rag", protocol=Retriever)
embedders: Registry[Embedder] = Registry("embedder", "swapkit.rag.embedders", Embedder)
chunkers: Registry[Chunker] = Registry("chunker", "swapkit.rag.chunkers", Chunker)


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(np.asarray(x, dtype=np.float32))
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms
