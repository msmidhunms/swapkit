"""Retrievers.

bm25    keyword search (Okapi BM25, numpy). Nails rare tokens: "Rust", "Raft", "TLA+".
dense   embedding search, an exact dot product over normalised vectors. Fine up to a
        few hundred thousand chunks; past that, add a FAISS or LanceDB retriever.
hybrid  both, fused with Reciprocal Rank Fusion: score = sum of 1 / (rrf_k + rank).
        RRF needs no score calibration between the two, which is why it is the default.

All three keep their chunks in memory and can `save` to and `load` from a folder.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from swapkit.rag.base import Chunk, Chunker, Document, Embedder, Hit
from swapkit.rag.chunking import ParagraphChunker
from swapkit.rag.embedding import HashingEmbedder

TOKEN = re.compile(r"[a-z0-9+#]+")
STOP = frozenset(
    """a an and are as at be but by for from has have i if in into is it its of on or
so that the their there these this to was were will with you your what which who how why
any some all can do does just like would also my me we our""".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


class _Store:
    """Chunks plus whatever index a retriever keeps over them."""

    def __init__(self, chunker: Chunker | None = None):
        self.chunker = chunker or ParagraphChunker()
        self.chunks: list[Chunk] = []

    def ingest(self, documents: Iterable[Document]) -> int:
        new = [chunk for doc in documents for chunk in self.chunker.split(doc)]
        self.chunks += new
        if new:
            self._index(new)
        return len(new)

    def _index(self, new: list[Chunk]) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "chunks.jsonl").open("w") as f:
            for chunk in self.chunks:
                f.write(json.dumps(chunk.to_dict()) + "\n")
        (directory / "meta.json").write_text(json.dumps(self._meta(), indent=2))
        return directory

    def _meta(self) -> dict:
        return {"retriever": type(self).__name__, "chunks": len(self.chunks)}

    def load(self, directory: str | Path) -> int:
        """Replace this retriever's chunks with a saved set. Returns the chunk count."""
        directory = Path(directory)
        with (directory / "chunks.jsonl").open() as f:
            self.chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
        self._reload(directory)
        return len(self.chunks)

    def _reload(self, directory: Path) -> None:
        self._reset()
        if self.chunks:
            self._index(self.chunks)

    def _reset(self) -> None:  # pragma: no cover - overridden
        pass

    @staticmethod
    def _top(scores: np.ndarray, n: int) -> list[tuple[int, float]]:
        n = min(n, len(scores))
        if n <= 0:
            return []
        top = np.argpartition(-scores, n - 1)[:n]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(int(i), float(scores[i])) for i in top]


class BM25Retriever(_Store):
    """Keyword search with Okapi BM25. No model, no download."""

    def __init__(self, chunker: Chunker | None = None, k1: float = 1.5, b: float = 0.75):
        super().__init__(chunker)
        self.k1, self.b = k1, b
        self._reset()

    def _reset(self) -> None:
        self._postings: dict[str, list[tuple[int, int]]] = {}  # term -> (chunk, count)
        self._lengths: list[int] = []

    def _index(self, new: list[Chunk]) -> None:
        for chunk in new:
            terms = Counter(tokenize(chunk.text))
            position = len(self._lengths)
            self._lengths.append(sum(terms.values()))
            for term, count in terms.items():
                self._postings.setdefault(term, []).append((position, count))

    def scores(self, query: str) -> np.ndarray:
        n = len(self._lengths)
        scores = np.zeros(n, dtype=np.float64)
        if not n:
            return scores
        average = (sum(self._lengths) / n) or 1.0
        for term in set(tokenize(query)):
            postings = self._postings.get(term, [])
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, tf in postings:
                norm = self.k1 * (1 - self.b + self.b * self._lengths[i] / average)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return scores

    def search(self, query: str, n: int) -> list[tuple[int, float]]:
        return [(i, s) for i, s in self._top(self.scores(query), n) if s > 0]

    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        return [
            Hit(self.chunks[i], round(s, 5), rank, {"bm25_rank": rank})
            for rank, (i, s) in enumerate(self.search(query, k), 1)
        ]


class DenseRetriever(_Store):
    """Embedding search: exact dot product over normalised vectors."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        chunker: Chunker | None = None,
        query_template: str = "{query}",
    ):
        super().__init__(chunker)
        self.embedder = embedder or HashingEmbedder()
        self.query_template = query_template
        self._reset()

    def _reset(self) -> None:
        self.vectors = np.zeros((0, 0), dtype=np.float32)

    def _index(self, new: list[Chunk]) -> None:
        added = self.embedder.embed_documents([c.text for c in new])
        self.vectors = added if self.vectors.size == 0 else np.vstack([self.vectors, added])

    def search(self, query: str, n: int) -> list[tuple[int, float]]:
        if self.vectors.size == 0:
            return []
        q = self.embedder.embed_query(self.query_template.format(query=query))
        return self._top(self.vectors @ q.astype(np.float32), n)

    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        return [
            Hit(self.chunks[i], round(s, 5), rank, {"dense_rank": rank})
            for rank, (i, s) in enumerate(self.search(query, k), 1)
        ]

    def save(self, directory: str | Path) -> Path:
        directory = super().save(directory)
        np.save(directory / "embeddings.npy", self.vectors)
        return directory

    def _meta(self) -> dict:
        return {**super()._meta(), "embedder": self.embedder.name}

    def _reload(self, directory: Path) -> None:
        meta = json.loads((directory / "meta.json").read_text())
        if meta.get("embedder") == self.embedder.name and (directory / "embeddings.npy").exists():
            self.vectors = np.load(directory / "embeddings.npy")
        else:  # saved with another embedder: embed again rather than mix vector spaces
            super()._reload(directory)


class HybridRetriever(DenseRetriever):
    """Dense plus BM25, fused with Reciprocal Rank Fusion."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        chunker: Chunker | None = None,
        query_template: str = "{query}",
        rrf_k: int = 60,
        candidates: int = 50,
        max_per_document: int = 0,
    ):
        self.bm25 = BM25Retriever(chunker)
        super().__init__(embedder, chunker, query_template)
        self.rrf_k, self.candidates, self.max_per_document = rrf_k, candidates, max_per_document

    def _index(self, new: list[Chunk]) -> None:
        super()._index(new)
        self.bm25.chunks = self.chunks
        self.bm25._index(new)

    def _reload(self, directory: Path) -> None:
        super()._reload(directory)
        self.bm25.chunks = self.chunks
        self.bm25._reset()
        self.bm25._index(self.chunks)

    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        dense = {i: r for r, (i, _) in enumerate(self.search(query, self.candidates), 1)}
        sparse = {i: r for r, (i, _) in enumerate(self.bm25.search(query, self.candidates), 1)}
        scores: dict[int, float] = {}
        for ranks in (dense, sparse):
            for i, r in ranks.items():
                scores[i] = scores.get(i, 0.0) + 1.0 / (self.rrf_k + r)
        per_doc: dict[str, int] = {}
        hits: list[Hit] = []
        for i in sorted(scores, key=lambda j: (-scores[j], j)):
            chunk = self.chunks[i]
            if self.max_per_document and per_doc.get(chunk.doc_id, 0) >= self.max_per_document:
                continue
            per_doc[chunk.doc_id] = per_doc.get(chunk.doc_id, 0) + 1
            debug = {"dense_rank": dense.get(i), "bm25_rank": sparse.get(i)}
            hits.append(Hit(chunk, round(scores[i], 5), len(hits) + 1, debug))
            if len(hits) >= k:
                break
        return hits
