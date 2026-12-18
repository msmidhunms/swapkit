"""rag: ingest documents, retrieve passages, every part picked in config.

from swapkit.rag import Document, open_rag

rag = open_rag(config.section("rag"))
rag.ingest([Document("d1", "SICP is the classic intro to programming.")])
for hit in rag.retrieve("intro programming book", k=3):
    print(hit.rank, hit.score, hit.chunk.text)
"""

from __future__ import annotations

from typing import Any

from swapkit.rag.base import (
    Chunk,
    Chunker,
    Document,
    Embedder,
    Hit,
    Retriever,
    chunkers,
    embedders,
    retrievers,
)

DEFAULTS = {
    "backend": "hybrid",
    "embedder": {"backend": "hashing"},
    "chunker": {"backend": "paragraph"},
}


def open_rag(section: dict[str, Any] | str | None = None) -> Retriever:
    """The retriever a config section picks, with its embedder and chunker.

    [rag]
    backend = "hybrid"            # bm25 | dense | hybrid
    [rag.hybrid]
    rrf_k = 60
    [rag.embedder]
    backend = "hashing"           # hashing | sentence_transformers | openai_compat
    [rag.chunker]
    backend = "paragraph"         # paragraph | window
    """
    if section is None:
        section = DEFAULTS
    if isinstance(section, str):
        section = {**DEFAULTS, "backend": section}
    parts: dict[str, Any] = {
        "chunker": chunkers.from_config(section.get("chunker") or DEFAULTS["chunker"]),
    }
    factory_options = retrievers.info(section.get("backend", "hybrid")).options
    if "embedder" in factory_options:  # only dense and hybrid need one; bm25 never loads it
        parts["embedder"] = embedders.from_config(section.get("embedder") or DEFAULTS["embedder"])
    return retrievers.from_config({**DEFAULTS, **section}, **parts)


__all__ = [
    "Chunk",
    "Chunker",
    "Document",
    "Embedder",
    "Hit",
    "Retriever",
    "chunkers",
    "embedders",
    "open_rag",
    "retrievers",
]
__version__ = "0.4.0"
