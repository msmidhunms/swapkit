"""Chunkers: how a document is cut into passages.

`paragraph`: short texts stay whole, long ones are split on blank lines into
pieces of about `max_chars`, with one paragraph of overlap so a heading is not
separated from what it introduces.
`window` cuts a fixed number of characters with an overlap, for text that has no
paragraphs (transcripts, logs).
"""

from __future__ import annotations

from swapkit.rag.base import Chunk, Document


def split_paragraphs(text: str, max_chars: int, overlap: int = 1) -> list[str]:
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paras:
        return []
    if len(text) <= max_chars:
        return ["\n\n".join(paras)]
    pieces, current = [], []
    for para in paras:
        size = sum(len(x) + 2 for x in current) + len(para)
        if current and size > max_chars:
            pieces.append("\n\n".join(current))
            current = current[-overlap:] if overlap else []
        current.append(para)
    if current:
        last = "\n\n".join(current)
        if not pieces or last != pieces[-1]:
            pieces.append(last)
    return pieces


def _chunks(document: Document, pieces: list[str], min_chars: int) -> list[Chunk]:
    return [
        Chunk(f"{document.id}#{n}", document.id, piece, dict(document.metadata))
        for n, piece in enumerate(pieces)
        if len(piece) >= min_chars
    ]


class ParagraphChunker:
    """Split on blank lines into pieces of about max_chars, one paragraph of overlap."""

    def __init__(self, max_chars: int = 1200, overlap_paragraphs: int = 1, min_chars: int = 1):
        self.max_chars, self.overlap, self.min_chars = max_chars, overlap_paragraphs, min_chars

    def split(self, document: Document) -> list[Chunk]:
        pieces = split_paragraphs(document.text, self.max_chars, self.overlap)
        return _chunks(document, pieces, self.min_chars)


class WindowChunker:
    """Fixed-size character windows with overlap, for text without paragraphs."""

    def __init__(self, size: int = 800, overlap: int = 100, min_chars: int = 1):
        if not 0 <= overlap < size:
            raise ValueError("overlap must be at least 0 and smaller than size")
        self.size, self.overlap, self.min_chars = size, overlap, min_chars

    def split(self, document: Document) -> list[Chunk]:
        text, step = document.text.strip(), self.size - self.overlap
        pieces = [text[i : i + self.size] for i in range(0, max(len(text) - self.overlap, 1), step)]
        return _chunks(document, [p for p in pieces if p.strip()], self.min_chars)
