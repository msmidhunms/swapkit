import pytest

from swapkit.rag import Document, Retriever, chunkers, embedders, open_rag, retrievers
from swapkit.rag.chunking import split_paragraphs

DOCS = [
    Document("sicp", "SICP is the classic introduction to programming and abstraction."),
    Document("raft", "The Raft paper explains consensus for distributed systems clearly."),
    Document("rust", "The Rust book teaches ownership, borrowing and safe systems programming."),
    Document("ddia", "Designing Data-Intensive Applications covers databases and replication."),
    Document("tla", "Learn TLA+ to model check concurrent and distributed algorithms."),
]


def test_all_parts_are_registered():
    assert {"bm25", "dense", "hybrid"} <= set(retrievers.names())
    assert {"hashing", "sentence_transformers", "openai_compat"} <= set(embedders.names())
    assert {"paragraph", "window"} <= set(chunkers.names())


@pytest.mark.parametrize("backend", ["bm25", "dense", "hybrid"])
def test_every_retriever_finds_the_obvious_document(backend):
    rag = open_rag({"backend": backend})
    assert isinstance(rag, Retriever)
    assert rag.ingest(DOCS) == 5
    hits = rag.retrieve("raft consensus", k=3)
    assert hits[0].chunk.doc_id == "raft"
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_switching_backend_is_one_line():
    section = {"backend": "bm25", "hybrid": {"rrf_k": 10}}
    assert type(open_rag(section)).__name__ == "BM25Retriever"
    section["backend"] = "hybrid"
    rag = open_rag(section)
    assert type(rag).__name__ == "HybridRetriever" and rag.rrf_k == 10


def test_hybrid_reports_both_ranks():
    rag = open_rag("hybrid")
    rag.ingest(DOCS)
    hit = rag.retrieve("TLA+ model checking", k=1)[0]
    assert hit.chunk.doc_id == "tla"
    assert hit.debug["bm25_rank"] == 1


def test_bm25_does_not_load_an_embedder():
    rag = open_rag({"backend": "bm25", "embedder": {"backend": "does-not-exist"}})
    assert rag.ingest(DOCS) == 5


def test_save_and_load(tmp_path):
    rag = open_rag("hybrid")
    rag.ingest(DOCS)
    rag.save(tmp_path / "index")
    again = open_rag("hybrid")
    assert again.load(tmp_path / "index") == 5
    assert again.retrieve("rust ownership", k=1)[0].chunk.doc_id == "rust"


def test_chunkers():
    long = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(6))
    pieces = split_paragraphs(long, 500)
    assert len(pieces) > 1 and all(len(p) <= 700 for p in pieces)
    window = chunkers.create("window", size=100, overlap=20)
    chunks = window.split(Document("d", "x" * 250))
    assert [len(c.text) for c in chunks] == [100, 100, 90]
    with pytest.raises(ValueError):
        chunkers.create("window", size=10, overlap=10)


def test_hashing_embedder_is_stable_and_normalised():
    import numpy as np

    e = embedders.create("hashing", dims=256)
    a, b = e.embed_documents(["distributed consensus", "distributed consensus"])
    assert np.allclose(a, b) and abs(float(np.linalg.norm(a)) - 1) < 1e-5
    assert e.embed_documents([]).shape == (0, 256)


def test_empty_index_returns_nothing():
    for backend in ("bm25", "dense", "hybrid"):
        assert open_rag(backend).retrieve("anything") == []
