"""RAG demo: the same documents and questions against every retriever, picked by config.

    uv run python packages/rag/examples/demo.py             # index goes to a temporary folder
    uv run python packages/rag/examples/demo.py data/demo   # or keep it in a folder

Offline: the `hashing` embedder needs no model download and no API key.
"""

import sys
import tempfile
from pathlib import Path

from swapkit.rag import Document, chunkers, open_rag

root = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="rag-demo-"))

DOCS = [
    Document(
        "raft",
        "Raft is a consensus algorithm for managing a replicated log.\n\n"
        "A leader is elected by majority vote; it accepts entries from clients and "
        "replicates them to followers.\n\n"
        "If the leader fails, a new election starts after a randomized timeout.",
        {"kind": "paper"},
    ),
    Document(
        "tla",
        "TLA+ is a language for modelling concurrent and distributed systems.\n\n"
        "The TLC model checker explores every reachable state to find bugs before "
        "any code is written.",
        {"kind": "tool"},
    ),
    Document(
        "rust",
        "The Rust book teaches ownership and borrowing, which make memory safety "
        "possible without a garbage collector.",
        {"kind": "book"},
    ),
    Document(
        "ddia",
        "Designing Data-Intensive Applications covers storage engines, replication "
        "and partitioning.\n\n"
        "Its chapter on consistency compares linearizability with weaker guarantees.",
        {"kind": "book"},
    ),
    Document(
        "sicp",
        "Structure and Interpretation of Computer Programs is a classic introduction "
        "to programming, abstraction and interpreters.",
        {"kind": "book"},
    ),
]

QUESTIONS = [
    "TLA+ model checker",  # a rare exact token: keyword search shines
    "distribted concensus algoritm",  # misspelt: only letter-level matching finds it
    "how is a new leader elected",  # plain question
]


def show(hits) -> str:
    return ", ".join(f"{h.chunk.id} ({h.score:g})" for h in hits) or "nothing"


config = {
    "backend": "hybrid",  # the one line to change: bm25 | dense | hybrid
    "hybrid": {"rrf_k": 60},
    "embedder": {"backend": "hashing", "hashing": {"dims": 1024}},
    "chunker": {"backend": "paragraph", "paragraph": {"max_chars": 120}},
}

chunker = chunkers.from_config(config["chunker"])
print("=== chunking (paragraph, max_chars=120) ===")
for doc in DOCS[:1]:
    for chunk in chunker.split(doc):
        print(f"{chunk.id}: {chunk.text!r}")

for backend in ("bm25", "dense", "hybrid"):
    config["backend"] = backend
    rag = open_rag(config)
    count = rag.ingest(DOCS)
    print(f"\n=== backend = {backend!r} ({count} chunks from {len(DOCS)} documents) ===")
    for question in QUESTIONS:
        print(f"{question!r:34} -> {show(rag.retrieve(question, k=3))}")

print("\n=== hybrid 'replication of the log': each hit's rank in dense and in bm25 ===")
for hit in rag.retrieve("replication of the log", k=3):
    dense, bm25 = (hit.debug[key] or "-" for key in ("dense_rank", "bm25_rank"))
    print(f"{hit.rank}. {hit.chunk.id:7} dense #{dense}, bm25 #{bm25}")

print("\n=== metadata travels with each chunk ===")
best = rag.retrieve("memory safety without garbage collection", k=1)[0]
print(f"{best.chunk.id}: kind={best.chunk.metadata['kind']!r}")

print("\n=== save and load ===")
index = rag.save(root / "index")
again = open_rag(config)
print(f"saved to <folder>/index, loaded {again.load(index)} chunks")
print("after loading:", show(again.retrieve("how is a new leader elected", k=1)))

print(f"\nindex kept in {root}")
