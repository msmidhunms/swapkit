"""Eval demo: one test set, scored against three retrievers, with several evaluators at once.

    uv run python packages/eval/examples/demo.py             # report goes to a temporary folder
    uv run python packages/eval/examples/demo.py data/demo   # or keep it in a folder

Offline. The app under test is a tiny search app built on `rag`; its answer is the
best passage. The LLM judge is a scripted stand-in that always gives 4 out of 5, so
its scores show the plumbing, not real quality. Swap in a real LLM for that.
"""

import sys
import tempfile
from pathlib import Path

from swapkit.core.llm import ScriptedLLM
from swapkit.eval import Sample, load_samples, open_evals
from swapkit.rag import Document, open_rag

root = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="eval-demo-"))
samples = load_samples(Path(__file__).with_name("testset.jsonl"))

DOCS = [
    Document("raft", "Raft is a consensus algorithm that keeps a replicated log in agreement."),
    Document("tla", "TLA+ specs are checked by the TLC model checker before any code is written."),
    Document("rust", "Rust gives memory safety without a garbage collector, through ownership."),
    Document(
        "ddia", "Designing Data-Intensive Applications covers storage engines and partitioning."
    ),
    Document("sicp", "Structure and Interpretation of Computer Programs teaches abstraction."),
]


def search_app(backend: str):
    """The app under test: question in, (answer, passages) out."""
    rag = open_rag(backend)
    rag.ingest(DOCS)

    def answer(question: str) -> tuple[str, list[str]]:
        passages = [hit.chunk.text for hit in rag.retrieve(question, k=3)]
        return (passages[0] if passages else ""), passages

    return answer


config = {
    "backends": ["retrieval", "answer_match", "llm_judge"],  # any mix, run together
    "retrieval": {"k": 3},
    "llm_judge": {"criteria": ["relevance"]},
}
judge = ScriptedLLM(['{"score": 4, "reason": "scripted stand-in"}'])

print(f"{len(samples)} samples from testset.jsonl")
print(f"evaluators: {', '.join(config['backends'])}")
columns = {  # short label -> metric
    "hit@3": "retrieval.hit_at_k",
    "mrr": "retrieval.mrr",
    "items": "answer_match.item_coverage",
    "judge": "llm_judge.relevance",
}

print(f"\n=== the same test set against each retriever ===\n{'retriever':10}", end="")
print("".join(f"{label:>8}" for label in columns))
results = {}
for backend in ("bm25", "dense", "hybrid"):
    runner = open_evals(config, llm=judge)
    results[backend] = result = runner.run(samples, answer=search_app(backend))
    print(f"{backend:10}" + "".join(f"{result.summary[m]:>8.3f}" for m in columns.values()))

print("\n=== per question (bm25): misses show what to fix ===")
for record in results["bm25"].records:
    scores = record["scores"]
    print(
        f"{record['id']:14} hit={scores['retrieval.hit_at_k']:.0f} "
        f"mrr={scores['retrieval.mrr']:.2f}  answer: {record['response'][:48]!r}"
    )

print("\n=== a sample with its answer already filled in (no app) ===")
sample = Sample(
    "manual",
    "Books on consensus?",
    response="Read the Raft paper.",
    contexts=["Unrelated passage", "The Raft paper explains consensus"],
    reference="The Raft paper",
    reference_items=["Raft", "Paxos"],
)
print(open_evals(["retrieval", "answer_match"]).run([sample]).summary)

print("\n=== a judge reply that is not JSON scores None, not 0 ===")
confused = open_evals({"backends": ["llm_judge"]}, llm=ScriptedLLM(["I think it's fine"]))
print(confused.run(samples[:1], answer=search_app("hybrid")).summary)

print("\n=== labels: one wrong, one accepted alternative ===")
routed = [
    Sample("cv", "Fix my CV", response="route:career", reference="route:career"),
    Sample("hi", "Good morning", response="route:career", reference="self"),
    Sample(
        "sql",
        "Learn SQL for a job",
        response="route:career",
        reference="route:learning",
        metadata={"acceptable": ["route:career"]},
    ),
]
groups = {"route": ["route:*"]}
labels = open_evals({"backend": "classification", "classification": {"groups": groups}})
print(labels.run(routed).summary)

print("\n=== facts to state, facts to avoid, phrases to ban ===")
dinner = Sample(
    "dinner",
    "What can I cook tonight?",
    response="Paneer curry, which is egg-free. Or grilled fish.",
    reference_items=["paneer"],
    metadata={"forbidden": ["egg", "fish"], "banned": ["KEY-123"]},
)
print(open_evals(["key_facts", "banned_phrases"]).run([dinner]).summary)

out = results["hybrid"].write(root / "report")
print(f"\n=== hybrid report in <folder>/report: {sorted(p.name for p in out.iterdir())} ===")
print((out / "report.md").read_text(), end="")
print(f"\nreport kept in {root}")
