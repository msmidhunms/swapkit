"""Evaluators that need no LLM and no key: they run in seconds and in CI.

`retrieval`: do the retrieved passages name the reference items?
`answer_match` compares the answer with the reference.
"""

from __future__ import annotations

import string
import unicodedata
from collections import Counter

from swapkit.eval.base import Sample, Scores

_PUNCT = str.maketrans({c: " " for c in string.punctuation if c not in "+#"})


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join(text.lower().translate(_PUNCT).split())


def mentions(text: str, item: str) -> bool:
    """Whole-word, case- and punctuation-insensitive match."""
    needle = normalize(item)
    return bool(needle) and f" {needle} " in f" {normalize(text)} "


def _items(sample: Sample) -> list[str]:
    return [i for i in sample.reference_items if normalize(i)]


class RetrievalEvaluator:
    """Do the retrieved passages name the reference items? hit@k, recall@k, MRR."""

    name = "retrieval"

    def __init__(self, k: int | None = None):
        self.k = k  # look at the first k passages only; None means all

    def evaluate(self, sample: Sample) -> Scores:
        items = _items(sample)
        if not items:
            return {"hit_at_k": None, "recall_at_k": None, "mrr": None}
        contexts = sample.contexts[: self.k] if self.k else sample.contexts
        found = [i for i in items if any(mentions(c, i) for c in contexts)]
        first = next(
            (n for n, c in enumerate(contexts, 1) if any(mentions(c, i) for i in items)), None
        )
        return {
            "hit_at_k": 1.0 if found else 0.0,
            "recall_at_k": len(found) / len(items),
            "mrr": 1.0 / first if first else 0.0,
        }


def _tokens(text: str) -> list[str]:
    return normalize(text).split()


class AnswerMatchEvaluator:
    """Compare the answer with the reference: token F1, exact match, items covered."""

    name = "answer_match"

    def evaluate(self, sample: Sample) -> Scores:
        scores: Scores = {"token_f1": None, "exact_match": None, "item_coverage": None}
        if sample.reference:
            got, want = _tokens(sample.response), _tokens(sample.reference)
            common = sum((Counter(got) & Counter(want)).values())
            if got and want and common:
                precision, recall = common / len(got), common / len(want)
                scores["token_f1"] = 2 * precision * recall / (precision + recall)
            else:
                scores["token_f1"] = 0.0
            scores["exact_match"] = float(normalize(sample.response) == normalize(sample.reference))
        items = _items(sample)
        if items:
            scores["item_coverage"] = sum(mentions(sample.response, i) for i in items) / len(items)
        return scores
