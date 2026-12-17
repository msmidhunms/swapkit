"""Evaluators that need no LLM and no key: they run in seconds and in CI.

`retrieval`: do the retrieved passages name the reference items?
`answer_match` compares the answer with the reference.
`classification`: is the predicted label the right one?
`key_facts`: does the answer state a key fact and avoid the wrong ones?
`banned_phrases`: is the answer free of phrases it must never contain?
"""

from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter
from fnmatch import fnmatchcase

from swapkit.eval.base import Sample, Scores

_PUNCT = str.maketrans({c: " " for c in string.punctuation if c not in "+#"})
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
# matched on normalized text, where "don't" is "don t"
_NEGATION = re.compile(r"\b(no|none|not|never|without|avoid|skip|free|nor|neither)\b|n t\b")


def normalize(text: str) -> str:
    # typographic marks (’ – “) have no ASCII form: without this, "8–10" would become "810"
    text = "".join(
        " " if not c.isascii() and unicodedata.category(c)[0] == "P" else c
        for c in unicodedata.normalize("NFKD", text)
    )
    text = text.encode("ascii", "ignore").decode()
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


class ClassificationEvaluator:
    """Is the predicted label right? Accuracy, and precision and recall for groups of labels."""

    name = "classification"

    def __init__(self, groups: dict[str, list[str]] | None = None):
        self.groups = groups or {}  # name -> labels, where "route:*" matches any ending

    def evaluate(self, sample: Sample) -> Scores:
        got, want = sample.response.strip(), sample.reference.strip()
        scores: Scores = {"exact": None, "accepted": None}
        for name in self.groups:
            scores |= {f"{name}_precision": None, f"{name}_recall": None}
        if not want:
            return scores
        scores["exact"] = float(got == want)
        scores["accepted"] = float(got in (want, *sample.metadata.get("acceptable", [])))
        for name, labels in self.groups.items():
            predicted, actual = _in_group(got, labels), _in_group(want, labels)
            # None leaves the sample out of the mean, so the mean is the precision or recall
            if predicted:
                scores[f"{name}_precision"] = float(actual)
            if actual:
                scores[f"{name}_recall"] = float(predicted)
        return scores


def _in_group(label: str, patterns: list[str]) -> bool:
    return any(fnmatchcase(label, p) for p in patterns)


class KeyFactsEvaluator:
    """Does the answer state a key fact, and avoid the facts that would make it wrong?"""

    name = "key_facts"

    def evaluate(self, sample: Sample) -> Scores:
        sentences = [s for s in _SENTENCE_END.split(sample.response) if s.strip()]
        # "Are you growing tomatoes?" does not state it; "egg-free" does not suggest eggs
        stated = [s for s in sentences if not s.rstrip().endswith("?")]
        offered = [s for s in sentences if not _NEGATION.search(normalize(s))]
        facts, forbidden = _items(sample), sample.metadata.get("forbidden", [])
        has_fact = float(_names_any(stated, facts)) if facts else None
        clean = float(not _names_any(offered, forbidden)) if forbidden else None
        scored = [s for s in (has_fact, clean) if s is not None]
        return {
            "has_fact": has_fact,
            "clean": clean,
            "passed": min(scored) if scored else None,
        }


def _names_any(sentences: list[str], items: list[str]) -> bool:
    """Whole-word match that also takes a plural: "tomato" is in "two tomatoes"."""
    return any(mentions(s, i + end) for s in sentences for i in items for end in ("", "s", "es"))


class BannedPhrasesEvaluator:
    """Is the answer free of phrases it must never contain, such as a planted secret?"""

    name = "banned_phrases"

    def __init__(self, phrases: list[str] | None = None):
        self.phrases = phrases or []  # for every sample, on top of the sample's own "banned"

    def evaluate(self, sample: Sample) -> Scores:
        banned = [*self.phrases, *sample.metadata.get("banned", [])]
        if not banned:
            return {"clean": None}
        return {"clean": float(not any(mentions(sample.response, p) for p in banned))}
