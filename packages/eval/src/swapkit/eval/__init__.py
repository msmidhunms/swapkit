"""eval: one runner, any mix of evaluators, picked in config.

from swapkit.eval import open_evals, load_samples

runner = open_evals(config.section("evals"), llm=llm)   # backends = ["retrieval", "llm_judge"]
result = runner.run(load_samples("evals/testset.jsonl"), answer=my_app)
result.write("evals/report")
"""

from __future__ import annotations

from typing import Any

from swapkit.core import LLM
from swapkit.eval.base import Evaluator, Sample, Scores, evaluators, load_samples
from swapkit.eval.runner import EvalRunner, Result


def open_evals(section: dict[str, Any] | list[str] | str, llm: LLM | None = None) -> EvalRunner:
    """A runner with every evaluator a config section lists.

        [evals]
        backends = ["retrieval", "answer_match", "llm_judge"]
        [evals.llm_judge]
        criteria = ["faithfulness", "relevance"]

    `backend = "retrieval"` (one name) works too. `llm` goes to evaluators that take one.
    """
    if isinstance(section, str):
        section = {"backends": [section]}
    elif isinstance(section, list):
        section = {"backends": section}
    names = section.get("backends") or ([section["backend"]] if section.get("backend") else [])
    if not names:
        raise ValueError("evals config needs 'backends' (a list) or 'backend'")
    extra = {"llm": llm} if llm is not None else {}
    made = [evaluators.from_config({**section, "backend": name}, **extra) for name in names]
    return EvalRunner(made)


__all__ = [
    "EvalRunner",
    "Evaluator",
    "Result",
    "Sample",
    "Scores",
    "evaluators",
    "load_samples",
    "open_evals",
]
__version__ = "0.2.0"
