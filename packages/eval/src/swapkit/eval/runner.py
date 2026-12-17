"""Run several evaluators over a set of samples and write one report.

    runner = EvalRunner([retrieval, llm_judge])
    result = runner.run(samples)            # or runner.run(samples, answer=my_app)
    result.summary["retrieval.mrr"]
    result.write("reports/2026-12-17")      # summary.json, records.jsonl, scores.csv, report.md

Metric names in a result are "<evaluator>.<metric>", so two evaluators can both
report "faithfulness" without clashing.
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from swapkit.eval.base import Evaluator, Sample, as_samples

# given a question, return (answer, retrieved passages); lets the runner drive an app
Answerer = Callable[[str], tuple[str, list[str]]]


@dataclass
class Result:
    records: list[dict[str, Any]]
    summary: dict[str, float | None]
    evaluators: list[str]
    seconds: float
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    errors: dict[str, str] = field(default_factory=dict)

    def metric_names(self) -> list[str]:
        return list(self.summary)

    def write(self, directory: str | Path) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        meta = {
            "created_at": self.created_at,
            "evaluators": self.evaluators,
            "samples": len(self.records),
            "seconds": round(self.seconds, 2),
            "errors": self.errors,
            "summary": self.summary,
        }
        (out / "summary.json").write_text(json.dumps(meta, indent=2))
        with (out / "records.jsonl").open("w") as f:
            for record in self.records:
                f.write(json.dumps(record) + "\n")
        metrics = self.metric_names()
        with (out / "scores.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "question", *metrics])
            for r in self.records:
                writer.writerow([r["id"], r["question"], *[r["scores"].get(m) for m in metrics]])
        (out / "report.md").write_text(self.markdown())
        return out

    def markdown(self) -> str:
        lines = [
            "# Eval report",
            "",
            f"{len(self.records)} samples, evaluators: {', '.join(self.evaluators)}, "
            f"{self.seconds:.1f} s, {self.created_at}",
            "",
            "| metric | mean |",
            "|---|---|",
        ]
        for name, value in self.summary.items():
            lines.append(f"| {name} | {'n/a' if value is None else f'{value:.3f}'} |")
        if self.errors:
            lines += ["", "## Errors", ""]
            lines += [f"- {name}: {error}" for name, error in self.errors.items()]
        return "\n".join(lines) + "\n"


class EvalRunner:
    def __init__(self, evaluators: Iterable[Evaluator]):
        self.evaluators = list(evaluators)
        if not self.evaluators:
            raise ValueError("an eval run needs at least one evaluator")

    def run(
        self,
        samples: Iterable[Sample | dict[str, Any]],
        answer: Answerer | None = None,
    ) -> Result:
        """Score every sample with every evaluator.

        With `answer`, each sample's response and passages come from calling it with
        the question, so the same test set measures any app or backend choice.
        """
        start = time.time()
        records, errors = [], {}
        for sample in as_samples(samples):
            if answer is not None:
                response, contexts = answer(sample.question)
                sample = replace(sample, response=response, contexts=list(contexts))
            scores: dict[str, float | None] = {}
            for evaluator in self.evaluators:
                try:
                    found = evaluator.evaluate(sample)
                except Exception as error:  # one evaluator failing should not sink the run
                    errors[evaluator.name] = f"{type(error).__name__}: {error}"
                    continue
                for metric, value in found.items():
                    scores[f"{evaluator.name}.{metric}"] = value
            records.append({**sample.to_dict(), "scores": scores})
        return Result(
            records=records,
            summary=_means(records),
            evaluators=[e.name for e in self.evaluators],
            seconds=time.time() - start,
            errors=errors,
        )


def _means(records: list[dict[str, Any]]) -> dict[str, float | None]:
    names: list[str] = []
    for record in records:
        names += [n for n in record["scores"] if n not in names]
    summary = {}
    for name in names:
        values = [r["scores"].get(name) for r in records]
        values = [v for v in values if v is not None]
        summary[name] = round(statistics.fmean(values), 4) if values else None
    return summary
