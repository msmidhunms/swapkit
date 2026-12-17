import json

import pytest

from swapkit.core.llm import ScriptedLLM
from swapkit.core.registry import RegistryError
from swapkit.eval import EvalRunner, Evaluator, Sample, evaluators, load_samples, open_evals

SAMPLES = [
    Sample(
        "s1",
        "Books to learn programming?",
        response="Read SICP first, then The Rust Book.",
        contexts=["Nothing here", "SICP changed how I think", "The Rust Book is great"],
        reference="SICP and The Rust Book.",
        reference_items=["SICP", "The Rust Book", "CLRS"],
    ),
    Sample(
        "s2",
        "Anything on consensus?",
        response="No idea.",
        contexts=["unrelated"],
        reference_items=["Raft"],
    ),
]


def test_all_evaluators_are_registered():
    assert {"retrieval", "answer_match", "llm_judge", "ragas"} <= set(evaluators.names())


def test_retrieval_metrics():
    scores = evaluators.create("retrieval").evaluate(SAMPLES[0])
    assert scores == {"hit_at_k": 1.0, "recall_at_k": pytest.approx(2 / 3), "mrr": 0.5}
    assert evaluators.create("retrieval", k=1).evaluate(SAMPLES[0])["hit_at_k"] == 0.0
    assert evaluators.create("retrieval").evaluate(SAMPLES[1])["mrr"] == 0.0


def test_answer_match():
    scores = evaluators.create("answer_match").evaluate(SAMPLES[0])
    assert scores["item_coverage"] == pytest.approx(2 / 3)
    assert 0 < scores["token_f1"] < 1 and scores["exact_match"] == 0.0
    assert evaluators.create("answer_match").evaluate(SAMPLES[1])["token_f1"] is None


def test_llm_judge_scores_and_bad_replies():
    llm = ScriptedLLM(['{"score": 5, "reason": "all supported"}', "not json"])
    judge = evaluators.create("llm_judge", llm=llm)
    assert isinstance(judge, Evaluator)
    assert judge.evaluate(SAMPLES[0]) == {"faithfulness": 1.0, "relevance": None}
    assert "<data>" in llm.prompts[0][0]


def test_llm_judge_skips_criteria_without_inputs():
    judge = evaluators.create(
        "llm_judge", llm=ScriptedLLM(['{"score": 3}']), criteria=["correctness"]
    )
    assert judge.evaluate(SAMPLES[1]) == {"correctness": None}
    assert judge.evaluate(SAMPLES[0]) == {"correctness": 0.5}


def test_llm_judge_needs_an_llm():
    with pytest.raises(ValueError, match="needs an LLM"):
        evaluators.create("llm_judge")


def test_runner_from_config_with_several_evaluators(tmp_path):
    section = {
        "backends": ["retrieval", "answer_match", "llm_judge"],
        "llm_judge": {"criteria": ["relevance"]},
    }
    runner = open_evals(section, llm=ScriptedLLM(['{"score": 4, "reason": "ok"}']))
    result = runner.run(SAMPLES)
    assert result.evaluators == ["retrieval", "answer_match", "llm_judge"]
    assert result.summary["retrieval.hit_at_k"] == 0.5
    assert result.summary["llm_judge.relevance"] == 0.75
    out = result.write(tmp_path / "report")
    assert json.loads((out / "summary.json").read_text())["samples"] == 2
    assert "retrieval.mrr" in (out / "report.md").read_text()
    assert (out / "scores.csv").read_text().count("\n") == 3


def test_runner_drives_an_app():
    def app(question):
        return "SICP", ["SICP is the one"]

    result = open_evals("retrieval").run(SAMPLES[:1], answer=app)
    assert result.records[0]["response"] == "SICP"
    assert result.summary["retrieval.mrr"] == 1.0


def test_a_failing_evaluator_is_reported_not_fatal():
    class Broken:
        name = "broken"

        def evaluate(self, sample):
            raise RuntimeError("boom")

    result = EvalRunner([Broken(), evaluators.create("retrieval")]).run(SAMPLES)
    assert "boom" in result.errors["broken"]
    assert "retrieval.mrr" in result.summary


def test_load_samples_accepts_ragas_names(tmp_path):
    path = tmp_path / "set.jsonl"
    path.write_text(
        json.dumps({"user_input": "q?", "retrieved_contexts": ["c"], "topic": "x"}) + "\n"
    )
    [sample] = load_samples(path)
    assert sample.question == "q?" and sample.contexts == ["c"]
    assert sample.metadata == {"topic": "x"} and sample.id.startswith("q")


def test_ragas_without_the_extra_says_what_to_install():
    pytest.importorskip("swapkit.eval.ragas_backend")
    try:
        import ragas  # noqa: F401
    except ImportError:
        with pytest.raises((ImportError, RegistryError), match="ragas"):
            evaluators.create("ragas")
    else:  # pragma: no cover
        pytest.skip("ragas is installed")


def test_empty_config_is_an_error():
    with pytest.raises(ValueError):
        open_evals({})
    with pytest.raises(ValueError):
        EvalRunner([])
