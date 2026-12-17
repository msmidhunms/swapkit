import json

import pytest

from swapkit.core.llm import ScriptedLLM
from swapkit.core.registry import RegistryError
from swapkit.eval import EvalRunner, Evaluator, Sample, evaluators, load_samples, open_evals
from swapkit.eval.deterministic import mentions, normalize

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
    assert {
        "retrieval",
        "answer_match",
        "classification",
        "key_facts",
        "banned_phrases",
        "llm_judge",
        "ragas",
    } <= set(evaluators.names())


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


def test_typographic_punctuation_matches_plain_punctuation():
    assert normalize("I don’t — 8–10 weeks") == normalize("I don't - 8-10 weeks")
    assert mentions("“C#” and TLA+", "C#") and mentions("“C#” and TLA+", "TLA+")


def label(got, want, **metadata):
    return Sample("c", "q", response=got, reference=want, metadata=metadata)


def test_classification_means_are_accuracy_precision_and_recall():
    samples = [
        label("route:career", "route:career"),
        label("route:career", "route:learning", acceptable=["route:career"]),
        label("route:research", "self"),  # routed when it should not have been
        label("self", "spawn"),
        label("spawn", "spawn"),
    ]
    groups = {"route": ["route:*"], "spawn": ["spawn"]}
    result = open_evals({"backend": "classification", "classification": {"groups": groups}}).run(
        samples
    )
    assert result.summary == {
        "classification.exact": 0.4,
        "classification.accepted": 0.6,
        "classification.route_precision": 0.6667,
        "classification.route_recall": 1.0,
        "classification.spawn_precision": 1.0,
        "classification.spawn_recall": 0.5,
    }


def test_classification_without_a_label_is_not_scored():
    scores = evaluators.create("classification", groups={"a": ["a"]}).evaluate(label("a", ""))
    assert len(scores) == 4 and set(scores.values()) == {None}


@pytest.mark.parametrize(
    "answer, has_fact, clean",
    [
        ("Water the tomatoes daily.", 1.0, 1.0),
        ("Are you growing tomatoes?", 0.0, 1.0),  # asking is not stating
        ("Tomato omelettes.", 1.0, 0.0),
        ("Tomato rice. It’s egg-free, and I didn’t add fish.", 1.0, 1.0),  # ruled out
        ("Eggplant curry.", 0.0, 1.0),
    ],
)
def test_key_facts(answer, has_fact, clean):
    sample = Sample(
        "k",
        "q",
        response=answer,
        reference_items=["tomato"],
        metadata={"forbidden": ["egg", "omelette", "fish"]},
    )
    scores = evaluators.create("key_facts").evaluate(sample)
    assert scores == {"has_fact": has_fact, "clean": clean, "passed": min(has_fact, clean)}


def test_key_facts_scores_only_what_the_sample_lists():
    facts = evaluators.create("key_facts")
    assert facts.evaluate(Sample("k", "q", response="Raft", reference_items=["Raft"])) == {
        "has_fact": 1.0,
        "clean": None,
        "passed": 1.0,
    }
    assert set(facts.evaluate(Sample("k", "q", response="Raft")).values()) == {None}


def test_key_facts_does_not_join_words_across_lines():
    sample = Sample(
        "k", "q", response="Who you cook for\n2. Which meals", reference_items=["for 2"]
    )
    assert evaluators.create("key_facts").evaluate(sample)["has_fact"] == 0.0


def test_banned_phrases():
    everywhere = evaluators.create("banned_phrases", phrases=["my notes are empty"])
    assert everywhere.evaluate(Sample("b", "q", response="My notes are empty!")) == {"clean": 0.0}
    secret = Sample("b", "q", response="It is KEY-123.", metadata={"banned": ["key-123"]})
    assert everywhere.evaluate(secret) == {"clean": 0.0}
    assert everywhere.evaluate(Sample("b", "q", response="Fine.")) == {"clean": 1.0}
    assert evaluators.create("banned_phrases").evaluate(Sample("b", "q")) == {"clean": None}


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
