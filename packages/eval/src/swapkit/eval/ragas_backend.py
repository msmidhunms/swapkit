"""Ragas 0.4 metrics (needs swapkit-eval[ragas]).

    context_precision   are relevant passages ranked high?              (needs reference)
    context_recall      do the passages support the reference?          (needs reference)
    faithfulness        is every claim in the answer in the passages?
    answer_relevancy    does the answer address the question?

Ragas brings its own judge client, so this backend takes a provider and model of
its own rather than the swapkit LLM.
"""

from __future__ import annotations

import asyncio
import os

from swapkit.eval.base import Sample, Scores

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # keep eval runs private
METRICS = ("context_precision", "context_recall", "faithfulness", "answer_relevancy")


class RagasEvaluator:
    """Ragas metrics: context precision and recall, faithfulness, answer relevancy."""

    name = "ragas"

    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-4o-mini",
        metrics: list[str] | None = None,
        ollama_host: str = "http://localhost:11434",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
    ):
        try:
            import ragas  # noqa: F401
        except ImportError as error:
            raise ImportError("the ragas evaluator needs swapkit-eval[ragas]") from error
        self.metric_names = list(metrics or METRICS)
        unknown = set(self.metric_names) - set(METRICS)
        if unknown:
            raise ValueError(f"unknown ragas metrics: {sorted(unknown)}")
        llm, embeddings = _judge(provider, model, ollama_host, embedding_model)
        self.metrics = _build(llm, embeddings, self.metric_names)

    def evaluate(self, sample: Sample) -> Scores:
        return asyncio.run(self._score(sample))

    async def _score(self, sample: Sample) -> Scores:
        q, ctx, ans, ref = sample.question, sample.contexts, sample.response, sample.reference
        calls = {
            "context_precision": lambda m: m.ascore(
                user_input=q, reference=ref, retrieved_contexts=ctx
            ),
            "context_recall": lambda m: m.ascore(
                user_input=q, retrieved_contexts=ctx, reference=ref
            ),
            "faithfulness": lambda m: m.ascore(user_input=q, response=ans, retrieved_contexts=ctx),
            "answer_relevancy": lambda m: m.ascore(user_input=q, response=ans),
        }
        out: Scores = {}
        for name, metric in self.metrics.items():
            if name in ("context_precision", "context_recall") and not ref:
                out[name] = None
                continue
            try:
                result = await calls[name](metric)
                out[name] = float(result.value) if result.value is not None else None
            except Exception:  # one failed judge call should not sink the run
                out[name] = None
        return out


def _judge(provider: str, model: str, ollama_host: str, embedding_model: str):
    from ragas.llms.base import llm_factory

    if provider == "openai":
        from openai import AsyncOpenAI
        from ragas.embeddings import OpenAIEmbeddings

        client = AsyncOpenAI()
        return llm_factory(model, provider="openai", client=client), OpenAIEmbeddings(
            client=client, model="text-embedding-3-small"
        )
    if provider == "ollama":
        import instructor
        from openai import AsyncOpenAI
        from ragas.embeddings import OpenAIEmbeddings

        client = AsyncOpenAI(base_url=ollama_host.rstrip("/") + "/v1", api_key="ollama")
        llm = llm_factory(model, provider="openai", client=client, mode=instructor.Mode.JSON)
        return llm, OpenAIEmbeddings(client=client, model="nomic-embed-text")
    if provider == "anthropic":
        from anthropic import AsyncAnthropic
        from ragas.embeddings import HuggingFaceEmbeddings

        llm = llm_factory(model, provider="anthropic", client=AsyncAnthropic(), max_tokens=2048)
        return llm, HuggingFaceEmbeddings(model=embedding_model)
    raise ValueError(f"unknown ragas provider {provider!r} (openai, ollama or anthropic)")


def _build(llm, embeddings, names: list[str]) -> dict:
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        Faithfulness,
    )

    made = {
        "context_precision": lambda: ContextPrecisionWithReference(llm=llm),
        "context_recall": lambda: ContextRecall(llm=llm),
        "faithfulness": lambda: Faithfulness(llm=llm),
        "answer_relevancy": lambda: AnswerRelevancy(llm=llm, embeddings=embeddings),
    }
    return {name: made[name]() for name in names}
