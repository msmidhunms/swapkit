# eval

One runner, many evaluators. Pick any mix in config (`backends = ["retrieval", "llm_judge"]`):
`retrieval` and `answer_match` (deterministic, no key), `llm_judge` (any swapkit LLM with a
rubric) and `ragas` (Ragas 0.4 metrics). Writes a report folder with summary.json,
records.jsonl, scores.csv and report.md.
