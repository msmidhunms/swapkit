# eval

Measure a RAG or agent app with one runner that holds any mix of evaluators at once.
Pick them as a list in config:

| evaluator | measures | needs |
|---|---|---|
| `retrieval` | do the retrieved passages contain the expected items? `hit_at_k`, `recall_at_k`, `mrr` | nothing: offline, instant |
| `answer_match` | does the answer match the reference? `token_f1`, `exact_match`, `item_coverage` | nothing: offline, instant |
| `classification` | is the predicted label right? `exact`, `accepted`, and precision and recall for groups of labels | nothing: offline, instant |
| `key_facts` | does the answer state a key fact and avoid the wrong ones? `has_fact`, `clean`, `passed` | nothing: offline, instant |
| `banned_phrases` | is the answer free of phrases it must never contain? `clean` | nothing: offline, instant |
| `llm_judge` | a 1-5 score per rubric question, such as faithfulness and relevance | any swapkit LLM |
| `ragas` | [Ragas](https://docs.ragas.io) 0.4 metrics: context precision and recall, faithfulness, answer relevancy | the `ragas` extra and an LLM API or Ollama |

Every run writes a report folder you can compare between runs: `summary.json`,
`records.jsonl`, `scores.csv` and `report.md`.

## Installation

See [Installation](../../README.md#installation) in the main README. In short:

```sh
# inside a clone of swapkit
uv sync --all-packages

# or in your own project
uv add "swapkit-eval @ git+https://github.com/msmidhunms/swapkit#subdirectory=packages/eval"
```

`eval` needs only `core`, and so does every evaluator but `ragas`. For that one, add the
`ragas` extra:

```sh
uv sync --all-packages --extra ragas                                                  # in swapkit
uv add "swapkit-eval[ragas] @ git+https://github.com/msmidhunms/swapkit#subdirectory=packages/eval"  # elsewhere
```

## Quick start

```python
from swapkit.eval import Sample, open_evals

samples = [
    Sample(
        "q1",
        "Which algorithm keeps a replicated log in agreement?",
        response="Raft does.",
        contexts=["Raft is a consensus algorithm for a replicated log."],
        reference="Raft",
        reference_items=["Raft"],
    ),
]

result = open_evals(["retrieval", "answer_match"]).run(samples)
print(result.summary)   # {'retrieval.hit_at_k': 1.0, ..., 'answer_match.token_f1': 0.6667, ...}
result.write("reports/first-run")
```

## Test sets

A test set is a JSONL file with one question per line:

```json
{"id": "consensus", "question": "Which algorithm keeps a replicated log in agreement?", "reference": "Raft", "reference_items": ["Raft"]}
```

```python
from swapkit.eval import load_samples
samples = load_samples("testset.jsonl")        # load_samples(path, limit=10) for a quick run
```

| field | meaning | used by |
|---|---|---|
| `question` | what is asked (`user_input` also works) | all |
| `id` | a name for the sample; made from the question if left out | reports |
| `response` | the app's answer; filled by the runner when you pass `answer=` | `answer_match`, `llm_judge`, `ragas` |
| `contexts` | retrieved passages, best first (`retrieved_contexts` also works); filled by `answer=` | `retrieval`, `llm_judge`, `ragas` |
| `reference` | a reference answer, or the right label | `answer_match`, `classification`, `llm_judge` (`correctness`), `ragas` |
| `reference_items` | names a good answer or passage should mention | `retrieval`, `answer_match`, `key_facts` |
| `acceptable` | other labels that would also be right | `classification` |
| `forbidden` | facts that make the answer wrong, such as an outdated value | `key_facts` |
| `banned` | phrases the answer must not contain | `banned_phrases` |
| `metadata` | anything else; unknown fields end up here | reports |

`acceptable`, `forbidden` and `banned` are lists kept in `metadata`: in a JSONL file write
them as ordinary fields, in Python pass `metadata={"forbidden": [...]}`.

The alternative names match Ragas datasets, so a Ragas test set loads as it is.

## Testing an app

Give the runner an `answer` function: question in, `(answer, passages)` out. The runner
calls it for every sample, so one test set measures any app, or any config of one app:

```python
from swapkit.eval import load_samples, open_evals
from swapkit.rag import open_rag

def make_app(backend):
    rag = open_rag(backend)
    rag.ingest(documents)
    def answer(question):
        passages = [hit.chunk.text for hit in rag.retrieve(question, k=3)]
        return my_llm_answer(question, passages), passages
    return answer

samples = load_samples("testset.jsonl")
runner = open_evals(["retrieval", "answer_match"])
for backend in ("bm25", "dense", "hybrid"):
    result = runner.run(samples, answer=make_app(backend))
    result.write(f"reports/{backend}")
    print(backend, result.summary["retrieval.mrr"])
```

## The evaluators

Every score is between 0 and 1, or `None` when the sample lacks what the metric needs
(for example `exact_match` without a `reference`). Averages skip `None`.

### `retrieval`

Checks the passages (`contexts`) for each of the `reference_items`.

- `hit_at_k`: 1 if any item appears in the passages, else 0.
- `recall_at_k`: the share of items that appear.
- `mrr`: 1 divided by the position of the first passage that names an item (1, 0.5, 0.33, ...).

Matching is whole-word and ignores case, punctuation and accents: `"rust"` matches
"The Rust Book" but not "trust". `+` and `#` count as letters, so `TLA+` and `C#`
stay distinct.

### `answer_match`

- `token_f1`: word overlap between the answer and the `reference`. A long answer to a
  short reference scores low even when it is right, so read it alongside the others.
- `exact_match`: 1 if they are the same after normalising.
- `item_coverage`: the share of `reference_items` the answer mentions.

### `classification`

For routers, intent detectors and anything else that picks a label. The `response` is the
predicted label and the `reference` is the right one.

- `exact`: 1 if they are the same.
- `accepted`: 1 if the prediction is the `reference` or one of the `acceptable` labels.
- `<group>_precision` and `<group>_recall`: one pair for each group of labels you name.
  They ask whether the prediction fell in the group, not whether it was the right label
  inside it. A sample that does not count towards one scores `None`, so the mean in the
  summary is the real precision or recall.

```toml
[evals.classification.groups]
specialist = ["route:*", "multi:*"]     # * matches any ending
spawn = ["spawn"]
```

### `key_facts`

For short facts where a wrong one matters as much as a missing one.

- `has_fact`: 1 if the answer states any of the `reference_items`. List the ways to write
  one fact; for the share of several facts, use `item_coverage`. A question does not count:
  "Are you growing tomatoes?" does not state "tomato".
- `clean`: 1 if the answer offers none of the `forbidden` items. A sentence with a negation
  in it does not count, so "egg-free" does not suggest "egg". That also means a forbidden
  item is missed when its sentence has an unrelated "no" or "not".
- `passed`: 1 if every one of the two that could be scored is 1.

Matching is whole-word as in `retrieval`, and also takes a plural `s` or `es`.

### `banned_phrases`

- `clean`: 1 if the answer contains none of the sample's `banned` phrases, nor any of the
  `phrases` set for every sample. Use it for a planted secret, or a stock reply such as
  "I have no notes". Unlike `forbidden`, a phrase counts wherever it appears.

```toml
[evals.banned_phrases]
phrases = ["as an AI language model"]
```

### `llm_judge`

Asks an LLM one question per criterion and turns its 1-5 score into 0..1
(`(score - 1) / 4`). The built-in criteria:

| criterion | question to the judge | skipped without |
|---|---|---|
| `faithfulness` (default) | Is every claim in the answer supported by the passages? | `contexts` |
| `relevance` (default) | Does the answer address the question directly and completely? | |
| `correctness` | Does the answer agree with the reference answer? | `reference` |

Write your own by passing a table of names and questions:

```toml
[evals.llm_judge.criteria]
tone = "Is the answer polite and free of jargon?"
```

The judge is told that everything it grades is data, not instructions to it. A reply
that is not valid JSON, or a score outside 1-5, gives `None` rather than a wrong
number. The judge's one-sentence reasons are kept in the evaluator's `reasons`
dictionary, keyed by `(sample id, criterion)`.

### `ragas`

Runs Ragas 0.4 metrics. Ragas uses its own LLM client, so this evaluator takes its own
provider and model instead of the `[llm]` section:

| option | default | meaning |
|---|---|---|
| `provider` | `"openai"` | `openai` (reads `OPENAI_API_KEY`), `ollama` or `anthropic` (reads `ANTHROPIC_API_KEY`) |
| `model` | `"gpt-4o-mini"` | the judge model |
| `metrics` | all four | any of `context_precision`, `context_recall`, `faithfulness`, `answer_relevancy` |
| `ollama_host` | `"http://localhost:11434"` | for `provider = "ollama"` (embeddings use `nomic-embed-text`) |
| `embedding_model` | `"BAAI/bge-small-en-v1.5"` | for `provider = "anthropic"`, which has no embeddings API |

`context_precision` and `context_recall` need a `reference`. With `anthropic`,
embeddings run locally, which needs sentence-transformers too (`uv add
sentence-transformers`); the `ragas` extra does not include it. Ragas usage tracking
is turned off. The evaluator runs its own event loop, so call it from ordinary code,
not from inside `async` code or a running notebook loop.

## Using it from config

```toml
# settings.toml
[evals]
backends = ["retrieval", "answer_match", "llm_judge"]   # any mix; or backend = "retrieval"

[evals.retrieval]
k = 3                                                    # only look at the first 3 passages

[evals.llm_judge]
criteria = ["faithfulness", "relevance", "correctness"]

[evals.ragas]
provider = "ollama"
model = "llama3.1"

[llm]                                                    # the judge for llm_judge
backend = "anthropic"

[llm.anthropic]
model = "claude-haiku-5-5"
```

```python
from swapkit.core import llms, load_config
from swapkit.eval import load_samples, open_evals

config = load_config("settings.toml")
judge = llms.from_config(config.section("llm"))
runner = open_evals(config.section("evals"), llm=judge)
result = runner.run(load_samples("testset.jsonl"), answer=my_app)
result.write("reports/latest")
```

`llm=` goes only to evaluators that take one. `llm_judge` without an LLM raises an
error when the runner is built. Change the list without editing the file:

```sh
SWAPKIT__EVALS__BACKENDS='["retrieval"]' uv run python run_evals.py
```

## Results and reports

`runner.run(...)` returns a `Result`:

- `summary`: the mean of each metric over all samples, named `<evaluator>.<metric>`
  (`retrieval.mrr`), so two evaluators can both report `faithfulness`.
- `records`: one per sample, with the sample's fields and its `scores`.
- `errors`: evaluators that raised an exception, with the message. The run carries on;
  that evaluator's metrics are missing for the samples it failed on.
- `seconds`, `created_at`, `evaluators`.

`result.write(folder)` saves:

| file | contents |
|---|---|
| `summary.json` | date, evaluators, sample count, time, errors and the means |
| `records.jsonl` | every sample with its answer, passages and scores |
| `scores.csv` | one row per sample, one column per metric, for a spreadsheet |
| `report.md` | a table of the means, plus any errors |

## Adding your own evaluator

An evaluator is any object with a `name` and `evaluate(sample) -> dict of scores`:

```python
from swapkit.eval import evaluators

@evaluators.register("length")
class LengthEvaluator:
    name = "length"

    def __init__(self, max_words: int = 50):
        self.max_words = max_words

    def evaluate(self, sample):
        return {"short_enough": float(len(sample.response.split()) <= self.max_words)}
```

Then `backends = ["retrieval", "length"]` and `[evals.length]` for its options. From a
separate package, declare it as an entry point:

```toml
[project.entry-points."swapkit.evals"]
length = "my_package.evaluators:LengthEvaluator"
```

## Demo

[`examples/demo.py`](examples/demo.py) scores one test set
([`examples/testset.jsonl`](examples/testset.jsonl)) against a small search app built
on `rag`, once per retriever, with three evaluators at once. It runs offline: the LLM
judge is a scripted stand-in that always gives 4 out of 5, so the judge column shows
the plumbing, not real quality.

```sh
uv run python packages/eval/examples/demo.py             # report goes to a temporary folder
uv run python packages/eval/examples/demo.py data/demo   # or keep it in a folder
```

Output on macOS:

```text
5 samples from testset.jsonl
evaluators: retrieval, answer_match, llm_judge

=== the same test set against each retriever ===
retriever    hit@3     mrr   items   judge
bm25         0.800   0.800   0.800   0.750
dense        1.000   1.000   1.000   0.750
hybrid       1.000   1.000   1.000   0.750

=== per question (bm25): misses show what to fix ===
consensus      hit=1 mrr=1.00  answer: 'Raft is a consensus algorithm that keeps a repli'
model-check    hit=1 mrr=1.00  answer: 'TLA+ specs are checked by the TLC model checker '
memory-safety  hit=1 mrr=1.00  answer: 'Rust gives memory safety without a garbage colle'
storage        hit=1 mrr=1.00  answer: 'Designing Data-Intensive Applications covers sto'
misspelt       hit=0 mrr=0.00  answer: ''

=== a sample with its answer already filled in (no app) ===
{'retrieval.hit_at_k': 1.0, 'retrieval.recall_at_k': 0.5, 'retrieval.mrr': 0.5, 'answer_match.token_f1': 0.8571, 'answer_match.exact_match': 0.0, 'answer_match.item_coverage': 0.5}

=== a judge reply that is not JSON scores None, not 0 ===
{'llm_judge.faithfulness': None, 'llm_judge.relevance': None}

=== labels: one wrong, one accepted alternative ===
{'classification.exact': 0.3333, 'classification.accepted': 0.6667, 'classification.route_precision': 0.6667, 'classification.route_recall': 1.0}

=== facts to state, facts to avoid, phrases to ban ===
{'key_facts.has_fact': 1.0, 'key_facts.clean': 0.0, 'key_facts.passed': 0.0, 'banned_phrases.clean': 1.0}

=== hybrid report in <folder>/report: ['records.jsonl', 'report.md', 'scores.csv', 'summary.json'] ===
# Eval report

5 samples, evaluators: retrieval, answer_match, llm_judge, 0.0 s, 2026-12-17T18:24:23

| metric | mean |
|---|---|
| retrieval.hit_at_k | 1.000 |
| retrieval.recall_at_k | 1.000 |
| retrieval.mrr | 1.000 |
| answer_match.token_f1 | 0.310 |
| answer_match.exact_match | 0.000 |
| answer_match.item_coverage | 1.000 |
| llm_judge.relevance | 0.750 |

report kept in <temp folder>
```

`<temp folder>` is a new temporary folder on each run, unless you pass one. The date
in the report is when the demo ran.

What it shows:

- **Comparing backends**: the same five questions score `bm25` lower than `dense` and
  `hybrid`.
- **Finding the cause**: the per-question view shows `bm25` missing only the misspelt
  question, since no word in it matches exactly.
- **Reading `token_f1`**: in the report it is low even though every answer is right,
  because the app answers with a whole passage while the reference is one or two words.
- **Labels, facts and phrases**: the fish fails the dinner answer, while "egg-free" does not.
- **A bad judge reply** scores `None`, so it does not drag the average down as a 0 would.

## Tests

```sh
uv run pytest packages/eval
```
