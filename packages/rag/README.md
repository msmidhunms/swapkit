# rag

Put documents in, get the best passages out, behind one small interface: `ingest` and
`retrieve`. Three parts can each be swapped in config:

| part | choices | decides |
|---|---|---|
| retriever | `bm25`, `dense`, `hybrid` | how passages are scored |
| embedder | `hashing`, `sentence_transformers`, `openai_compat` | how text becomes vectors (`dense` and `hybrid` only) |
| chunker | `paragraph`, `window` | how documents are cut into passages |

Switching any of them is one line of config; your code stays the same.

## Installation

See [Installation](../../README.md#installation) in the main README. In short:

```sh
# inside a clone of swapkit
uv sync --all-packages

# or in your own project
uv add "swapkit-rag @ git+https://github.com/msmidhunms/swapkit#subdirectory=packages/rag"
```

`rag` needs `core` and numpy. Everything works offline with the default `hashing`
embedder. For local neural embeddings, add the `local` extra, which installs
sentence-transformers and PyTorch, a large download:

```sh
uv sync --all-packages --extra local                                                  # in swapkit
uv add "swapkit-rag[local] @ git+https://github.com/msmidhunms/swapkit#subdirectory=packages/rag"  # elsewhere
```

## Quick start

```python
from swapkit.rag import Document, open_rag

rag = open_rag("hybrid")      # or "bm25" / "dense"; hashing embedder, paragraph chunker
rag.ingest([
    Document("raft", "Raft is a consensus algorithm for managing a replicated log."),
    Document("rust", "The Rust book teaches ownership and borrowing."),
])

for hit in rag.retrieve("consensus algorithm", k=3):
    print(hit.rank, hit.score, hit.chunk.doc_id, hit.chunk.text)
```

## The retrievers

| retriever | how it scores | strong at | weak at |
|---|---|---|---|
| `bm25` | keyword search (Okapi BM25) | rare exact words: names, `TLA+`, error codes | misspellings, other word forms ("replicated" vs "replication") |
| `dense` | similarity of embeddings | misspellings and, with a neural embedder, meaning | rare exact words |
| `hybrid` | both, merged by rank (Reciprocal Rank Fusion) | both of the above | it does both, so it is the slowest |

`hybrid` is the default. It merges the two rankings by position, adding `1 / (rrf_k + rank)`
for each, so it never has to compare a BM25 score with an embedding score.

All three keep their chunks in memory. `dense` compares the query with every chunk,
which is fine up to a few hundred thousand chunks.

## The embedders

| embedder | what it is | needs |
|---|---|---|
| `hashing` | hashes words, word pairs and letter triples into a vector; matches spelling, not meaning | nothing: offline, instant, used by the tests |
| `sentence_transformers` | a local model, `BAAI/bge-small-en-v1.5` by default; matches meaning | the `local` extra; downloads the model on first use; runs on Apple Silicon (MPS), CUDA or CPU |
| `openai_compat` | any OpenAI-compatible `/embeddings` API: OpenAI, Ollama, vLLM | an API key, or a local server such as Ollama |

## The chunkers

- **`paragraph`** (default) keeps a short document whole. A long one is cut at blank
  lines into pieces of about `max_chars`. Each piece repeats the last paragraph of the
  one before, so a heading stays with the text it introduces.
- **`window`** cuts fixed-size slices of `size` characters that overlap by `overlap`,
  for text without paragraphs, such as transcripts or logs.

Chunk ids are the document id plus a number: `raft#0`, `raft#1`. A chunk keeps its
document's `metadata`.

## Using it from config

Put a `[rag]` section in your settings file. Each part has a `backend` line and a table
of options per choice:

```toml
# settings.toml
[rag]
backend = "hybrid"                 # bm25 | dense | hybrid

[rag.hybrid]
rrf_k = 60

[rag.embedder]
backend = "hashing"                # hashing | sentence_transformers | openai_compat

[rag.embedder.sentence_transformers]
model = "BAAI/bge-small-en-v1.5"

[rag.chunker]
backend = "paragraph"              # paragraph | window

[rag.chunker.paragraph]
max_chars = 1200
```

```python
from swapkit.core import load_config
from swapkit.rag import open_rag

config = load_config("settings.toml")
rag = open_rag(config.section("rag"))
```

Options for the choices you are not using stay in the file, so switching back is the
same one-line change. An environment variable overrides the file without editing it:

```sh
SWAPKIT__RAG__BACKEND=bm25 uv run python app.py
SWAPKIT__RAG__EMBEDDER__BACKEND=sentence_transformers uv run python app.py
```

`bm25` never creates an embedder, so it works even when the embedder named in config
is not installed.

### Options

| choice | option | default | meaning |
|---|---|---|---|
| `bm25` | `k1` | `1.5` | how fast repeated words stop adding to the score |
| | `b` | `0.75` | how much long chunks are penalised |
| `dense` | `query_template` | `"{query}"` | wraps the query before embedding, e.g. `"query: {query}"` for E5 models |
| `hybrid` | `rrf_k` | `60` | higher evens out the ranks; lower favours the top few |
| | `candidates` | `50` | how many results to take from each retriever before merging |
| | `max_per_document` | `0` | most chunks from one document in the results (`0`: no limit) |
| | `query_template` | `"{query}"` | as for `dense` |
| `hashing` | `dims` | `1024` | vector size |
| `sentence_transformers` | `model` | `"BAAI/bge-small-en-v1.5"` | any sentence-transformers model; BGE models get their query prefix automatically |
| | `batch_size` | `64` | |
| `openai_compat` | `model` | `"text-embedding-3-small"` | |
| | `base_url` | `"https://api.openai.com/v1"` | |
| | `api_key_env` | `"OPENAI_API_KEY"` | environment variable holding the key; `""` sends none |
| | `batch_size` | `128` | texts per request |
| `paragraph` | `max_chars` | `1200` | target piece size |
| | `overlap_paragraphs` | `1` | paragraphs repeated from the previous piece |
| | `min_chars` | `1` | shorter pieces are dropped |
| `window` | `size` | `800` | characters per piece |
| | `overlap` | `100` | characters shared with the previous piece |
| | `min_chars` | `1` | shorter pieces are dropped |

For example, local embeddings through [Ollama](https://ollama.com):

```toml
[rag.embedder]
backend = "openai_compat"

[rag.embedder.openai_compat]
model = "nomic-embed-text"
base_url = "http://localhost:11434/v1"
api_key_env = ""
```

## The interface

Every retriever has these two methods (the `Retriever` protocol):

```python
rag.ingest(documents) -> int        # chunk and index; returns how many chunks were added
rag.retrieve(query, k=5) -> list[Hit]
```

- `Document(id, text, metadata={})` is what you put in.
- `Hit(chunk, score, rank, debug)` is what you get back, best first. `rank` starts at
  1. `score` is only comparable within one retriever. In `hybrid`, `debug` holds each
  hit's `dense_rank` and `bm25_rank` (`None` if that retriever did not find it).
- `ingest` adds to what is already there. Ingesting the same document twice indexes it
  twice, with the same chunk ids, so rebuild the index (or load a saved one) instead of
  re-ingesting.

### Saving and loading

The built-in retrievers can save their index to a folder and load it back:

```python
rag.save("data/index")              # chunks.jsonl, meta.json, and embeddings.npy for dense/hybrid

rag = open_rag(config.section("rag"))
rag.load("data/index")              # replaces what is in memory; returns the chunk count
```

If the index was saved with a different embedder, `load` embeds the chunks again
rather than mixing two kinds of vectors.

## Adding your own part

Register a retriever, embedder or chunker in your app:

```python
from swapkit.rag import chunkers

@chunkers.register("sentences")
class SentenceChunker:
    def split(self, document):
        ...   # return a list of rag.Chunk
```

Or, from a separate package, declare it as an entry point in that package's
`pyproject.toml`:

```toml
[project.entry-points."swapkit.rag"]              # retrievers
faiss = "my_package.faiss_retriever:FaissRetriever"

[project.entry-points."swapkit.rag.embedders"]
cohere = "my_package.cohere:CohereEmbedder"

[project.entry-points."swapkit.rag.chunkers"]
sentences = "my_package.chunking:SentenceChunker"
```

Then `backend = "sentences"` picks it. A retriever needs `ingest` and `retrieve`, and
is given `chunker=` and `embedder=` if its constructor takes them. An embedder needs a
`name` and `embed_documents` / `embed_query` returning L2-normalised float32 numpy
arrays.

## Demo

[`examples/demo.py`](examples/demo.py) runs the same five documents and three
questions against all three retrievers, offline.

```sh
uv run python packages/rag/examples/demo.py             # index goes to a temporary folder
uv run python packages/rag/examples/demo.py data/demo   # or keep it in a folder
```

It shows how a document is chunked, what each retriever finds, how `hybrid` merges
the two rankings, that metadata stays with each chunk, and saving and loading the index.

Output on macOS:

```text
=== chunking (paragraph, max_chars=120) ===
raft#0: 'Raft is a consensus algorithm for managing a replicated log.'
raft#1: 'Raft is a consensus algorithm for managing a replicated log.\n\nA leader is elected by majority vote; it accepts entries from clients and replicates them to followers.'
raft#2: 'A leader is elected by majority vote; it accepts entries from clients and replicates them to followers.\n\nIf the leader fails, a new election starts after a randomized timeout.'

=== backend = 'bm25' (9 chunks from 5 documents) ===
'TLA+ model checker'               -> tla#1 (4.25049), tla#0 (1.79354)
'distribted concensus algoritm'    -> nothing
'how is a new leader elected'      -> raft#2 (4.40669), raft#1 (2.42254)

=== backend = 'dense' (9 chunks from 5 documents) ===
'TLA+ model checker'               -> tla#1 (0.38079), tla#0 (0.22678), raft#2 (0.06914)
'distribted concensus algoritm'    -> raft#0 (0.27273), tla#0 (0.22454), raft#1 (0.19239)
'how is a new leader elected'      -> raft#2 (0.46333), raft#1 (0.32318), raft#0 (0.18593)

=== backend = 'hybrid' (9 chunks from 5 documents) ===
'TLA+ model checker'               -> tla#1 (0.03279), tla#0 (0.03226), raft#2 (0.01587)
'distribted concensus algoritm'    -> raft#0 (0.01639), tla#0 (0.01613), raft#1 (0.01587)
'how is a new leader elected'      -> raft#2 (0.03279), raft#1 (0.03226), raft#0 (0.01587)

=== hybrid 'replication of the log': each hit's rank in dense and in bm25 ===
1. ddia#0  dense #1, bm25 #2
2. raft#0  dense #3, bm25 #1
3. ddia#1  dense #2, bm25 #3

=== metadata travels with each chunk ===
rust#0: kind='book'

=== save and load ===
saved to <folder>/index, loaded 9 chunks
after loading: raft#2 (0.03279)

index kept in <temp folder>
```

`<temp folder>` is a new temporary folder on each run, unless you pass one.

In the chunking output, `raft#1` and `raft#2` each start with the last paragraph of
the piece before: that is the one-paragraph overlap.

What it shows:

- **`TLA+ model checker`**: every retriever finds `tla`; BM25 matches the exact words.
- **`distribted concensus algoritm`** (misspelt): BM25 finds nothing, because no word
  matches exactly. The `hashing` embedder still finds `raft`, since the misspelt words
  share most of their letter triples with the right ones.
- **`replication of the log`**: BM25 ranks `raft#0` first (it has "log"), the
  embeddings rank `ddia#0` first ("replication" and "replicated" look alike), and
  `hybrid` merges the two.

The `hashing` embedder matches spelling, not meaning: "car" and "automobile" look
nothing alike to it. Switch to `sentence_transformers` or `openai_compat` for that.

## Tests

```sh
uv run pytest packages/rag
```
