# rag

Ingest documents and retrieve passages behind one small interface: `ingest`, `retrieve`.
Retrievers (`bm25`, `dense`, `hybrid`), embedders (`hashing`, `sentence_transformers`,
`openai_compat`) and chunkers (`paragraph`, `window`) are each picked in config.
