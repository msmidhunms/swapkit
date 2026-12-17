"""Embedders. All return L2-normalised float32 rows.

| name                  | what it is                                                    |
|-----------------------|---------------------------------------------------------------|
| hashing               | feature hashing of words, word pairs and character trigrams;  |
|                       | numpy only, no download, nothing to fit: offline tests and CI |
| sentence_transformers | a local model, BAAI/bge-small-en-v1.5 by default (MPS/CUDA/CPU)|
| openai_compat         | any OpenAI-compatible /embeddings API: OpenAI, Ollama, vLLM   |
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
import zlib

import numpy as np

from swapkit.rag.base import normalize

TOKEN = re.compile(r"[a-z0-9+#]+")


class HashingEmbedder:
    """Feature hashing of words, word pairs and character trigrams. Offline, nothing to fit."""

    def __init__(self, dims: int = 1024):
        self.dims = dims
        self.name = f"hashing:{dims}"

    def _features(self, text: str) -> list[str]:
        words = TOKEN.findall(text.lower())
        found = [f"w:{w}" for w in words]
        found += [f"b:{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
        for word in words:
            padded = f"#{word}#"
            found += [f"t:{padded[i : i + 3]}" for i in range(len(padded) - 2)]
        return found

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dims, dtype=np.float32)
        for feature in self._features(text):
            h = zlib.crc32(feature.encode())  # stable across runs, unlike hash()
            vector[h % self.dims] += 1.0 if (h >> 31) & 1 else -1.0
        return vector

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dims), dtype=np.float32)
        return normalize(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class SentenceTransformerEmbedder:
    """A local sentence-transformers model (needs swapkit-rag[local])."""

    BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64):
        import torch
        from sentence_transformers import SentenceTransformer

        device = (
            "mps"
            if torch.backends.mps.is_available()
            else "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
        self.model_name, self.batch_size = model, batch_size
        self.name = f"sentence-transformers:{model}"
        self.model = SentenceTransformer(model, device=device)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True)
        return normalize(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        prefix = self.BGE_QUERY_PREFIX if "bge" in self.model_name.lower() else ""
        return self.embed_documents([prefix + text])[0]


class OpenAICompatEmbedder:
    """Any OpenAI-compatible /embeddings API (OpenAI, Ollama at http://localhost:11434/v1)."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        batch_size: int = 128,
        timeout: float = 120.0,
    ):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.api_key_env, self.batch_size, self.timeout = api_key_env, batch_size, timeout
        self.name = f"openai_compat:{model}"

    def _embed(self, texts: list[str]) -> np.ndarray:
        key = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        headers = {"content-type": "application/json"}
        if key:
            headers["authorization"] = f"Bearer {key}"
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            body = json.dumps({"model": self.model, "input": texts[i : i + self.batch_size]})
            request = urllib.request.Request(
                f"{self.base_url}/embeddings", data=body.encode(), headers=headers, method="POST"
            )
            with urllib.request.urlopen(request, timeout=self.timeout) as response:  # noqa: S310
                rows += [d["embedding"] for d in json.loads(response.read())["data"]]
        return normalize(np.array(rows))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text])[0]
