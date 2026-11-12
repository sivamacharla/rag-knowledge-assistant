"""Embedding providers: OpenAI Embeddings API, plus a deterministic offline fallback."""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from .text import tokenize


class Embedder(Protocol):
    dim: int
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Feature-hashing embedder over unigrams and bigrams.

    It is lexical rather than semantic, but it is deterministic, free, and needs no
    network, so the full pipeline (and CI) runs without an API key.
    """

    name = "hashing"

    def __init__(self, dim: int = 1536):
        self.dim = dim

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize(text)
        features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        for feature in features:
            digest = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
            vec[digest % self.dim] += 1.0 if digest >> 63 else -1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t).tolist() for t in texts]


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, api_key: str, model: str = "text-embedding-3-small", dim: int = 1536, batch_size: int = 96):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, max_retries=3, timeout=30)
        self.model = model
        self.dim = dim
        self.batch_size = batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [t.replace("\n", " ") for t in texts[start : start + self.batch_size]]
            response = self.client.embeddings.create(model=self.model, input=batch, dimensions=self.dim)
            vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        return vectors
