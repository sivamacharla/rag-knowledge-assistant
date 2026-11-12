"""Hybrid retrieval: vector + keyword search, Reciprocal Rank Fusion, then reranking."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Protocol

from .cache import Cache
from .embeddings import Embedder
from .ingestion import Chunk
from .store import ScoredChunk, VectorStore
from .text import tokenize

CORPUS_VERSION_KEY = "corpus_version"


def rrf_fuse(result_lists: list[list[ScoredChunk]], k: int = 60) -> list[ScoredChunk]:
    """Reciprocal Rank Fusion: score = sum(1 / (k + rank)). Robust to the two searches using different score scales."""
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            scores[item.chunk.id] = scores.get(item.chunk.id, 0.0) + 1.0 / (k + rank)
            chunks[item.chunk.id] = item.chunk
    fused = [ScoredChunk(chunks[cid], score) for cid, score in scores.items()]
    fused.sort(key=lambda s: s.score, reverse=True)
    return fused


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]: ...


class NoopReranker:
    name = "none"

    def rerank(self, query, candidates, top_k):
        return candidates[:top_k]


class OverlapReranker:
    """Cheap offline reranker: query-term coverage and phrase (bigram) matches, blended with the fused rank score."""

    name = "overlap"

    def rerank(self, query, candidates, top_k):
        q_tokens = tokenize(query)
        q_terms, q_bigrams = set(q_tokens), set(zip(q_tokens, q_tokens[1:]))
        if not candidates or not q_terms:
            return candidates[:top_k]
        best_fused = max(c.score for c in candidates) or 1.0
        rescored = []
        for cand in candidates:
            tokens = tokenize(cand.chunk.text)
            coverage = len(q_terms & set(tokens)) / len(q_terms)
            phrase = len(q_bigrams & set(zip(tokens, tokens[1:]))) / len(q_bigrams) if q_bigrams else 0.0
            score = 0.6 * coverage + 0.25 * phrase + 0.15 * (cand.score / best_fused)
            rescored.append(ScoredChunk(cand.chunk, round(score, 6)))
        rescored.sort(key=lambda s: s.score, reverse=True)
        return rescored[:top_k]


class CrossEncoderReranker:
    """Neural reranker (requires `pip install sentence-transformers`)."""

    name = "cross-encoder"

    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model)

    def rerank(self, query, candidates, top_k):
        if not candidates:
            return []
        scores = self.model.predict([(query, c.chunk.text) for c in candidates])
        rescored = [ScoredChunk(c.chunk, float(s)) for c, s in zip(candidates, scores)]
        rescored.sort(key=lambda s: s.score, reverse=True)
        return rescored[:top_k]


def make_reranker(name: str) -> Reranker:
    if name == "cross-encoder":
        return CrossEncoderReranker()
    if name == "none":
        return NoopReranker()
    return OverlapReranker()


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        reranker: Reranker,
        cache: Cache,
        candidate_k: int = 20,
        cache_ttl: int = 600,
    ):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.cache = cache
        self.candidate_k = candidate_k
        self.cache_ttl = cache_ttl

    def _cache_key(self, query: str, k: int, doc_ids: list[str] | None) -> str:
        version = self.cache.get_int(CORPUS_VERSION_KEY)
        payload = json.dumps([query.strip().lower(), k, sorted(doc_ids or []), self.reranker.name, version])
        return "retrieval:" + hashlib.sha256(payload.encode()).hexdigest()

    def invalidate(self) -> None:
        """Bump the corpus version so cached retrievals from before an ingest/delete are never served."""
        self.cache.incr(CORPUS_VERSION_KEY)

    def retrieve(self, query: str, k: int = 5, doc_ids: list[str] | None = None) -> tuple[list[ScoredChunk], bool]:
        """Return (results, cache_hit)."""
        key = self._cache_key(query, k, doc_ids)
        cached = self.cache.get_json(key)
        if cached is not None:
            return [ScoredChunk(Chunk(**item["chunk"]), item["score"]) for item in cached], True

        vector = self.embedder.embed([query])[0]
        semantic = self.store.vector_search(vector, self.candidate_k, doc_ids)
        lexical = self.store.keyword_search(query, self.candidate_k, doc_ids)
        fused = rrf_fuse([semantic, lexical])[: self.candidate_k]
        results = self.reranker.rerank(query, fused, k)

        self.cache.set_json(key, [{"chunk": asdict(r.chunk), "score": r.score} for r in results], self.cache_ttl)
        return results, False
