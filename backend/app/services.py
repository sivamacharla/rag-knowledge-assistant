"""Wires providers together based on configuration."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from .cache import Cache, MemoryCache, RedisCache
from .config import Settings
from .embeddings import Embedder, HashingEmbedder, OpenAIEmbedder
from .generation import ExtractiveGenerator, Generator, OpenAIGenerator
from .ingestion import SUPPORTED_EXTENSIONS, Document, ingest_document
from .retrieval import Retriever, make_reranker
from .store import MemoryStore, PgVectorStore, VectorStore

log = logging.getLogger("rag")


@dataclass
class Services:
    settings: Settings
    store: VectorStore
    embedder: Embedder
    generator: Generator
    cache: Cache
    retriever: Retriever

    def ingest(self, filename: str, data: bytes) -> Document:
        document = ingest_document(filename, data, self.settings.chunk_size, self.settings.chunk_overlap)
        vectors = self.embedder.embed([c.text for c in document.chunks])
        self.store.add(document, vectors)
        self.retriever.invalidate()
        return document

    def delete(self, doc_id: str) -> bool:
        deleted = self.store.delete_document(doc_id)
        if deleted:
            self.retriever.invalidate()
        return deleted

    def seed(self, directory: str | Path) -> int:
        count = 0
        for path in sorted(Path(directory).glob("*")):
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                self.ingest(path.name, path.read_bytes())
                count += 1
        return count


def build_services(settings: Settings, *, store: VectorStore | None = None, cache: Cache | None = None) -> Services:
    if settings.offline:
        embedder: Embedder = HashingEmbedder(settings.embedding_dim)
        generator: Generator = ExtractiveGenerator()
    else:
        embedder = OpenAIEmbedder(settings.openai_api_key, settings.openai_embedding_model, settings.embedding_dim)
        generator = OpenAIGenerator(settings.openai_api_key, settings.openai_chat_model)

    if store is None:
        store = PgVectorStore(settings.database_url, settings.embedding_dim) if settings.database_url else MemoryStore()
    if cache is None:
        if settings.redis_url:
            try:
                cache = RedisCache(settings.redis_url)
            except Exception as exc:  # degrade gracefully: caching is an optimisation, not a requirement
                log.warning("Redis unavailable (%s); using in-memory cache", exc)
                cache = MemoryCache()
        else:
            cache = MemoryCache()

    retriever = Retriever(
        store,
        embedder,
        make_reranker(settings.reranker),
        cache,
        candidate_k=settings.candidate_k,
        cache_ttl=settings.cache_ttl_seconds,
    )
    return Services(settings, store, embedder, generator, cache, retriever)
