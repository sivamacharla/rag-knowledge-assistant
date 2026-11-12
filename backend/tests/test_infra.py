"""Integration tests against real PostgreSQL/pgvector and Redis. Skipped unless the URLs are set (CI sets them)."""

import os
import uuid

import pytest

from app.config import Settings
from app.services import build_services

from .conftest import SAMPLE_DOCS

DATABASE_URL = os.getenv("TEST_DATABASE_URL")
REDIS_URL = os.getenv("TEST_REDIS_URL")


@pytest.mark.skipif(not DATABASE_URL, reason="TEST_DATABASE_URL not set")
def test_pgvector_store_end_to_end():
    from app.store import PgVectorStore

    store = PgVectorStore(DATABASE_URL, dim=512)
    store.reset()
    services = build_services(Settings(openai_api_key=None, embedding_dim=512), store=store)
    assert services.seed(SAMPLE_DOCS) == 4
    assert len(store.list_documents()) == 4

    results, _ = services.retriever.retrieve("minimum password length", k=3)
    assert results[0].chunk.source == "security_policy.md"
    assert store.keyword_search("parental leave weeks", k=3)[0].chunk.source == "time_off_policy.md"

    doc_id = store.list_documents()[0]["doc_id"]
    assert store.delete_document(doc_id) and not store.delete_document(doc_id)
    store.reset()


@pytest.mark.skipif(not REDIS_URL, reason="TEST_REDIS_URL not set")
def test_redis_cache_and_sessions():
    from app.cache import RedisCache

    cache = RedisCache(REDIS_URL, prefix=f"test:{uuid.uuid4().hex}:")
    cache.set_json("k", {"a": 1}, ttl=30)
    assert cache.get_json("k") == {"a": 1}
    assert cache.incr("v") == 1 and cache.get_int("v") == 1
    for i in range(5):
        cache.append_message("s", {"role": "user", "content": str(i)}, ttl=30, max_messages=3)
    assert [m["content"] for m in cache.get_messages("s")] == ["2", "3", "4"]
