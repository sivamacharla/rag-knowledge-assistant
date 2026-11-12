from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.cache import MemoryCache
from app.config import Settings
from app.main import create_app
from app.services import build_services
from app.store import MemoryStore

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"


@pytest.fixture
def settings() -> Settings:
    # Explicitly offline and in-memory, regardless of the developer's environment.
    return Settings(openai_api_key=None, database_url=None, redis_url=None, seed_dir=None, embedding_dim=512)


@pytest.fixture
def services(settings):
    return build_services(settings, store=MemoryStore(), cache=MemoryCache())


@pytest.fixture
def seeded(services):
    services.seed(SAMPLE_DOCS)
    return services


@pytest.fixture
def client(settings, services):
    with TestClient(create_app(settings, services)) as c:
        yield c
