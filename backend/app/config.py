from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, read from environment variables or a .env file.

    Every external dependency is optional: without OPENAI_API_KEY the service
    uses a deterministic offline embedder and an extractive answerer; without
    DATABASE_URL / REDIS_URL it falls back to in-memory storage and caching.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str | None = None
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    database_url: str | None = None
    redis_url: str | None = None

    chunk_size: int = 800
    chunk_overlap: int = 150
    retrieval_k: int = 5
    candidate_k: int = 20
    reranker: str = "overlap"  # overlap | cross-encoder | none
    max_upload_mb: int = 20

    cache_ttl_seconds: int = 600
    session_ttl_seconds: int = 3600
    session_max_messages: int = 20

    seed_dir: str | None = None
    cors_origins: str = "http://localhost:5173,http://localhost:8080"

    @property
    def offline(self) -> bool:
        return not self.openai_api_key


@lru_cache
def get_settings() -> Settings:
    return Settings()
