"""Vector + keyword stores.

`PgVectorStore` keeps chunks in PostgreSQL with a pgvector HNSW index for cosine
similarity and a generated `tsvector` column (GIN index) for full-text keyword search.
`MemoryStore` implements the same interface with NumPy cosine similarity and BM25,
for local development and tests.
"""

from __future__ import annotations

import math
import threading
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .ingestion import Chunk, Document
from .text import raw_terms, tokenize


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


class VectorStore(Protocol):
    name: str

    def add(self, document: Document, vectors: list[list[float]]) -> None: ...
    def vector_search(self, vector: list[float], k: int, doc_ids: list[str] | None = None) -> list[ScoredChunk]: ...
    def keyword_search(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[ScoredChunk]: ...
    def list_documents(self) -> list[dict]: ...
    def delete_document(self, doc_id: str) -> bool: ...
    def count(self) -> int: ...


class MemoryStore:
    name = "memory"

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self._lock = threading.Lock()
        self._docs: dict[str, dict] = {}
        self._chunks: list[Chunk] = []
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        self._tokens: list[Counter] = []
        self._doc_freq: Counter = Counter()
        self.k1, self.b = k1, b

    def _rebuild(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self._chunks = chunks
        self._vectors = vectors
        self._tokens = [Counter(tokenize(c.text)) for c in chunks]
        self._doc_freq = Counter(term for counts in self._tokens for term in counts)

    def add(self, document: Document, vectors: list[list[float]]) -> None:
        new = np.asarray(vectors, dtype=np.float32)
        with self._lock:
            keep = [i for i, c in enumerate(self._chunks) if c.doc_id != document.doc_id]
            chunks = [self._chunks[i] for i in keep] + document.chunks
            old = self._vectors[keep] if len(keep) else np.zeros((0, new.shape[1]), dtype=np.float32)
            self._rebuild(chunks, np.vstack([old, new]) if old.size else new)
            self._docs[document.doc_id] = {
                "doc_id": document.doc_id,
                "source": document.source,
                "title": document.title,
                "chunk_count": len(document.chunks),
            }

    def _candidates(self, doc_ids: list[str] | None) -> list[int]:
        return [i for i, c in enumerate(self._chunks) if doc_ids is None or c.doc_id in doc_ids]

    def vector_search(self, vector, k, doc_ids=None):
        with self._lock:
            idx = self._candidates(doc_ids)
            if not idx:
                return []
            query = np.asarray(vector, dtype=np.float32)
            matrix = self._vectors[idx]
            norms = np.linalg.norm(matrix, axis=1) * (np.linalg.norm(query) or 1.0)
            scores = (matrix @ query) / np.where(norms == 0, 1.0, norms)
            order = np.argsort(-scores)[:k]
            return [ScoredChunk(self._chunks[idx[i]], float(scores[i])) for i in order]

    def keyword_search(self, query, k, doc_ids=None):
        terms = set(tokenize(query))
        with self._lock:
            idx = self._candidates(doc_ids)
            if not idx or not terms:
                return []
            n = len(self._chunks)
            avg_len = sum(sum(c.values()) for c in self._tokens) / n
            results = []
            for i in idx:
                counts = self._tokens[i]
                length = sum(counts.values())
                score = 0.0
                for term in terms & counts.keys():
                    idf = math.log(1 + (n - self._doc_freq[term] + 0.5) / (self._doc_freq[term] + 0.5))
                    tf = counts[term]
                    score += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / avg_len))
                if score > 0:
                    results.append(ScoredChunk(self._chunks[i], score))
            results.sort(key=lambda r: r.score, reverse=True)
            return results[:k]

    def list_documents(self):
        with self._lock:
            return list(self._docs.values())

    def delete_document(self, doc_id):
        with self._lock:
            if doc_id not in self._docs:
                return False
            keep = [i for i, c in enumerate(self._chunks) if c.doc_id != doc_id]
            dim = self._vectors.shape[1] if self._vectors.ndim == 2 else 0
            vectors = self._vectors[keep] if keep else np.zeros((0, dim), dtype=np.float32)
            self._rebuild([self._chunks[i] for i in keep], vectors)
            del self._docs[doc_id]
            return True

    def count(self):
        with self._lock:
            return len(self._chunks)


class PgVectorStore:
    name = "pgvector"

    def __init__(self, dsn: str, dim: int):
        import psycopg  # imported lazily so the in-memory mode has no Postgres dependency

        self._psycopg = psycopg
        self.dsn = dsn
        self.dim = int(dim)
        self._init_schema()

    @contextmanager
    def _connect(self):
        from pgvector.psycopg import register_vector

        with self._psycopg.connect(self.dsn, autocommit=True) as conn:
            register_vector(conn)
            yield conn

    def _init_schema(self) -> None:
        with self._psycopg.connect(self.dsn, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id      TEXT PRIMARY KEY,
                    source      TEXT NOT NULL,
                    title       TEXT NOT NULL,
                    chunk_count INT  NOT NULL,
                    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS chunks (
                    id        TEXT PRIMARY KEY,
                    doc_id    TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    position  INT  NOT NULL,
                    content   TEXT NOT NULL,
                    metadata  JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    embedding vector({self.dim}) NOT NULL,
                    tsv       tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING GIN (tsv)")
            conn.execute("CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (doc_id)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops)"
            )

    @staticmethod
    def _row_to_scored(row) -> ScoredChunk:
        chunk_id, doc_id, source, position, content, metadata, score = row
        return ScoredChunk(Chunk(chunk_id, doc_id, source, position, content, dict(metadata or {})), float(score))

    def add(self, document, vectors):
        from psycopg.types.json import Jsonb

        with self._connect() as conn, conn.transaction():
            conn.execute(
                """
                INSERT INTO documents (doc_id, source, title, chunk_count) VALUES (%s, %s, %s, %s)
                ON CONFLICT (doc_id) DO UPDATE SET source = EXCLUDED.source, title = EXCLUDED.title,
                    chunk_count = EXCLUDED.chunk_count
                """,
                (document.doc_id, document.source, document.title, len(document.chunks)),
            )
            conn.execute("DELETE FROM chunks WHERE doc_id = %s", (document.doc_id,))
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (id, doc_id, position, content, metadata, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s)",
                    [
                        (c.id, c.doc_id, c.position, c.text, Jsonb(c.metadata), np.asarray(v, dtype=np.float32))
                        for c, v in zip(document.chunks, vectors)
                    ],
                )

    def vector_search(self, vector, k, doc_ids=None):
        where, params = ("WHERE c.doc_id = ANY(%s)", [doc_ids]) if doc_ids else ("", [])
        query = np.asarray(vector, dtype=np.float32)
        sql = f"""
            SELECT c.id, c.doc_id, d.source, c.position, c.content, c.metadata, 1 - (c.embedding <=> %s) AS score
            FROM chunks c JOIN documents d ON d.doc_id = c.doc_id
            {where}
            ORDER BY c.embedding <=> %s
            LIMIT %s
        """
        with self._connect() as conn:
            rows = conn.execute(sql, [query, *params, query, k]).fetchall()
        return [self._row_to_scored(r) for r in rows]

    def keyword_search(self, query, k, doc_ids=None):
        terms = sorted(set(raw_terms(query)))
        if not terms:
            return []
        # OR the terms together: natural-language questions rarely contain every word of the answer.
        tsquery = " | ".join(terms)
        doc_filter, params = ("AND c.doc_id = ANY(%s)", [doc_ids]) if doc_ids else ("", [])
        sql = f"""
            SELECT c.id, c.doc_id, d.source, c.position, c.content, c.metadata, ts_rank_cd(c.tsv, q) AS score
            FROM chunks c JOIN documents d ON d.doc_id = c.doc_id, to_tsquery('english', %s) q
            WHERE c.tsv @@ q {doc_filter}
            ORDER BY score DESC
            LIMIT %s
        """
        with self._connect() as conn:
            rows = conn.execute(sql, [tsquery, *params, k]).fetchall()
        return [self._row_to_scored(r) for r in rows]

    def list_documents(self):
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT doc_id, source, title, chunk_count FROM documents ORDER BY created_at DESC"
            ).fetchall()
        return [{"doc_id": r[0], "source": r[1], "title": r[2], "chunk_count": r[3]} for r in rows]

    def delete_document(self, doc_id):
        with self._connect() as conn:
            return conn.execute("DELETE FROM documents WHERE doc_id = %s", (doc_id,)).rowcount > 0

    def count(self):
        with self._connect() as conn:
            return conn.execute("SELECT count(*) FROM chunks").fetchone()[0]

    def reset(self) -> None:
        """Drop all data (used by tests)."""
        with self._connect() as conn:
            conn.execute("TRUNCATE documents CASCADE")
