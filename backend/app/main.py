"""FastAPI application: document management, grounded Q&A, and SSE streaming."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .grounding import check_grounding, cited_numbers
from .ingestion import UnsupportedDocument
from .services import Services, build_services
from .store import ScoredChunk

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("rag")


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=64)
    k: int | None = Field(default=None, ge=1, le=20)
    doc_ids: list[str] | None = None


class SourceOut(BaseModel):
    number: int
    chunk_id: str
    doc_id: str
    source: str
    text: str
    score: float
    metadata: dict


class QueryResponse(BaseModel):
    answer: str
    session_id: str
    sources: list[SourceOut]
    citations: list[int]
    grounding: dict
    cache_hit: bool
    latency_ms: int


def _sources_out(results: list[ScoredChunk]) -> list[SourceOut]:
    return [
        SourceOut(
            number=i,
            chunk_id=r.chunk.id,
            doc_id=r.chunk.doc_id,
            source=r.chunk.source,
            text=r.chunk.text,
            score=round(r.score, 4),
            metadata=r.chunk.metadata,
        )
        for i, r in enumerate(results, start=1)
    ]


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc = services or build_services(settings)
        app.state.services = svc
        if settings.seed_dir and svc.store.count() == 0:
            log.info("Seeded %d documents from %s", svc.seed(settings.seed_dir), settings.seed_dir)
        yield

    app = FastAPI(title="RAG Knowledge Assistant", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def svc(request: Request) -> Services:
        return request.app.state.services

    def prepare(request: Request, body: QueryRequest):
        services_ = svc(request)
        session_id = body.session_id or uuid.uuid4().hex
        history = services_.cache.get_messages(session_id)
        results, cache_hit = services_.retriever.retrieve(body.question, body.k or settings.retrieval_k, body.doc_ids)
        return services_, session_id, history, results, cache_hit

    def finish(services_: Services, session_id: str, question: str, answer: str, results: list[ScoredChunk]) -> dict:
        ttl, cap = settings.session_ttl_seconds, settings.session_max_messages
        services_.cache.append_message(session_id, {"role": "user", "content": question}, ttl, cap)
        services_.cache.append_message(session_id, {"role": "assistant", "content": answer}, ttl, cap)
        return {"citations": cited_numbers(answer), "grounding": check_grounding(answer, results)}

    @app.get("/api/health")
    def health(request: Request):
        s = svc(request)
        return {
            "status": "ok",
            "mode": "offline" if settings.offline else "openai",
            "embedder": s.embedder.name,
            "generator": s.generator.name,
            "store": s.store.name,
            "cache": s.cache.name,
            "reranker": s.retriever.reranker.name,
            "chunks": s.store.count(),
        }

    @app.post("/api/documents", status_code=201)
    async def upload(request: Request, files: list[UploadFile] = File(...)):
        limit = settings.max_upload_mb * 1024 * 1024
        ingested = []
        for file in files:
            data = await file.read(limit + 1)
            if len(data) > limit:
                raise HTTPException(413, f"'{file.filename}' exceeds {settings.max_upload_mb} MB")
            try:
                doc = svc(request).ingest(file.filename or "upload.txt", data)
            except UnsupportedDocument as exc:
                raise HTTPException(422, str(exc)) from exc
            ingested.append(
                {"doc_id": doc.doc_id, "source": doc.source, "title": doc.title, "chunk_count": len(doc.chunks)}
            )
        return {"documents": ingested}

    @app.get("/api/documents")
    def list_documents(request: Request):
        return {"documents": svc(request).store.list_documents()}

    @app.delete("/api/documents/{doc_id}", status_code=204)
    def delete_document(request: Request, doc_id: str):
        if not svc(request).delete(doc_id):
            raise HTTPException(404, "Document not found")

    @app.post("/api/query", response_model=QueryResponse)
    def query(request: Request, body: QueryRequest):
        start = time.perf_counter()
        services_, session_id, history, results, cache_hit = prepare(request, body)
        answer = "".join(services_.generator.stream(body.question, results, history)).strip()
        extra = finish(services_, session_id, body.question, answer, results)
        return QueryResponse(
            answer=answer,
            session_id=session_id,
            sources=_sources_out(results),
            cache_hit=cache_hit,
            latency_ms=int((time.perf_counter() - start) * 1000),
            **extra,
        )

    @app.post("/api/query/stream")
    def query_stream(request: Request, body: QueryRequest):
        start = time.perf_counter()
        services_, session_id, history, results, cache_hit = prepare(request, body)

        def events() -> Iterator[str]:
            yield _sse(
                "sources",
                {
                    "session_id": session_id,
                    "cache_hit": cache_hit,
                    "sources": [s.model_dump() for s in _sources_out(results)],
                },
            )
            parts: list[str] = []
            try:
                for token in services_.generator.stream(body.question, results, history):
                    parts.append(token)
                    yield _sse("token", {"text": token})
            except Exception as exc:  # surface provider errors to the client instead of dropping the stream
                log.exception("generation failed")
                yield _sse("error", {"message": f"Generation failed: {type(exc).__name__}"})
                return
            answer = "".join(parts).strip()
            extra = finish(services_, session_id, body.question, answer, results)
            yield _sse("done", {"answer": answer, "latency_ms": int((time.perf_counter() - start) * 1000), **extra})

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )

    @app.get("/api/sessions/{session_id}")
    def session(request: Request, session_id: str):
        return {"session_id": session_id, "messages": svc(request).cache.get_messages(session_id)}

    return app


app = create_app()
