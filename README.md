# RAG Knowledge Assistant

[![CI](https://github.com/sivamacharla/rag-knowledge-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/sivamacharla/rag-knowledge-assistant/actions/workflows/ci.yml)

A full-stack retrieval-augmented generation (RAG) app: upload PDFs or Markdown, ask questions, and get **streamed answers grounded in your documents with inline source citations**. Retrieval is hybrid (vector + keyword) with reranking, and a labeled evaluation harness gates every CI run on retrieval hit-rate, groundedness, and hallucination rate.

**Stack:** React + TypeScript (Vite) · Python + FastAPI · PostgreSQL + pgvector · Redis · OpenAI Embeddings + Chat Completions · Docker · GitHub Actions

## Features

- **Ingestion** of PDF, Markdown, and text: text extraction (`pypdf`), cleanup (de-hyphenation, whitespace), heading-aware Markdown sections, sentence-aware chunking with overlap, and content-hash document IDs so re-uploads are idempotent.
- **Hybrid retrieval**: pgvector cosine search (HNSW index) and PostgreSQL full-text search (`tsvector` + GIN index), fused with **Reciprocal Rank Fusion**, then **reranked** (built-in lexical reranker, or an optional cross-encoder).
- **Grounded generation**: the LLM answers only from numbered sources, cites each factual sentence like `[2]`, treats document text as data (not instructions), and abstains when the answer is not in the documents.
- **Streaming** over Server-Sent Events: sources first, then tokens, then a final event with citations and a groundedness score.
- **Groundedness check** on every answer: each sentence must cite a valid source whose content supports it.
- **Redis** for retrieval caching (invalidated automatically on ingest or delete via a corpus version) and conversation sessions.
- **Evaluation harness**: retrieval hit-rate, MRR, answer accuracy, abstention accuracy, groundedness, and hallucination rate on a labeled question set. It runs in CI with pass/fail thresholds.
- **Runs without an API key**: an offline mode uses a deterministic hashing embedder and an extractive answerer, so the whole stack, tests, and CI work with no secrets.

## Architecture

```mermaid
flowchart LR
    UI[React + TypeScript UI] -- "upload / SSE query" --> API[FastAPI]
    API --> ING[Ingestion<br/>extract · clean · chunk]
    ING --> EMB[Embeddings<br/>OpenAI / offline]
    EMB --> PG[(PostgreSQL<br/>pgvector + tsvector)]
    API --> RET[Hybrid retriever]
    RET -- vector search --> PG
    RET -- keyword search --> PG
    RET --> RRF[RRF fusion] --> RR[Reranker]
    RET <-- cache --> R[(Redis)]
    API -- sessions --> R
    RR --> GEN[Grounded generator<br/>OpenAI / extractive]
    GEN -- "tokens + citations" --> API
    API --> GC[Groundedness check]
```

## Quick start

### Docker (full stack: Postgres/pgvector, Redis, API, UI)

```bash
cp .env.example .env          # optional: add OPENAI_API_KEY
docker compose up --build
```

Open http://localhost:8080. The sample handbook in `backend/sample_docs` (a fictional company) is indexed on first start. Try *"How many unused PTO days can be carried over into the next year?"* or an unanswerable one like *"Who is the CEO?"*.

### Local development (no Docker needed)

```bash
cd backend
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
SEED_DIR=sample_docs uvicorn app.main:app --reload --port 8000
```

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173 (proxies /api to :8000)
```

Without `DATABASE_URL` / `REDIS_URL`, the backend uses in-memory storage and caching. Without `OPENAI_API_KEY`, it runs in offline mode. See [`.env.example`](.env.example) for all settings.

> If you switch embedders (offline vs. OpenAI) against the same database, re-index your documents: the vectors are not comparable.

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Mode and active providers (embedder, generator, store, cache, reranker) |
| `POST` | `/api/documents` | Upload one or more files (`multipart/form-data`, field `files`) |
| `GET` | `/api/documents` | List indexed documents |
| `DELETE` | `/api/documents/{doc_id}` | Remove a document and its chunks |
| `POST` | `/api/query` | `{question, session_id?, k?, doc_ids?}` → answer, sources, citations, grounding |
| `POST` | `/api/query/stream` | Same, as SSE: `sources` → `token`* → `done` (or `error`) |
| `GET` | `/api/sessions/{id}` | Conversation history |

Interactive docs: http://localhost:8000/docs

## Evaluation

```bash
cd backend
python -m eval.run_eval                                   # prints a per-question table and writes eval/report.json
python -m eval.run_eval --min-hit-rate 0.9 --min-groundedness 0.9 --max-hallucination 0.1   # CI gate
```

The labeled set ([`eval/dataset.jsonl`](backend/eval/dataset.jsonl)) has 18 answerable questions, each tagged with its expected source document and required answer phrases, plus 3 unanswerable questions where the correct behavior is to abstain.

Current results in **offline mode** (hashing embedder + extractive answerer, k = 5):

| Metric | Value |
| --- | --- |
| Retrieval hit-rate@5 | 1.00 |
| MRR | 1.00 |
| Answer accuracy | 0.94 |
| Abstention accuracy (unanswerable) | 1.00 |
| Groundedness | 1.00 |
| Hallucination rate | 0.00 |

The offline answerer is lexical. When a question paraphrases the source (for example, "minimum password length" vs. "at least 14 characters long"), it abstains rather than guessing, and that one question accounts for the accuracy gap. To measure the OpenAI configuration, set `OPENAI_API_KEY` and run the same command.

**How the metrics are computed:**
- **Hit-rate / MRR:** whether, and how high, the expected document appears in the top-k sources.
- **Groundedness:** the share of answer sentences that cite a valid source and whose content terms appear in it.
- **Hallucination:** an answer with any unsupported sentence, or any answer to an unanswerable question.

The groundedness check is a lexical proxy. It is cheap and deterministic, but it is not an LLM judge.

## Testing

```bash
cd backend && pytest
```

- Unit and API tests cover chunking, PDF/Markdown extraction, RRF fusion, reranking, cache invalidation, grounding, SSE streaming, sessions, and validation.
- Integration tests run against **real PostgreSQL/pgvector and Redis** when `TEST_DATABASE_URL` / `TEST_REDIS_URL` are set. CI provides both as service containers.

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs four checks: lint (ruff) with tests, the evaluation gate, the frontend type-check and build, and Docker image builds.

## Project structure

```
backend/
  app/
    main.py          FastAPI routes, SSE streaming
    ingestion.py     extraction, cleanup, chunking
    embeddings.py    OpenAI + offline embedders
    store.py         pgvector/tsvector store + in-memory store (cosine + BM25)
    retrieval.py     hybrid search, RRF, rerankers, cache
    generation.py    grounded prompt, OpenAI streaming, extractive fallback
    grounding.py     citation-based groundedness check
    cache.py         Redis / in-memory cache and sessions
    services.py      provider wiring from config
  eval/              labeled dataset + evaluation harness
  sample_docs/       fictional handbook used for the demo and evaluation
  tests/
frontend/            React + TypeScript UI (Vite), served by nginx in Docker
```

## Design notes

- **Why RRF?** Cosine similarity and `ts_rank_cd` use incomparable scales. Rank-based fusion avoids hand-tuning weights and rewards chunks that both searches agree on.
- **Keyword search uses OR semantics.** Natural-language questions rarely contain every word of the answer, so terms are OR-ed and ranked rather than AND-ed.
- **Cache correctness.** Retrieval cache keys include a corpus version that is bumped on every ingest or delete, so stale results are never served.
- **Prompt injection in documents.** Retrieved text is placed in clearly delimited, numbered source blocks, and the system prompt instructs the model to treat it as data and ignore embedded instructions.
