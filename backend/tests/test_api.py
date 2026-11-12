import json

from .conftest import SAMPLE_DOCS


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def upload_samples(client):
    files = [("files", (p.name, p.read_bytes(), "text/markdown")) for p in sorted(SAMPLE_DOCS.glob("*.md"))]
    response = client.post("/api/documents", files=files)
    assert response.status_code == 201
    return response.json()["documents"]


def test_health_reports_offline_mode(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["mode"] == "offline" and body["store"] == "memory"


def test_upload_list_delete(client):
    docs = upload_samples(client)
    assert len(docs) == 4 and all(d["chunk_count"] > 0 for d in docs)
    assert len(client.get("/api/documents").json()["documents"]) == 4
    assert client.delete(f"/api/documents/{docs[0]['doc_id']}").status_code == 204
    assert client.delete(f"/api/documents/{docs[0]['doc_id']}").status_code == 404


def test_upload_rejects_unsupported_type(client):
    response = client.post("/api/documents", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))])
    assert response.status_code == 422


def test_query_returns_grounded_answer_with_citations(client):
    upload_samples(client)
    body = client.post(
        "/api/query", json={"question": "What is the daily meal allowance during business travel?"}
    ).json()
    assert "75" in body["answer"]
    assert body["citations"] and body["grounding"]["groundedness"] == 1.0
    assert body["sources"][0]["source"] == "expense_policy.md"


def test_stream_emits_sources_tokens_done_and_keeps_session(client):
    upload_samples(client)
    question = "How quickly must the on-call engineer acknowledge a SEV1 page?"
    response = client.post("/api/query/stream", json={"question": question})
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "sources" and names[-1] == "done" and "token" in names
    session_id = events[0][1]["session_id"]
    streamed = "".join(data["text"] for name, data in events if name == "token").strip()
    assert streamed == events[-1][1]["answer"] and "15 minutes" in streamed

    history = client.get(f"/api/sessions/{session_id}").json()["messages"]
    assert [m["role"] for m in history] == ["user", "assistant"]


def test_query_validation(client):
    assert client.post("/api/query", json={"question": ""}).status_code == 422
    assert client.post("/api/query", json={"question": "hi", "k": 99}).status_code == 422
