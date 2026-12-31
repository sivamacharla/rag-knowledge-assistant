"""Checks a running demo from the outside: what visitors need works, and the rest is refused.

    python demo/smoke.py https://example.onrender.com
"""

import json
import sys
import time
import urllib.error
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080").rstrip("/")
failures = 0


def call(path, body=None, token=None, method=None):
    headers = {"User-Agent": "demo-smoke-test"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            status, text, info = response.status, response.read().decode(), response.headers
    except urllib.error.HTTPError as error:
        status, text, info = error.code, error.read().decode(), error.headers
    try:
        return status, json.loads(text), info
    except ValueError:
        return status, text, info


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}{f' ({detail})' if detail != '' else ''}")


started = time.monotonic()
status, page, info = call("/")
check("the web app loads", status == 200 and '<div id="root"' in page, f"{time.monotonic() - started:.1f} s")
check("security headers are set", "default-src 'none'" in (info.get("Content-Security-Policy") or ""))
status, version, _ = call("/version.json")
check("the version names the model honestly", status == 200 and version["model"].startswith("none"), f"commit {version['commit']}")

status, health, _ = call("/api/health")
check("health, with no model configured", status == 200 and health["mode"] == "offline", f"{health['generator']}, {health['store']}")
status, listed, _ = call("/api/documents")
documents = listed["documents"]
check("the sample documents are listed", len(documents) == 4)
status, text, info = call(f"/documents/{documents[0]['source']}")
check("a sample document can be read", status == 200 and text.startswith("#"), info.get("Content-Type"))

status, answer, _ = call("/api/query", {"question": "How many unused PTO days can be carried over into the next year?"})
check("a question is answered with citations", status == 200 and answer["citations"] and answer["grounding"]["groundedness"] == 1)
check("the retrieved passages are returned with scores", len(answer["sources"]) == 5 and all("score" in s for s in answer["sources"]))
status, answer, _ = call("/api/query", {"question": "Who is the CEO of Lumen Ridge Software?"})
check("a question without evidence is not answered", status == 200 and answer["grounding"]["abstained"], answer["answer"])
status, stream, _ = call("/api/query/stream", {"question": "How quickly must the on-call engineer acknowledge a SEV1 page?"})
check("answers stream", status == 200 and "event: token" in stream and "event: done" in stream)

for method, path in [("POST", "/api/documents"), ("DELETE", f"/api/documents/{documents[0]['doc_id']}"), ("POST", "/api//documents")]:
    status, *_ = call(path, {} if method == "POST" else None, method=method)
    check(f"refused: {method} {path.split('?')[0][:40]}", status in (400, 403, 404, 405), status)
check("other files cannot be read", all("BaseSettings" not in str(call(p)[1]) for p in ["/documents/../app/config.py", "/documents/%2e%2e/app/config.py", "/documents../app/config.py"]))
check("the documents are unchanged", len(call("/api/documents")[1]["documents"]) == 4)

print(f"{failures} check(s) failed" if failures else "all checks passed")
sys.exit(1 if failures else 0)
