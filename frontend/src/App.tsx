import { FormEvent, Fragment, useCallback, useEffect, useRef, useState } from "react";
import { api, DocumentInfo, Grounding, Health, Source, streamQuery } from "./api";

/** Set when the public demo is built (demo/Dockerfile): documents are read-only there. */
const PUBLIC_DEMO = import.meta.env.VITE_PUBLIC_DEMO === "true";

interface Turn {
  id: number;
  question: string;
  answer: string;
  sources: Source[];
  citations: number[];
  grounding?: Grounding;
  latencyMs?: number;
  cacheHit?: boolean;
  status: "streaming" | "done" | "error";
  error?: string;
}

const EXAMPLES = [
  "How many unused PTO days can be carried over into the next year?",
  "What is the hotel reimbursement limit per night in major cities?",
  "How quickly must the on-call engineer acknowledge a SEV1 page?",
  "Who is the CEO of Lumen Ridge Software?",
];

function AnswerText({ text, onCite }: { text: string; onCite: (n: number) => void }) {
  return (
    <p className="answer">
      {text.split(/(\[\d+\])/g).map((part, i) => {
        const match = part.match(/^\[(\d+)\]$/);
        return match ? (
          <button key={i} className="cite" onClick={() => onCite(Number(match[1]))} title={`Show source ${match[1]}`}>
            {match[1]}
          </button>
        ) : (
          <Fragment key={i}>{part}</Fragment>
        );
      })}
    </p>
  );
}

function GroundingBadge({ grounding }: { grounding: Grounding }) {
  if (grounding.abstained) return <span className="badge neutral">Abstained: not in documents</span>;
  const pct = Math.round(grounding.groundedness * 100);
  const tone = pct === 100 ? "good" : pct >= 60 ? "warn" : "bad";
  return (
    <span className={`badge ${tone}`} title={grounding.unsupported_sentences.map((u) => u.sentence).join("\n")}>
      Grounded {pct}%
    </span>
  );
}

function TurnView({ turn }: { turn: Turn }) {
  const [active, setActive] = useState<number | null>(null);
  const refs = useRef<Record<number, HTMLLIElement | null>>({});
  const cite = (n: number) => {
    setActive(n);
    refs.current[n]?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };
  return (
    <article className="turn">
      <div className="question">{turn.question}</div>
      <div className="response">
        {turn.status === "error" ? (
          <p className="error">{turn.error}</p>
        ) : (
          <AnswerText text={turn.answer || (turn.status === "streaming" ? "…" : "")} onCite={cite} />
        )}
        {turn.status === "done" && (
          <div className="meta">
            {turn.grounding && <GroundingBadge grounding={turn.grounding} />}
            {turn.latencyMs !== undefined && <span className="badge neutral">{turn.latencyMs} ms</span>}
            {turn.cacheHit && <span className="badge neutral">retrieval cache hit</span>}
          </div>
        )}
        {turn.sources.length > 0 && (
          <details open={active !== null}>
            <summary>{turn.sources.length} sources</summary>
            <ol className="sources">
              {turn.sources.map((s) => (
                <li
                  key={s.chunk_id}
                  ref={(el) => {
                    refs.current[s.number] = el;
                  }}
                  className={`${active === s.number ? "active" : ""} ${turn.citations.includes(s.number) ? "cited" : ""}`}
                >
                  <div className="source-head">
                    <strong>[{s.number}]</strong> {s.source}
                    {s.metadata.page ? ` · page ${s.metadata.page}` : s.metadata.section ? ` · ${s.metadata.section}` : ""}
                    <span className="score">score {s.score.toFixed(3)}</span>
                  </div>
                  <div className="source-text">{s.text}</div>
                </li>
              ))}
            </ol>
          </details>
        )}
      </div>
    </article>
  );
}

/** Says what is really running, from the server's own health report. */
function DemoNote({ health }: { health: Health | null }) {
  return (
    <div className="demo-note">
      <p><strong>Public demo.</strong> The company and its documents are fictional. Uploads are off, and nothing you type is kept after a restart.</p>
      {health && (
        <dl>
          <dt>Answers</dt>
          <dd>{health.mode === "openai" ? "Written by an OpenAI model" : "No language model. Sentences are copied from the sources by code."}</dd>
          <dt>Search</dt>
          <dd>{health.embedder} vectors and keyword search, then the {health.reranker} reranker</dd>
          <dt>Storage</dt>
          <dd>{health.store}, {health.cache} cache, {health.chunks} passages</dd>
        </dl>
      )}
    </div>
  );
}

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [question, setQuestion] = useState("");
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  const refresh = useCallback(async () => {
    try {
      const [h, docs] = await Promise.all([api.health(), api.listDocuments()]);
      setHealth(h);
      setDocuments(docs);
    } catch (e) {
      setNotice(`Backend unavailable: ${(e as Error).message}`);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);
  useEffect(() => {
    // Block body on purpose: newer browsers return a Promise from scrollIntoView, and an effect must not return one.
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns]);

  const update = (id: number, patch: Partial<Turn> | ((t: Turn) => Partial<Turn>)) =>
    setTurns((all) => all.map((t) => (t.id === id ? { ...t, ...(typeof patch === "function" ? patch(t) : patch) } : t)));

  async function ask(text: string) {
    const q = text.trim();
    if (!q || busy) return;
    const id = Date.now();
    setTurns((all) => [...all, { id, question: q, answer: "", sources: [], citations: [], status: "streaming" }]);
    setQuestion("");
    setBusy(true);
    try {
      await streamQuery(q, sessionId, (event) => {
        switch (event.type) {
          case "sources":
            setSessionId(event.session_id);
            update(id, { sources: event.sources, cacheHit: event.cache_hit });
            break;
          case "token":
            update(id, (t) => ({ answer: t.answer + event.text }));
            break;
          case "done":
            update(id, { answer: event.answer, citations: event.citations, grounding: event.grounding, latencyMs: event.latency_ms, status: "done" });
            break;
          case "error":
            update(id, { status: "error", error: event.message });
            break;
        }
      });
    } catch (e) {
      update(id, { status: "error", error: (e as Error).message });
    } finally {
      setBusy(false);
    }
  }

  async function onUpload(files: FileList | null) {
    if (!files?.length) return;
    setNotice("Indexing…");
    try {
      const { documents: added } = await api.upload(Array.from(files));
      setNotice(`Indexed ${added.map((d) => `${d.source} (${d.chunk_count} chunks)`).join(", ")}`);
      await refresh();
    } catch (e) {
      setNotice(`Upload failed: ${(e as Error).message}`);
    }
  }

  async function onDelete(doc: DocumentInfo) {
    await api.remove(doc.doc_id).catch((e) => setNotice((e as Error).message));
    await refresh();
  }

  const submit = (e: FormEvent) => {
    e.preventDefault();
    ask(question);
  };

  return (
    <div className="layout">
      <aside className="sidebar">
        <h1>Knowledge Assistant</h1>
        {health && (
          <div className="stack">
            <span className={`badge ${health.mode === "openai" ? "good" : "neutral"}`}>{health.mode === "openai" ? "OpenAI" : "Offline mode"}</span>
            <span className="badge neutral">{health.store}</span>
            <span className="badge neutral">{health.cache} cache</span>
          </div>
        )}
        {PUBLIC_DEMO ? (
          <DemoNote health={health} />
        ) : (
          <label className="upload">
            <input type="file" multiple accept=".pdf,.md,.markdown,.txt" onChange={(e) => onUpload(e.target.files)} />
            <span>Upload PDF / Markdown / text</span>
          </label>
        )}
        {notice && <p className="notice">{notice}</p>}
        <h2>Documents ({documents.length})</h2>
        <ul className="docs">
          {documents.map((d) => (
            <li key={d.doc_id}>
              <div>
                <div className="doc-title">
                  {PUBLIC_DEMO ? <a href={`/documents/${encodeURIComponent(d.source)}`} target="_blank" rel="noreferrer">{d.title}</a> : d.title}
                </div>
                <div className="doc-meta">{d.source} · {d.chunk_count} chunks</div>
              </div>
              {!PUBLIC_DEMO && <button className="icon" onClick={() => onDelete(d)} aria-label={`Delete ${d.source}`}>×</button>}
            </li>
          ))}
        </ul>
      </aside>

      <main className="chat">
        <div className="turns">
          {turns.length === 0 && (
            <div className="empty">
              <p>Ask a question about your documents. Answers cite their sources inline.</p>
              <div className="examples">
                {EXAMPLES.map((ex) => (
                  <button key={ex} onClick={() => ask(ex)}>{ex}</button>
                ))}
              </div>
            </div>
          )}
          {turns.map((t) => (
            <TurnView key={t.id} turn={t} />
          ))}
          <div ref={endRef} />
        </div>
        <form className="composer" onSubmit={submit}>
          <input value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="Ask about your documents…" maxLength={2000} />
          <button type="submit" disabled={busy || !question.trim()}>{busy ? "Answering…" : "Ask"}</button>
        </form>
      </main>
    </div>
  );
}
