export interface Source {
  number: number;
  chunk_id: string;
  doc_id: string;
  source: string;
  text: string;
  score: number;
  metadata: { page?: number; section?: string; title?: string };
}

export interface DocumentInfo {
  doc_id: string;
  source: string;
  title: string;
  chunk_count: number;
}

export interface Grounding {
  abstained: boolean;
  groundedness: number;
  unsupported_sentences: { sentence: string; support: number; cited: number[] }[];
  sentences: number;
}

export interface Health {
  status: string;
  mode: "offline" | "openai";
  embedder: string;
  generator: string;
  store: string;
  cache: string;
  reranker: string;
  chunks: number;
}

export type StreamEvent =
  | { type: "sources"; session_id: string; cache_hit: boolean; sources: Source[] }
  | { type: "token"; text: string }
  | { type: "done"; answer: string; citations: number[]; grounding: Grounding; latency_ms: number }
  | { type: "error"; message: string };

async function parse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* non-JSON error body */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => fetch("/api/health").then((r) => parse<Health>(r)),
  listDocuments: () =>
    fetch("/api/documents").then((r) => parse<{ documents: DocumentInfo[] }>(r)).then((b) => b.documents),
  upload: (files: File[]) => {
    const form = new FormData();
    files.forEach((f) => form.append("files", f));
    return fetch("/api/documents", { method: "POST", body: form }).then((r) =>
      parse<{ documents: DocumentInfo[] }>(r),
    );
  },
  remove: async (docId: string) => {
    const res = await fetch(`/api/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
    if (!res.ok) throw new Error(`Delete failed (${res.status})`);
  },
};

/** POST a question and parse the Server-Sent Events stream (EventSource only supports GET). */
export async function streamQuery(
  question: string,
  sessionId: string | null,
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch("/api/query/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, session_id: sessionId }),
    signal,
  });
  if (!res.ok || !res.body) {
    await parse(res);
    throw new Error("Empty response stream");
  }
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    let boundary: number;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      let event = "message";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) event = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (data) onEvent({ type: event, ...JSON.parse(data) } as StreamEvent);
    }
  }
}
