"""Document ingestion: text extraction (PDF / Markdown / text), cleanup, and chunking."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field
from pathlib import PurePath

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


class UnsupportedDocument(ValueError):
    pass


@dataclass
class Chunk:
    id: str
    doc_id: str
    source: str
    position: int
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Document:
    doc_id: str
    source: str
    title: str
    chunks: list[Chunk]


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated across lines
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _units(text: str, size: int):
    """Yield paragraph/sentence units, hard-splitting any unit longer than `size`."""
    for unit in re.split(r"\n{2,}|(?<=[.!?])\s+", text):
        unit = " ".join(unit.split())
        while len(unit) > size:
            cut = unit.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            yield unit[:cut]
            unit = unit[cut:].strip()
        if unit:
            yield unit


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Greedy sentence-aware chunking with a word-aligned character overlap. Every chunk is at most `size` chars."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks: list[str] = []
    current = ""
    # Units are capped so that overlap tail + separator + unit still fits within `size`.
    for unit in _units(text, max(size - overlap - 1, 1)):
        if current and len(current) + 1 + len(unit) > size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            if tail and " " in tail and len(current) > overlap:
                tail = tail[tail.index(" ") + 1 :]
            current = f"{tail} {unit}".strip()
        else:
            current = f"{current} {unit}".strip()
    if current:
        chunks.append(current)
    return chunks


def _markdown_sections(text: str) -> list[tuple[str, dict]]:
    """Split Markdown on headings, keeping the heading path as section metadata."""
    sections: list[tuple[str, dict]] = []
    path: list[str] = []
    buffer: list[str] = []

    def flush():
        body = "\n".join(buffer).strip()
        if body:
            sections.append((body, {"section": " > ".join(path)} if path else {}))
        buffer.clear()

    for line in text.split("\n"):
        match = HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            path[:] = path[: level - 1] + [match.group(2).strip()]
        else:
            buffer.append(line)
    flush()
    return sections


def extract_sections(filename: str, data: bytes) -> list[tuple[str, dict]]:
    ext = PurePath(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocument(f"Unsupported file type '{ext}'. Use PDF, Markdown, or text.")
    if ext == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(data))
            pages = [(clean_text(page.extract_text() or ""), {"page": i}) for i, page in enumerate(reader.pages, 1)]
        except Exception as exc:  # pypdf raises a variety of errors on malformed files
            raise UnsupportedDocument(f"Could not read PDF '{filename}': {exc}") from exc
        return [(text, meta) for text, meta in pages if text]
    text = clean_text(data.decode("utf-8", errors="replace"))
    if ext in {".md", ".markdown"}:
        return _markdown_sections(text)
    return [(text, {})] if text else []


def _title(filename: str, data: bytes, sections: list[tuple[str, dict]]) -> str:
    if PurePath(filename).suffix.lower() in {".md", ".markdown"}:
        for line in data.decode("utf-8", errors="replace").splitlines():
            match = HEADING_RE.match(line)
            if match and len(match.group(1)) == 1:
                return match.group(2).strip()
    return PurePath(filename).stem.replace("_", " ").replace("-", " ").strip() or filename


def ingest_document(filename: str, data: bytes, chunk_size: int = 800, chunk_overlap: int = 150) -> Document:
    """Extract, clean and chunk one document. The doc_id is a content hash, so re-uploads are idempotent."""
    source = PurePath(filename).name
    sections = extract_sections(source, data)
    if not sections:
        raise UnsupportedDocument(f"No extractable text found in '{source}'.")
    doc_id = hashlib.sha256(data).hexdigest()[:16]
    title = _title(source, data, sections)
    chunks: list[Chunk] = []
    for section_text, meta in sections:
        for piece in chunk_text(section_text, chunk_size, chunk_overlap):
            position = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{doc_id}:{position}",
                    doc_id=doc_id,
                    source=source,
                    position=position,
                    text=piece,
                    metadata={**meta, "title": title},
                )
            )
    return Document(doc_id=doc_id, source=source, title=title, chunks=chunks)
