import pytest

from app.ingestion import UnsupportedDocument, chunk_text, clean_text, ingest_document


def make_pdf(lines: list[str]) -> bytes:
    """Build a minimal valid one-page PDF with Helvetica text (no PDF-writing dependency needed)."""
    ops = " ".join(f"({line}) Tj 0 -16 Td" for line in lines)
    content = f"BT /F1 12 Tf 72 720 Td {ops} ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return out.encode("latin-1")


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} talks about topic {i % 7}." for i in range(200))
    chunks = chunk_text(text, size=300, overlap=60)
    assert len(chunks) > 5
    assert all(len(c) <= 300 for c in chunks)
    # consecutive chunks share overlapping text
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.split()[0] in prev


def test_long_unbroken_text_is_hard_split():
    chunks = chunk_text("x" * 2000, size=500, overlap=50)
    assert all(len(c) <= 500 for c in chunks)
    assert "".join(c.replace(" ", "") for c in chunks).count("x") >= 2000


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("hello", size=100, overlap=100)


def test_clean_text_rejoins_hyphenation_and_whitespace():
    assert clean_text("data-\nbase   systems\n\n\n\nnext") == "database systems\n\nnext"


def test_markdown_sections_become_metadata():
    md = b"# Handbook\n\nIntro text here.\n\n## Travel\n\nBook flights early.\n\n### Hotels\n\nStay near the office."
    doc = ingest_document("handbook.md", md, chunk_size=200, chunk_overlap=20)
    assert doc.title == "Handbook"
    sections = [c.metadata.get("section") for c in doc.chunks]
    assert "Handbook > Travel" in sections
    assert "Handbook > Travel > Hotels" in sections
    assert all(c.id.startswith(doc.doc_id) for c in doc.chunks)


def test_pdf_extraction_with_page_metadata():
    pdf = make_pdf(["Refunds are processed within ten business days.", "Contact support for help."])
    doc = ingest_document("refunds.pdf", pdf)
    assert "Refunds are processed" in doc.chunks[0].text
    assert doc.chunks[0].metadata["page"] == 1


def test_doc_id_is_content_hash():
    a = ingest_document("a.txt", b"same content")
    b = ingest_document("b.txt", b"same content")
    assert a.doc_id == b.doc_id


@pytest.mark.parametrize("name,data", [("image.png", b"\x89PNG"), ("empty.md", b"   "), ("broken.pdf", b"not a pdf")])
def test_rejects_unsupported_or_empty(name, data):
    with pytest.raises(UnsupportedDocument):
        ingest_document(name, data)
