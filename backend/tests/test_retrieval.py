from app.ingestion import Chunk
from app.retrieval import OverlapReranker, rrf_fuse
from app.store import ScoredChunk


def sc(cid: str, score: float = 1.0, text: str = "") -> ScoredChunk:
    return ScoredChunk(Chunk(cid, "doc", "doc.md", 0, text or cid), score)


def test_rrf_rewards_agreement_between_searches():
    semantic = [sc("a"), sc("b"), sc("c")]
    lexical = [sc("d"), sc("b"), sc("e")]
    fused = [r.chunk.id for r in rrf_fuse([semantic, lexical])]
    assert fused[0] == "b"  # ranked 2nd in both lists beats 1st in only one
    assert set(fused) == {"a", "b", "c", "d", "e"}


def test_overlap_reranker_prefers_query_coverage():
    candidates = [
        sc("x", 0.9, "Company holidays and winter break."),
        sc("y", 0.5, "Hotel limit is 250 dollars per night."),
    ]
    ranked = OverlapReranker().rerank("hotel limit per night", candidates, top_k=2)
    assert ranked[0].chunk.id == "y"


def test_hybrid_retrieval_finds_the_right_document(seeded):
    results, _ = seeded.retriever.retrieve("minimum password length", k=3)
    assert results[0].chunk.source == "security_policy.md"


def test_doc_filter_restricts_results(seeded):
    docs = {d["source"]: d["doc_id"] for d in seeded.store.list_documents()}
    results, _ = seeded.retriever.retrieve("password", k=5, doc_ids=[docs["expense_policy.md"]])
    assert results and all(r.chunk.source == "expense_policy.md" for r in results)


def test_retrieval_cache_hit_and_invalidation(seeded):
    _, hit1 = seeded.retriever.retrieve("hotel reimbursement", k=3)
    _, hit2 = seeded.retriever.retrieve("hotel reimbursement", k=3)
    assert (hit1, hit2) == (False, True)
    seeded.ingest("new.md", b"# New\n\nHotel reimbursement changed to 300 dollars.")
    _, hit3 = seeded.retriever.retrieve("hotel reimbursement", k=3)
    assert hit3 is False  # ingest bumps the corpus version


def test_delete_removes_document(seeded):
    doc_id = seeded.store.list_documents()[0]["doc_id"]
    before = seeded.store.count()
    assert seeded.delete(doc_id)
    assert seeded.store.count() < before
    assert not seeded.delete(doc_id)
