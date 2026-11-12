from app.generation import NO_ANSWER, ExtractiveGenerator, build_messages
from app.grounding import check_grounding, cited_numbers
from app.ingestion import Chunk
from app.store import ScoredChunk


def src(text: str, n: int = 0) -> ScoredChunk:
    return ScoredChunk(Chunk(f"d:{n}", "d", "doc.md", n, text, {"section": "S"}), 1.0)


SOURCES = [
    src("Passwords must be at least 14 characters long. Multi-factor authentication is required for email.", 0),
    src("Lost devices must be reported to the security team within 1 hour.", 1),
]


def test_extractive_answer_cites_sources():
    answer = ExtractiveGenerator().answer("How long must passwords be?", SOURCES)
    assert "14 characters" in answer
    assert cited_numbers(answer) == [1]


def test_extractive_abstains_when_focus_term_is_missing():
    # "ceo" appears in no source, so the common terms alone must not produce an answer.
    sources = [
        src("This policy for Lumen Ridge Software covers passwords.", 0),
        src("Lumen Ridge Software requires laptops to be encrypted.", 1),
    ]
    assert ExtractiveGenerator().answer("Who is the CEO of Lumen Ridge Software?", sources) == NO_ANSWER


def test_extractive_abstains_without_support():
    assert ExtractiveGenerator().answer("What is the 401k match?", SOURCES) == NO_ANSWER
    assert ExtractiveGenerator().answer("anything", []) == NO_ANSWER


def test_grounding_flags_uncited_and_unsupported_sentences():
    good = check_grounding("Passwords must be at least 14 characters long [1].", SOURCES)
    assert good["groundedness"] == 1.0 and not good["unsupported_sentences"]

    uncited = check_grounding("Passwords must be at least 14 characters long.", SOURCES)
    assert uncited["groundedness"] == 0.0

    invented = check_grounding("Employees get free lunch every Friday [2].", SOURCES)
    assert invented["unsupported_sentences"][0]["cited"] == [2]

    out_of_range = check_grounding("Passwords are long [7].", SOURCES)
    assert out_of_range["groundedness"] == 0.0


def test_abstention_counts_as_grounded():
    assert check_grounding(NO_ANSWER, SOURCES)["abstained"] is True


def test_prompt_contains_numbered_sources_and_history():
    messages = build_messages("Q?", SOURCES, [{"role": "user", "content": "earlier"}, {"role": "tool", "content": "x"}])
    assert messages[0]["role"] == "system" and "ONLY" in messages[0]["content"]
    assert [m["role"] for m in messages] == ["system", "user", "user"]
    assert "[1] (doc.md, S)" in messages[-1]["content"] and "[2]" in messages[-1]["content"]
