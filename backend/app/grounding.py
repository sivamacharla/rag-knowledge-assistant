"""Citation-based groundedness checks, used at query time and by the evaluation harness.

A sentence counts as supported when it cites at least one valid source and enough of its
content terms appear in a cited source. This is a lexical proxy, not proof of faithfulness,
but it is cheap, deterministic, and catches uncited or invented statements.
"""

from __future__ import annotations

import re

from .generation import NO_ANSWER
from .store import ScoredChunk
from .text import split_sentences, tokenize

CITATION_RE = re.compile(r"\[(\d+)\]")


def is_no_answer(answer: str) -> bool:
    return answer.strip().lower().startswith(NO_ANSWER.lower()[:20])


def cited_numbers(answer: str) -> list[int]:
    return sorted({int(n) for n in CITATION_RE.findall(answer)})


def check_grounding(answer: str, sources: list[ScoredChunk], threshold: float = 0.6) -> dict:
    if is_no_answer(answer):
        return {"abstained": True, "groundedness": 1.0, "unsupported_sentences": [], "sentences": 0}
    source_terms = [set(tokenize(s.chunk.text)) for s in sources]
    total, supported, unsupported = 0, 0, []
    for sentence in split_sentences(answer):
        clean = CITATION_RE.sub("", sentence).strip()
        terms = set(tokenize(clean))
        if not terms:
            continue
        total += 1
        valid = [n for n in CITATION_RE.findall(sentence) if 1 <= int(n) <= len(sources)]
        support = max((len(terms & source_terms[int(n) - 1]) / len(terms) for n in valid), default=0.0)
        if valid and support >= threshold:
            supported += 1
        else:
            unsupported.append({"sentence": clean, "support": round(support, 3), "cited": [int(n) for n in valid]})
    return {
        "abstained": False,
        "groundedness": round(supported / total, 3) if total else 0.0,
        "unsupported_sentences": unsupported,
        "sentences": total,
    }
