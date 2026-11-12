"""Small text utilities shared by retrieval, reranking, generation and evaluation."""

import re

TOKEN_RE = re.compile(r"[a-z0-9]+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")

STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have how i if in into
    is it its me my of on or our should so than that the their them then there these they this to
    was we were what when where which who why will with would you your about after also any before
    each may must not only other over same such under up very via many much""".split()
)


def _stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lower-case, alphanumeric tokens with stopwords removed and a light plural stem."""
    return [_stem(t) for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def raw_terms(text: str) -> list[str]:
    """Lower-case, non-stopword tokens without stemming (for engines that stem themselves, e.g. Postgres FTS)."""
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [s.strip() for s in SENTENCE_RE.split(text) if s.strip()]
