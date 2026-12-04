"""Keyword (sparse) vectors for BM25-style search in Qdrant.

Korean has no spaces between many morphemes, so Hangul runs are indexed as
character bigrams, which match word stems regardless of attached particles
("보안정책을" and "보안정책" share "보안", "안정", "정책"). Latin words and
numbers are kept whole so years, versions and figures match exactly.

Documents store the BM25 term-frequency part; Qdrant applies IDF itself
(the collection's sparse vector uses Modifier.IDF). Queries use weight 1 for
each distinct term, so the dot product is the BM25 score.

Tables are stored as HTML; tags and entities are dropped before tokenizing so
"<td>", "<br/>" and "&amp;" do not become terms.
"""

import hashlib
import html
import re
import unicodedata
from collections import Counter

K1 = 1.2
B = 0.75
# Average document length in terms. Fixed rather than measured so documents
# can be added one at a time without rescoring the whole collection.
AVG_DOC_LENGTH = 600.0

_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_TOKEN = re.compile(r"[가-힣]+|[a-z0-9]+(?:[._\-][a-z0-9]+)*")
_TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s[^<>]*)?/?>")


def plainText(text: str) -> str:
    """Text without HTML tags and entities ("<td>a &amp; b</td>" -> " a & b ")."""
    return html.unescape(_TAG.sub(" ", text))


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", plainText(text)).lower()
    text = _THOUSANDS.sub("", text)

    tokens: list[str] = []

    for match in _TOKEN.finditer(text):
        token = match.group()

        if "가" <= token[0] <= "힣":
            if len(token) == 1:
                tokens.append(token)
            else:
                tokens.extend(token[i : i + 2] for i in range(len(token) - 1))
        else:
            tokens.append(token)

    return tokens


def termId(term: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(term.encode("utf-8"), digest_size=4).digest(), "little"
    )


def documentVector(text: str) -> tuple[list[int], list[float]]:
    tokens = tokenize(text)

    if not tokens:
        return [], []

    norm = K1 * (1 - B + B * len(tokens) / AVG_DOC_LENGTH)
    counts: Counter[int] = Counter(termId(token) for token in tokens)

    indices = sorted(counts)
    values = [counts[i] * (K1 + 1) / (counts[i] + norm) for i in indices]

    return indices, values


def queryVector(text: str) -> tuple[list[int], list[float]]:
    indices = sorted({termId(token) for token in tokenize(text)})

    return indices, [1.0] * len(indices)
