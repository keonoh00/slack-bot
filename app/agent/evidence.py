"""Merging search results from several sub-queries into one evidence set."""

from collections.abc import Mapping, Sequence

from pydantic import BaseModel

from app.rag.types import Hit, formatLocation

CHARS_PER_TOKEN = 2.0
HEADER_TOKENS = 30


class Evidence(BaseModel):
    # Citation label shown to the model, e.g. "S3".
    label: str
    # Indices of the sub-queries this chunk was retrieved for.
    queries: list[int]
    hit: Hit


def estimateTokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN) + HEADER_TOKENS


def unionHits(existing: Sequence[Hit], new: Sequence[Hit]) -> list[Hit]:
    """Union by chunk_id, keeping the higher score, sorted by score."""
    best: dict[str, Hit] = {}

    for hit in [*existing, *new]:
        current = best.get(hit.chunk_id)

        if current is None or hit.score > current.score:
            best[hit.chunk_id] = hit

    return sorted(best.values(), key=lambda hit: hit.score, reverse=True)


def selectEvidence(
    perQuery: Mapping[int, Sequence[Hit]],
    minScore: float,
    budgetTokens: int,
) -> list[Evidence]:
    """Merge per-sub-query hits into one labeled evidence list.

    Hits below minScore are dropped. The remaining hits are taken round-robin
    by rank across sub-queries, so every sub-query is represented before any
    one of them gets a second chunk, until the token budget is spent.
    Duplicates are kept once, with every sub-query they belong to. The result
    is ordered by document and position so neighboring chunks read in order.
    """
    ranked = {
        index: sorted(
            (hit for hit in hits if hit.score >= minScore),
            key=lambda hit: hit.score,
            reverse=True,
        )
        for index, hits in perQuery.items()
    }

    membership: dict[str, set[int]] = {}

    for index, hits in ranked.items():
        for hit in hits:
            membership.setdefault(hit.chunk_id, set()).add(index)

    selected: dict[str, Hit] = {}
    used = 0
    depth = 0
    maxDepth = max((len(hits) for hits in ranked.values()), default=0)
    budgetFull = False

    while depth < maxDepth and not budgetFull:
        for index in sorted(ranked):
            hits = ranked[index]

            if depth >= len(hits):
                continue

            hit = hits[depth]

            if hit.chunk_id in selected:
                continue

            cost = estimateTokens(hit.text)

            if selected and used + cost > budgetTokens:
                budgetFull = True
                break

            selected[hit.chunk_id] = hit
            used += cost

        depth += 1

    ordered = sorted(selected.values(), key=lambda hit: (hit.source, hit.ordinal))

    return [
        Evidence(
            label=f"S{number}",
            queries=sorted(membership.get(hit.chunk_id, set())),
            hit=hit,
        )
        for number, hit in enumerate(ordered, start=1)
    ]


def coveredQueries(evidence: Sequence[Evidence]) -> set[int]:
    return {index for item in evidence for index in item.queries}


def formatEvidence(evidence: Sequence[Evidence]) -> str:
    blocks = []

    for item in evidence:
        hit = item.hit
        header = f"[{item.label}] 문서: {hit.source} | 위치: {formatLocation(hit)}"

        if hit.section:
            header += f" | 섹션: {hit.section}"

        blocks.append(f"{header}\n{hit.text.strip()}")

    return "\n\n".join(blocks)
