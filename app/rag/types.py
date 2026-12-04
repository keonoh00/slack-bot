"""Data types shared by the search backends, the MCP server and the pipeline.

This module has no heavy imports so it can be used from tests and from the
MCP client without loading models.
"""

from pydantic import BaseModel, Field


class SearchOptions(BaseModel):
    top_k: int = Field(default=6, ge=1, le=50)
    # Candidates fetched from each retriever (dense, sparse) before fusion.
    candidate_pool: int = Field(default=40, ge=1, le=500)
    # Restrict the search to these document names. None searches everything.
    sources: list[str] | None = None
    # Also consider the chunks this many positions before and after each
    # candidate in the same document.
    neighbors: int = Field(default=0, ge=0, le=3)


class Hit(BaseModel):
    chunk_id: str
    doc_id: str
    source: str
    ordinal: int
    kind: str = "pdf"
    section: str = ""
    page_start: int | None = None
    page_end: int | None = None
    time_start: float | None = None
    time_end: float | None = None
    text: str
    # Cross-encoder relevance probability (0..1).
    score: float = 0.0
    # 1-based rank after hybrid fusion; None for chunks added as neighbors.
    fusion_rank: int | None = None


class SearchResponse(BaseModel):
    query: str
    hits: list[Hit]


class DocumentInfo(BaseModel):
    source: str
    chunks: int


class DocumentList(BaseModel):
    documents: list[DocumentInfo]


class ChunkList(BaseModel):
    chunks: list[Hit]
    missing: list[str] = Field(default_factory=list)


def formatLocation(hit: Hit) -> str:
    """Human readable location such as '12쪽', '12–13쪽' or '03:12–04:05'."""
    if hit.time_start is not None:
        start = _formatSeconds(hit.time_start)
        end = _formatSeconds(hit.time_end) if hit.time_end is not None else None
        return f"{start}–{end}" if end and end != start else start

    if hit.page_start is not None:
        if hit.page_end is not None and hit.page_end != hit.page_start:
            return f"{hit.page_start}–{hit.page_end}쪽"
        return f"{hit.page_start}쪽"

    return f"구간 {hit.ordinal + 1}"


def _formatSeconds(value: float) -> str:
    total = int(value)
    hours, rest = divmod(total, 3600)
    minutes, seconds = divmod(rest, 60)

    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"

    return f"{minutes:02d}:{seconds:02d}"
