"""JSON response of the answer pipeline (also what the evaluation scores)."""

from typing import Literal

from pydantic import BaseModel, Field

from app.rag.types import formatLocation

AnswerStatus = Literal[
    # Answered from the documents; every citation verified.
    "answered",
    # The documents do not contain the answer.
    "unanswerable",
    # The answer cited a source that was not retrieved (or none at all), so
    # the whole answer was withheld.
    "rejected",
    # Small talk that needed no document search.
    "chat",
    "error",
]

REJECTED_MESSAGE = (
    "답변의 근거 출처를 검증하지 못해 답변을 제공하지 않습니다. "
    "질문을 조금 더 구체적으로 바꿔 다시 물어봐 주세요."
)
NO_EVIDENCE_MESSAGE = (
    "문서에서 관련 내용을 찾지 못했습니다. 검색 범위를 넓혀 다시 찾아봤지만 "
    "질문에 답할 근거가 없습니다."
)
ERROR_MESSAGE = "답변을 생성하는 중 오류가 발생했습니다."


class Citation(BaseModel):
    label: str
    chunk_id: str
    source: str
    section: str = ""
    location: str
    page_start: int | None = None
    page_end: int | None = None
    time_start: float | None = None
    time_end: float | None = None


class EvidenceRef(BaseModel):
    label: str
    chunk_id: str
    source: str
    location: str
    score: float
    queries: list[int]
    text: str


class Verification(BaseModel):
    ok: bool
    reason: Literal["ok", "unknown_citation", "no_citation", "not_checked"]
    cited: list[str] = Field(default_factory=list)
    unknown: list[str] = Field(default_factory=list)
    attempts: int = 0


class SubQueryStatus(BaseModel):
    query: str
    status: Literal["answered", "partial", "missing"]
    expansions: int = 0


class AnswerResult(BaseModel):
    status: AnswerStatus
    answerable: bool
    # Answer text with [S#] citation labels (or a fixed message when the
    # answer was withheld).
    answer: str
    # The generated answer that failed citation verification (status
    # "rejected"); kept for debugging and evaluation, never shown to users.
    withheld_answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    verification: Verification
    question: str
    standalone_question: str = ""
    sub_queries: list[SubQueryStatus] = Field(default_factory=list)
    target_sources: list[str] = Field(default_factory=list)
    expansions: int = 0
    evidence: list[EvidenceRef] = Field(default_factory=list)
    search_backend: str = ""
    timings: dict[str, float] = Field(default_factory=dict)


def citationFromEvidence(evidence) -> Citation:
    hit = evidence.hit

    return Citation(
        label=evidence.label,
        chunk_id=hit.chunk_id,
        source=hit.source,
        section=hit.section,
        location=formatLocation(hit),
        page_start=hit.page_start,
        page_end=hit.page_end,
        time_start=hit.time_start,
        time_end=hit.time_end,
    )


def evidenceRef(evidence) -> EvidenceRef:
    hit = evidence.hit

    return EvidenceRef(
        label=evidence.label,
        chunk_id=hit.chunk_id,
        source=hit.source,
        location=formatLocation(hit),
        score=round(hit.score, 4),
        queries=evidence.queries,
        text=hit.text,
    )
