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
    # The answer could not be generated, or every search failed.
    "error",
]

# "answered": the evidence answers the task (success).
# "partial" / "missing": related evidence only / none (short of evidence).
# "failed": every search of the task failed (search error or timeout).
TaskStatus = Literal["pending", "answered", "partial", "missing", "failed"]

REJECTED_MESSAGE = (
    "답변의 근거 출처를 검증하지 못해 답변을 제공하지 않습니다. "
    "질문을 조금 더 구체적으로 바꿔 다시 물어봐 주세요."
)
NO_EVIDENCE_MESSAGE = (
    "문서에서 관련 내용을 찾지 못했습니다. 검색 범위를 넓혀 다시 찾아봤지만 "
    "질문에 답할 근거가 없습니다."
)
ERROR_MESSAGE = "답변을 생성하는 중 오류가 발생했습니다."
SEARCH_FAILED_MESSAGE = (
    "문서 검색에 실패해 답변을 드리지 못했습니다. 잠시 후 다시 질문해 주세요."
)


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


class SearchCall(BaseModel):
    """One call of the search tool by a retrieval agent."""

    query: str
    sources: list[str] | None = None
    top_k: int
    candidate_pool: int
    neighbors: int = 0
    results: int = 0
    # Results at or above the relevance threshold.
    relevant: int = 0
    # Results the task had not seen before.
    new: int = 0
    top_score: float | None = None
    # Served from another agent's identical search for the same question.
    shared: bool = False
    error: str = ""
    seconds: float = 0.0


class AgentStep(BaseModel):
    """One search-and-review step of a retrieval agent."""

    round: int
    level: int
    # What led to this search: start, rewrite, widen, narrow or retry.
    action: str
    calls: list[SearchCall] = Field(default_factory=list)
    # Task status after reviewing the evidence.
    status: TaskStatus = "pending"
    # "model": the agent's model reviewed the evidence; "rule": decided in
    # code (no relevant passage, search failure).
    decided_by: Literal["", "model", "rule"] = ""
    # Next action chosen in the review (done, rewrite, widen, narrow, retry,
    # stop).
    decision: str = ""
    note: str = ""


class SubQueryStatus(BaseModel):
    """A search task of the plan and what its retrieval agent did."""

    query: str
    status: TaskStatus
    # Widest scope level searched.
    expansions: int = 0
    purpose: str = ""
    evidence_needed: str = ""
    sources: list[str] = Field(default_factory=list)
    # The query of the agent's last search (after any rewrites).
    final_query: str = ""
    # Chunk IDs the agent found to support the task.
    supporting: list[str] = Field(default_factory=list)
    missing: str = ""
    rounds: int = 0
    stop_reason: str = ""
    steps: list[AgentStep] = Field(default_factory=list)


class Assessment(BaseModel):
    """Whether the whole question can be answered from the tasks' evidence."""

    round: int = 0
    # Every task found evidence that answers it.
    complete: bool = False
    answered: list[int] = Field(default_factory=list)
    short: list[int] = Field(default_factory=list)
    failed: list[int] = Field(default_factory=list)
    rerun: list[int] = Field(default_factory=list)
    # Requirements of the question still without enough evidence.
    missing: list[str] = Field(default_factory=list)
    decision: Literal["", "rerun", "answer", "no_evidence", "search_failed"] = ""


class Usage(BaseModel):
    llm_calls: int = 0
    llm_by_step: dict[str, int] = Field(default_factory=dict)
    # Calls that reached the search tool (identical searches shared between
    # agents count once).
    search_calls: int = 0
    search_failures: int = 0
    rounds: int = 0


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
    intent: str = ""
    sub_queries: list[SubQueryStatus] = Field(default_factory=list)
    target_sources: list[str] = Field(default_factory=list)
    expansions: int = 0
    assessment: Assessment | None = None
    evidence: list[EvidenceRef] = Field(default_factory=list)
    search_backend: str = ""
    usage: Usage = Field(default_factory=Usage)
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
