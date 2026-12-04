"""End-to-end tests of the answer graph with a fake LLM and search backend."""

import asyncio
from contextlib import asynccontextmanager

from app.agent import graph
from app.agent.graph import DraftAnswer, Judgement, QueryPlan, SubQueryAssessment
from app.agent.result import NO_EVIDENCE_MESSAGE, REJECTED_MESSAGE
from app.config.env import env
from app.rag.types import DocumentInfo, Hit


def hit(
    chunkId: str, score: float, ordinal: int = 0, text: str = "2026년 목표는 30%이다."
):
    return Hit(
        chunk_id=chunkId,
        doc_id="d1",
        source="plan.pdf",
        ordinal=ordinal,
        text=text,
        score=score,
        page_start=ordinal + 1,
        page_end=ordinal + 1,
    )


def answered(*labels: str, index: int = 1) -> Judgement:
    return Judgement(
        assessments=[
            SubQueryAssessment(index=index, status="answered", labels=list(labels))
        ],
        sufficient=True,
    )


class FakeBackend:
    name = "fake"

    def __init__(self, results):
        self.results = results
        self.calls = []

    async def documents(self):
        return [
            DocumentInfo(source="plan.pdf", chunks=10),
            DocumentInfo(source="other.pdf", chunks=5),
        ]

    async def search(self, query, options):
        self.calls.append((query, options))
        return self.results(query, options)


class FakeLLM:
    def __init__(self, plan, judgements=(), drafts=()):
        self.plan = plan
        self.judgements = list(judgements)
        self.drafts = list(drafts)
        self.calls = []

    async def __call__(self, schema, messages, maxTokens, model=None):
        self.calls.append(schema.__name__)

        if schema is QueryPlan:
            return self.plan

        if schema is Judgement:
            return self.judgements.pop(0) if self.judgements else None

        if schema is DraftAnswer:
            return self.drafts.pop(0)

        raise AssertionError(schema)


def run(monkeypatch, backend, llm, question="2026년 목표는?"):
    @asynccontextmanager
    async def openBackend():
        yield backend

    monkeypatch.setattr(graph, "openSearchBackend", openBackend)
    monkeypatch.setattr(graph, "invokeJson", llm)

    return asyncio.run(graph.answerQuestion(question))


def simplePlan(**overrides) -> QueryPlan:
    data = {
        "needs_search": True,
        "standalone_question": "2026년 정보보호 목표는?",
        "sub_queries": ["2026년 정보보호 목표"],
        "target_sources": [],
    }
    return QueryPlan(**(data | overrides))


def test_answer_with_verified_citation(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.9)])
    llm = FakeLLM(
        simplePlan(target_sources=["plan.pdf", "unknown.pdf"]),
        [answered("S1")],
        [DraftAnswer(answerable=True, answer="2026년 목표는 30%입니다 [S1].")],
    )

    result = run(monkeypatch, backend, llm, question="<@U123ABC> 2026년 목표는?")

    assert result.status == "answered"
    assert result.question == "2026년 목표는?"
    assert result.verification.ok
    assert [c.chunk_id for c in result.citations] == ["d1-0001"]
    assert result.expansions == 0
    assert result.search_backend == "fake"
    assert result.target_sources == ["plan.pdf"]
    # The first search is limited to the document the question named.
    assert backend.calls[0][1].sources == ["plan.pdf"]
    assert "total" in result.timings


def test_insufficient_evidence_widens_the_search(monkeypatch):
    def results(query, options):
        if options.sources is None and options.neighbors == 1:
            return [hit("d1-0002", 0.9, ordinal=1)]
        return [hit("d1-0001", 0.01)]

    backend = FakeBackend(results)
    llm = FakeLLM(
        simplePlan(target_sources=["plan.pdf"]),
        [answered("S1")],
        [DraftAnswer(answerable=True, answer="30%입니다 [S1].")],
    )

    result = run(monkeypatch, backend, llm)

    assert result.status == "answered"
    assert result.expansions == 1
    assert result.sub_queries[0].expansions == 1
    assert [c.chunk_id for c in result.citations] == ["d1-0002"]

    # Level 0 searches the named document and the whole collection.
    assert [options.sources for _, options in backend.calls[:2]] == [
        ["plan.pdf"],
        None,
    ]

    widened = backend.calls[2][1]
    assert widened.sources is None
    assert widened.candidate_pool == min(env.rag.CANDIDATE_POOL * 3, 500)
    assert widened.top_k == min(env.rag.TOP_K * 2, 50)
    # No passage passed the relevance threshold, so the judge model was not
    # asked at level 0.
    assert llm.calls.count("Judgement") == 1


def test_partial_evidence_searches_broader_query(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.5)])
    partial = Judgement(
        assessments=[
            SubQueryAssessment(
                index=1, status="partial", labels=["S1"], broader_query="정보보호 목표"
            )
        ]
    )
    llm = FakeLLM(
        simplePlan(),
        [partial, answered("S1")],
        [DraftAnswer(answerable=True, answer="답 [S1]")],
    )

    result = run(monkeypatch, backend, llm)

    assert result.status == "answered"
    assert [query for query, _ in backend.calls] == [
        "2026년 정보보호 목표",
        "2026년 정보보호 목표",
        "정보보호 목표",
    ]


def test_judge_claiming_answered_without_labels_is_not_trusted(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.5)])
    llm = FakeLLM(
        simplePlan(),
        [answered(), answered("S1")],
        [DraftAnswer(answerable=True, answer="답 [S1]")],
    )

    result = run(monkeypatch, backend, llm)

    assert result.expansions == 1


def test_no_evidence_after_all_expansions_is_unanswerable(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.01)])
    llm = FakeLLM(simplePlan(), [], [])

    result = run(monkeypatch, backend, llm)

    assert result.status == "unanswerable"
    assert result.answer == NO_EVIDENCE_MESSAGE
    assert result.expansions == env.rag.MAX_EXPANSIONS
    assert "DraftAnswer" not in llm.calls
    # The last level also searches with the full standalone question.
    assert backend.calls[-1][0] == "2026년 정보보호 목표는?"


def test_unknown_citation_withholds_the_whole_answer(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.9)])
    drafts = [
        DraftAnswer(
            answerable=True, answer=f"목표는 30%입니다 [S1]. 기간은 3년 [S{n}]."
        )
        for n in range(7, 7 + env.rag.CITATION_RETRIES + 1)
    ]
    llm = FakeLLM(simplePlan(), [answered("S1")], drafts)

    result = run(monkeypatch, backend, llm)

    assert result.status == "rejected"
    assert result.answer == REJECTED_MESSAGE
    assert result.withheld_answer is not None
    assert result.citations == []
    assert result.verification.reason == "unknown_citation"
    assert result.verification.attempts == env.rag.CITATION_RETRIES + 1


def test_answer_is_regenerated_after_failed_verification(monkeypatch):
    if env.rag.CITATION_RETRIES < 1:
        return

    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.9)])
    llm = FakeLLM(
        simplePlan(),
        [answered("S1")],
        [
            DraftAnswer(answerable=True, answer="목표는 30%입니다."),
            DraftAnswer(answerable=True, answer="목표는 30%입니다 [S1]."),
        ],
    )

    result = run(monkeypatch, backend, llm)

    assert result.status == "answered"
    assert result.verification.attempts == 2


def test_sub_query_results_are_merged(monkeypatch):
    shared = hit("d1-0001", 0.6, ordinal=1, text="공통 근거")

    def results(query, options):
        if query == "A 예산":
            return [hit("d1-0005", 0.9, ordinal=5, text="A 예산"), shared]
        return [hit("d1-0003", 0.8, ordinal=3, text="B 예산"), shared]

    backend = FakeBackend(results)
    judgement = Judgement(
        assessments=[
            SubQueryAssessment(index=1, status="answered", labels=["S3"]),
            SubQueryAssessment(index=2, status="answered", labels=["S2"]),
        ],
        sufficient=True,
    )
    llm = FakeLLM(
        simplePlan(sub_queries=["A 예산", "B 예산"]),
        [judgement],
        [DraftAnswer(answerable=True, answer="A는 [S3], B는 [S2].")],
    )

    result = run(monkeypatch, backend, llm)

    assert [ref.chunk_id for ref in result.evidence] == [
        "d1-0001",
        "d1-0003",
        "d1-0005",
    ]
    assert result.evidence[0].queries == [0, 1]
    assert [c.chunk_id for c in result.citations] == ["d1-0005", "d1-0003"]


def test_small_talk_skips_search(monkeypatch):
    backend = FakeBackend(lambda query, options: [])
    llm = FakeLLM(simplePlan(needs_search=False))

    async def fakeText(messages, maxTokens, temperature=None):
        return "안녕하세요!"

    monkeypatch.setattr(graph, "invokeText", fakeText)

    result = run(monkeypatch, backend, llm, question="안녕")

    assert result.status == "chat"
    assert result.answer == "안녕하세요!"
    assert backend.calls == []


def test_failed_planning_searches_the_question_as_is(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.9)])
    llm = FakeLLM(
        None, [answered("S1")], [DraftAnswer(answerable=True, answer="답 [S1]")]
    )

    result = run(monkeypatch, backend, llm, question="원래 질문")

    assert backend.calls[0][0] == "원래 질문"
    assert result.status == "answered"


def test_refusal_after_sufficient_judgement_widens_the_search(monkeypatch):
    # The level 0 evidence does not answer the question; the wider search does.
    def results(query, options):
        if options.neighbors:
            return [hit("d1-0007", 0.9, ordinal=7, text="회의에서 30일로 확정했다.")]
        return [hit("d1-0001", 0.9)]

    backend = FakeBackend(results)
    llm = FakeLLM(
        simplePlan(target_sources=["plan.pdf"]),
        [answered("S1"), answered("S2")],
        [
            DraftAnswer(answerable=False, answer="회의 내용은 근거에 없습니다."),
            DraftAnswer(answerable=True, answer="30일로 확정했습니다 [S2]."),
        ],
    )

    result = run(monkeypatch, backend, llm)

    assert result.status == "answered"
    assert result.expansions == 1
    assert result.sub_queries[0].expansions == 1
    assert backend.calls[2][1].neighbors == 1
    assert [c.chunk_id for c in result.citations] == ["d1-0007"]


def test_refusal_at_the_widest_scope_is_final(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.9)])
    drafts = [
        DraftAnswer(answerable=False, answer="확인할 수 없습니다.")
        for _ in range(env.rag.MAX_EXPANSIONS + 1)
    ]
    llm = FakeLLM(simplePlan(), [], drafts)

    result = run(monkeypatch, backend, llm)

    assert result.status == "unanswerable"
    assert result.expansions == env.rag.MAX_EXPANSIONS
    assert llm.calls.count("DraftAnswer") == env.rag.MAX_EXPANSIONS + 1
