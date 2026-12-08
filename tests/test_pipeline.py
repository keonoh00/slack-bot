"""End-to-end tests of the agent graph with a fake LLM and search tool."""

import asyncio
from contextlib import asynccontextmanager

import pytest

from app.agent import graph, llm
from app.agent.graph import DraftAnswer, QueryPlan, RetrievalReview, SearchTask
from app.agent.result import (
    NO_EVIDENCE_MESSAGE,
    REJECTED_MESSAGE,
    SEARCH_FAILED_MESSAGE,
)
from app.config.env import env
from app.rag.types import DocumentInfo, Hit

QUESTION = "2026년 정보보호 목표는?"


def hit(
    chunkId: str,
    score: float,
    ordinal: int = 0,
    text: str = "2026년 목표는 30%이다.",
    source: str = "plan.pdf",
):
    return Hit(
        chunk_id=chunkId,
        doc_id="d1",
        source=source,
        ordinal=ordinal,
        text=text,
        score=score,
        page_start=ordinal + 1,
        page_end=ordinal + 1,
    )


def answered(*labels: str) -> RetrievalReview:
    return RetrievalReview(status="answered", labels=list(labels), action="done")


class FakeBackend:
    name = "fake"

    def __init__(self, results):
        self.results = results
        self.calls = []
        self.active = 0
        self.maxActive = 0

    async def documents(self):
        return [
            DocumentInfo(source="plan.pdf", chunks=10),
            DocumentInfo(source="other.pdf", chunks=5),
        ]

    async def search(self, query, options):
        self.calls.append((query, options))
        self.active += 1
        self.maxActive = max(self.maxActive, self.active)

        try:
            await asyncio.sleep(0.01)
            return self.results(query, options)
        finally:
            self.active -= 1


class FakeLLM:
    """Plan, retrieval reviews (a list, or a function of the task query) and drafts."""

    def __init__(self, plan, reviews=(), drafts=()):
        self.plan = plan
        self.reviews = reviews if callable(reviews) else list(reviews)
        self.drafts = list(drafts)
        self.calls = []
        self.messages = {}

    async def __call__(self, schema, messages, maxTokens, model=None):
        self.calls.append(schema.__name__)
        self.messages.setdefault(schema.__name__, []).append(messages)

        if schema is QueryPlan:
            return self.plan

        if schema is RetrievalReview:
            if callable(self.reviews):
                return self.reviews(messages[-1].content)

            return self.reviews.pop(0) if self.reviews else None

        if schema is DraftAnswer:
            return self.drafts.pop(0)

        raise AssertionError(schema)


def run(monkeypatch, backend, llmFake, question=QUESTION, history=None):
    @asynccontextmanager
    async def openBackend():
        yield backend

    monkeypatch.setattr(graph, "openSearchBackend", openBackend)
    monkeypatch.setattr(llm, "invokeJson", llmFake)

    return asyncio.run(graph.answerQuestion(question, history))


def task(query="2026년 정보보호 목표", purpose="2026년 목표", **fields) -> SearchTask:
    return SearchTask(query=query, purpose=purpose, **fields)


def simplePlan(*tasks: SearchTask, **fields) -> QueryPlan:
    data = {
        "needs_search": True,
        "standalone_question": QUESTION,
        "intent": "2026년 목표 수치",
        "tasks": list(tasks) or [task()],
    }
    return QueryPlan(**(data | fields))


def queriesOf(backend) -> list[str]:
    return [query for query, _ in backend.calls]


# Single question ------------------------------------------------------------


def test_single_question_is_answered_with_verified_citation(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.9)])
    fake = FakeLLM(
        simplePlan(task(sources=["plan.pdf", "unknown.pdf"])),
        [answered("S1")],
        [DraftAnswer(answerable=True, answer="2026년 목표는 30%입니다 [S1].")],
    )

    result = run(monkeypatch, backend, fake, question="<@U123ABC> 2026년 목표는?")

    assert result.status == "answered"
    assert result.question == "2026년 목표는?"
    assert result.verification.ok
    assert [c.chunk_id for c in result.citations] == ["d1-0001"]
    assert result.search_backend == "fake"
    assert result.target_sources == ["plan.pdf"]
    assert result.assessment.complete
    assert result.sub_queries[0].status == "answered"
    assert result.sub_queries[0].supporting == ["d1-0001"]
    assert result.sub_queries[0].stop_reason == "answered"
    # The named document is searched on its own and with the whole collection.
    assert [options.sources for _, options in backend.calls] == [["plan.pdf"], None]
    # plan, one review, one answer; no extra model calls.
    assert fake.calls == ["QueryPlan", "RetrievalReview", "DraftAnswer"]
    assert result.usage.llm_calls == 3
    assert result.usage.search_calls == 2
    assert result.usage.rounds == 1
    assert "total" in result.timings and "round_1" in result.timings


def test_failed_planning_searches_the_question_as_is(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.9)])
    fake = FakeLLM(
        None, [answered("S1")], [DraftAnswer(answerable=True, answer="답 [S1]")]
    )

    result = run(monkeypatch, backend, fake, question="원래 질문")

    assert queriesOf(backend)[0] == "원래 질문"
    assert result.status == "answered"


def test_small_talk_skips_search(monkeypatch):
    backend = FakeBackend(lambda query, options: [])
    fake = FakeLLM(simplePlan(needs_search=False))

    async def fakeText(messages, maxTokens, temperature=None):
        return "안녕하세요!"

    monkeypatch.setattr(llm, "invokeText", fakeText)

    result = run(monkeypatch, backend, fake, question="안녕")

    assert result.status == "chat"
    assert result.answer == "안녕하세요!"
    assert backend.calls == []
    assert result.usage.llm_by_step == {"plan": 1, "chat": 1}


# Compound question ----------------------------------------------------------


def compoundResults(query, options):
    shared = hit("d1-0001", 0.6, ordinal=1, text="공통 근거")

    if query == "A 예산":
        return [hit("d1-0005", 0.9, ordinal=5, text="A 예산은 10억"), shared]

    return [hit("d1-0003", 0.8, ordinal=3, text="B 예산은 20억"), shared]


def test_compound_question_runs_one_agent_per_task_in_parallel(monkeypatch):
    backend = FakeBackend(compoundResults)

    def review(content):
        # Each agent sees only its own task's two passages, labeled by
        # position: the shared chunk (ordinal 1) is S1 for both.
        assert "공통 근거" in content
        # Each agent judges only its own task; the other is named as such.
        own, other = (
            ("A의 예산", "B의 예산")
            if "A 예산" in content
            else ("B의 예산", "A의 예산")
        )
        assert f"Your task: {own}" in content
        assert f"not your task):\n- {other}" in content
        return answered("S2")

    fake = FakeLLM(
        simplePlan(task("A 예산", "A의 예산"), task("B 예산", "B의 예산")),
        review,
        [DraftAnswer(answerable=True, answer="A는 10억 [S3], B는 20억 [S2].")],
    )

    result = run(monkeypatch, backend, fake)

    assert result.status == "answered"
    # Both agents' searches were in flight at the same time.
    assert backend.maxActive == 2
    assert fake.calls.count("RetrievalReview") == 2
    assert [s.status for s in result.sub_queries] == ["answered", "answered"]
    assert result.sub_queries[0].supporting == ["d1-0005"]
    assert result.sub_queries[1].supporting == ["d1-0003"]
    # The shared chunk appears once, with both tasks.
    assert [ref.chunk_id for ref in result.evidence] == [
        "d1-0001",
        "d1-0003",
        "d1-0005",
    ]
    assert result.evidence[0].queries == [0, 1]
    assert [c.chunk_id for c in result.citations] == ["d1-0005", "d1-0003"]

    prompt = fake.messages["DraftAnswer"][0][-1].content
    assert "1. A의 예산 [S3]" in prompt
    assert "2. B의 예산 [S2]" in prompt


def test_identical_searches_of_two_agents_are_shared(monkeypatch):
    # Both tasks widen to every level, where each also searches the full
    # question: that search is sent once per level, not once per agent.
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.01)])
    fake = FakeLLM(simplePlan(task("A 예산", "A"), task("B 예산", "B")))
    monkeypatch.setattr(env.rag, "AGENT_STEPS", 5)

    result = run(monkeypatch, backend, fake)

    assert result.status == "unanswerable"
    assert queriesOf(backend).count(QUESTION) == env.rag.MAX_EXPANSIONS
    shared = [
        call
        for item in result.sub_queries
        for step in item.steps
        for call in step.calls
        if call.shared
    ]
    assert [call.query for call in shared] == [QUESTION] * env.rag.MAX_EXPANSIONS
    assert result.usage.search_calls == len(backend.calls)


# Retrieval agent decisions ----------------------------------------------------


def test_agent_rewrites_the_query_when_evidence_is_partial(monkeypatch):
    def results(query, options):
        if query == "정보보호 성과지표":
            return [hit("d1-0009", 0.8, ordinal=9, text="성과지표: 30%")]
        return [hit("d1-0001", 0.5, text="정보보호 계획 개요")]

    backend = FakeBackend(results)
    fake = FakeLLM(
        simplePlan(),
        [
            RetrievalReview(
                status="partial",
                labels=["S1"],
                missing="목표 수치",
                action="rewrite",
                query="정보보호 성과지표",
            ),
            answered("S2"),
        ],
        [DraftAnswer(answerable=True, answer="30%입니다 [S2].")],
    )

    result = run(monkeypatch, backend, fake)

    assert result.status == "answered"
    assert queriesOf(backend) == ["2026년 정보보호 목표", "정보보호 성과지표"]
    steps = result.sub_queries[0].steps
    assert [(s.action, s.status, s.decision) for s in steps] == [
        ("start", "partial", "rewrite"),
        ("rewrite", "answered", "done"),
    ]
    assert result.sub_queries[0].final_query == "정보보호 성과지표"


def test_near_duplicate_rewrite_becomes_a_wider_search(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.5)])
    fake = FakeLLM(
        simplePlan(),
        [
            RetrievalReview(
                status="partial",
                labels=["S1"],
                action="rewrite",
                query="2026년 정보보호 목표 수치",
            ),
            answered("S1"),
        ],
        [DraftAnswer(answerable=True, answer="답 [S1]")],
    )

    result = run(monkeypatch, backend, fake)

    assert result.sub_queries[0].steps[1].action == "widen"


def test_wider_search_shows_the_reviewer_passages_not_judged_before(monkeypatch):
    # Five rows of one table score alike; only one fits the evidence budget.
    monkeypatch.setattr(env.rag, "EVIDENCE_TOKENS", 1)
    rows = [
        hit(f"d1-000{n}", 0.99 - n / 1000, ordinal=n, text=f"항목 10.{n} 구성")
        for n in range(1, 6)
    ]
    backend = FakeBackend(lambda query, options: rows)
    fake = FakeLLM(
        simplePlan(),
        [RetrievalReview(status="missing", action="widen"), answered("S1")],
        [DraftAnswer(answerable=True, answer="답 [S1]")],
    )

    result = run(monkeypatch, backend, fake)

    first, second = (m[-1].content for m in fake.messages["RetrievalReview"])
    assert "항목 10.1 구성" in first and "항목 10.2" not in first
    assert "항목 10.2 구성" in second and "항목 10.1" not in second
    assert result.sub_queries[0].supporting == ["d1-0002"]


def test_widening_that_finds_nothing_new_ends_the_task(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.5)])
    partial = RetrievalReview(
        status="partial", labels=["S1"], missing="이름", action="widen"
    )
    fake = FakeLLM(
        simplePlan(),
        [partial, partial, partial],
        [DraftAnswer(answerable=True, answer="역할만 확인됩니다 [S1]")],
    )
    monkeypatch.setattr(env.rag, "AGENT_STEPS", 5)

    result = run(monkeypatch, backend, fake)

    item = result.sub_queries[0]
    # Level 0, then level 1 over every document: same verdict, same passage.
    assert [step.level for step in item.steps] == [0, 1]
    assert item.stop_reason == "no_progress"
    assert item.supporting == ["d1-0001"]
    assert fake.calls.count("RetrievalReview") == 2
    assert result.status == "answered"


def test_repeated_query_becomes_a_wider_search(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.5)])
    fake = FakeLLM(
        simplePlan(),
        [
            RetrievalReview(
                status="partial",
                labels=["S1"],
                action="rewrite",
                query="2026년 정보보호 목표",
            ),
            answered("S1"),
        ],
        [DraftAnswer(answerable=True, answer="답 [S1]")],
    )

    result = run(monkeypatch, backend, fake)

    widened = backend.calls[1][1]
    assert widened.neighbors == 1
    assert widened.candidate_pool == min(env.rag.CANDIDATE_POOL * 3, 500)
    assert widened.top_k == min(env.rag.TOP_K * 2, 50)
    assert result.sub_queries[0].steps[1].action == "widen"


def test_agent_narrows_to_a_listed_document_only(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.5)])
    fake = FakeLLM(
        simplePlan(),
        [
            RetrievalReview(
                status="partial", labels=["S1"], action="narrow", sources=["nope.pdf"]
            ),
            RetrievalReview(
                status="partial", labels=["S1"], action="narrow", sources=["other.pdf"]
            ),
            answered("S1"),
        ],
        [DraftAnswer(answerable=True, answer="답 [S1]")],
    )
    monkeypatch.setattr(env.rag, "AGENT_STEPS", 3)

    run(monkeypatch, backend, fake)

    # An unknown document name is not searched; the scope widens instead
    # (the query and the full question at level 1).
    assert [query for query, _ in backend.calls[1:3]] == [
        "2026년 정보보호 목표",
        QUESTION,
    ]
    assert backend.calls[1][1].sources is None
    assert backend.calls[1][1].neighbors == 1
    assert backend.calls[3][1].sources == ["other.pdf"]


def test_agent_may_stop_only_after_searching_the_whole_collection(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.5)])
    stop = RetrievalReview(status="missing", missing="해당 없음", action="stop")
    fake = FakeLLM(
        simplePlan(task(sources=["plan.pdf"])),
        [stop, stop],
        [DraftAnswer(answerable=False, answer="문서에서 확인할 수 없습니다.")],
    )

    result = run(monkeypatch, backend, fake)

    item = result.sub_queries[0]
    # The stop at the initial scope became a wider search; the second stop,
    # after the whole collection was searched, was accepted.
    assert [step.decision for step in item.steps] == ["widen", "stop"]
    assert item.stop_reason == "gave_up"
    # Passages above the relevance threshold exist, so the answer model has
    # the last word; its refusal is final because nothing is left to search.
    assert result.assessment.decision == "answer"
    assert fake.calls.count("DraftAnswer") == 1
    assert result.status == "unanswerable"


def test_only_one_rewrite_then_missing_after_a_wide_search_stops(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.5)])
    again = RetrievalReview(status="missing", action="rewrite", query="다른 표현")
    fake = FakeLLM(
        simplePlan(task(sources=["plan.pdf"])),
        [
            RetrievalReview(status="missing", action="rewrite", query="위약금 비율"),
            again,
            again,
        ],
        [DraftAnswer(answerable=False, answer="문서에서 확인할 수 없습니다.")],
    )
    monkeypatch.setattr(env.rag, "AGENT_STEPS", 5)

    result = run(monkeypatch, backend, fake)

    item = result.sub_queries[0]
    # A rewrite at the initial scope still covers the named document and the
    # whole collection; the second rewrite became a wider search, after which
    # "missing" ended the task.
    assert [(step.action, step.decision) for step in item.steps] == [
        ("start", "rewrite"),
        ("rewrite", "widen"),
        ("widen", "stop"),
    ]
    assert [options.sources for _, options in backend.calls[2:4]] == [
        ["plan.pdf"],
        None,
    ]
    assert item.stop_reason == "gave_up"
    assert result.status == "unanswerable"


def test_review_claiming_answered_without_labels_is_not_trusted(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.5)])
    fake = FakeLLM(
        simplePlan(),
        [answered(), answered("S1")],
        [DraftAnswer(answerable=True, answer="답 [S1]")],
    )

    result = run(monkeypatch, backend, fake)

    assert [step.status for step in result.sub_queries[0].steps] == [
        "partial",
        "answered",
    ]
    assert result.expansions == 1


# Partial and missing evidence ------------------------------------------------


def test_partial_evidence_answers_what_is_supported_and_names_the_gap(monkeypatch):
    def results(query, options):
        if query == "A 예산":
            return [hit("d1-0005", 0.9, ordinal=5, text="A 예산은 10억")]
        return [hit("d1-0007", 0.01, ordinal=7, text="무관")]

    backend = FakeBackend(results)
    fake = FakeLLM(
        simplePlan(task("A 예산", "A의 예산"), task("B 담당자", "B의 담당자")),
        lambda content: answered("S1"),
        [
            DraftAnswer(
                answerable=True,
                answer="A 예산은 10억입니다 [S1]. B의 담당자는 문서에서 확인되지 않습니다.",
            )
        ],
    )

    result = run(monkeypatch, backend, fake)

    assert result.status == "answered"
    assert result.assessment.complete is False
    assert result.assessment.missing == ["B의 담당자"]
    assert [s.status for s in result.sub_queries] == ["answered", "missing"]
    # The task without relevant passages was decided in code: no review call.
    assert fake.calls.count("RetrievalReview") == 1
    assert result.sub_queries[1].stop_reason == "exhausted"
    assert result.sub_queries[1].expansions == env.rag.MAX_EXPANSIONS
    prompt = fake.messages["DraftAnswer"][0][-1].content
    assert "2. B의 담당자 — 근거 구절 없음" in prompt


def test_no_evidence_after_all_scopes_is_unanswerable_without_answer_model(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.01)])
    fake = FakeLLM(simplePlan(), [], [])
    monkeypatch.setattr(env.rag, "AGENT_STEPS", 5)

    result = run(monkeypatch, backend, fake)

    assert result.status == "unanswerable"
    assert result.answer == NO_EVIDENCE_MESSAGE
    assert result.assessment.decision == "no_evidence"
    assert fake.calls == ["QueryPlan"]
    assert result.expansions == env.rag.MAX_EXPANSIONS
    # The widest scope also searches with the full standalone question.
    assert queriesOf(backend)[-1] == QUESTION


# Search failure --------------------------------------------------------------


def test_search_failure_is_reported_not_called_missing(monkeypatch):
    def results(query, options):
        raise ConnectionError("search tool down")

    backend = FakeBackend(results)
    fake = FakeLLM(simplePlan(), [], [])

    result = run(monkeypatch, backend, fake)

    assert result.status == "error"
    assert result.answer == SEARCH_FAILED_MESSAGE
    assert result.assessment.decision == "search_failed"
    assert result.sub_queries[0].status == "failed"
    assert result.sub_queries[0].stop_reason == "search_failed"
    # Retried once in the first round and given one more round.
    assert result.usage.search_failures == len(backend.calls) == 4
    assert result.usage.rounds == 2
    assert "DraftAnswer" not in fake.calls


def test_failure_of_one_task_still_answers_the_others(monkeypatch):
    def results(query, options):
        if query == "B 담당자":
            raise TimeoutError()
        return [hit("d1-0005", 0.9, ordinal=5, text="A 예산은 10억")]

    backend = FakeBackend(results)
    fake = FakeLLM(
        simplePlan(task("A 예산", "A의 예산"), task("B 담당자", "B의 담당자")),
        lambda content: answered("S1"),
        [DraftAnswer(answerable=True, answer="A 예산은 10억입니다 [S1].")],
    )

    result = run(monkeypatch, backend, fake)

    assert result.status == "answered"
    assert [s.status for s in result.sub_queries] == ["answered", "failed"]
    assert result.assessment.failed == [1]
    assert result.assessment.missing == ["B의 담당자"]


def test_a_failed_search_is_retried(monkeypatch):
    attempts = []

    def results(query, options):
        attempts.append(query)

        if len(attempts) == 1:
            raise ConnectionError("blip")

        return [hit("d1-0001", 0.9)]

    backend = FakeBackend(results)
    fake = FakeLLM(
        simplePlan(), [answered("S1")], [DraftAnswer(answerable=True, answer="답 [S1]")]
    )

    result = run(monkeypatch, backend, fake)

    assert result.status == "answered"
    assert [s.action for s in result.sub_queries[0].steps] == ["start", "retry"]
    assert result.usage.search_failures == 1


# Selective re-runs and limits ------------------------------------------------


def test_only_tasks_short_of_evidence_are_rerun(monkeypatch):
    def results(query, options):
        if query == "A 예산":
            return [hit("d1-0005", 0.9, ordinal=5, text="A 예산은 10억")]
        if options.neighbors:
            return [hit("d1-0008", 0.9, ordinal=8, text="B 담당자는 김OO")]
        return [hit("d1-0002", 0.5, ordinal=2, text="B 사업 개요")]

    def review(content):
        if "A 예산" in content:
            return answered("S1")
        if "B 담당자는" in content:
            return answered("S2")
        return RetrievalReview(
            status="partial", labels=["S1"], missing="담당자", action="widen"
        )

    backend = FakeBackend(results)
    fake = FakeLLM(
        simplePlan(task("A 예산", "A의 예산"), task("B 담당자", "B의 담당자")),
        review,
        [DraftAnswer(answerable=True, answer="A는 10억 [S3], B는 김OO [S2].")],
    )
    monkeypatch.setattr(env.rag, "AGENT_STEPS", 1)

    result = run(monkeypatch, backend, fake)

    assert result.status == "answered"
    assert result.usage.rounds == 2
    # Round 2 searched only for task B.
    assert queriesOf(backend) == ["A 예산", "B 담당자", "B 담당자", QUESTION]
    assert [s.rounds for s in result.sub_queries] == [1, 2]
    assert result.sub_queries[1].steps[1].round == 2
    review2 = fake.messages["RetrievalReview"][-1][-1].content
    assert "Still missing: 담당자" in review2
    # Where the other task found its evidence is passed on as a hint.
    assert "plan.pdf" in review2.split("other parts of the question were answered:")[1]


def test_search_call_limit_is_enforced(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.01)])
    fake = FakeLLM(simplePlan(task("A", "A"), task("B", "B"), task("C", "C")))
    monkeypatch.setattr(env.rag, "MAX_SEARCH_CALLS", 4)
    monkeypatch.setattr(env.rag, "AGENT_STEPS", 5)

    result = run(monkeypatch, backend, fake)

    assert len(backend.calls) == result.usage.search_calls == 4
    assert "budget" in {s.stop_reason for s in result.sub_queries}
    assert result.status == "unanswerable"


def test_time_budget_stops_new_searches(monkeypatch):
    class SlowBackend(FakeBackend):
        async def search(self, query, options):
            await asyncio.sleep(0.3)
            return await super().search(query, options)

    backend = SlowBackend(lambda query, options: [hit("d1-0001", 0.5)])
    fake = FakeLLM(
        simplePlan(),
        [RetrievalReview(status="partial", labels=["S1"], action="widen")],
        [DraftAnswer(answerable=True, answer="일부만 확인됩니다 [S1].")],
    )
    # Runs out during the first search.
    monkeypatch.setattr(env.rag, "TIME_BUDGET", 0.2)

    result = run(monkeypatch, backend, fake)

    # The first search ran; the widening the agent asked for did not.
    assert len(backend.calls) == 1
    assert result.sub_queries[0].stop_reason == "budget"
    assert result.status == "answered"
    assert result.assessment.complete is False


# Answer step ---------------------------------------------------------------


def test_refusal_after_accepted_evidence_reruns_the_task(monkeypatch):
    def results(query, options):
        if options.neighbors:
            return [hit("d1-0007", 0.9, ordinal=7, text="회의에서 30일로 확정했다.")]
        return [hit("d1-0001", 0.9)]

    backend = FakeBackend(results)
    fake = FakeLLM(
        simplePlan(task(sources=["plan.pdf"])),
        [answered("S1"), answered("S2")],
        [
            DraftAnswer(answerable=False, answer="회의 내용은 근거에 없습니다."),
            DraftAnswer(answerable=True, answer="30일로 확정했습니다 [S2]."),
        ],
    )

    result = run(monkeypatch, backend, fake)

    assert result.status == "answered"
    assert result.usage.rounds == 2
    assert backend.calls[2][1].neighbors == 1
    assert [c.chunk_id for c in result.citations] == ["d1-0007"]
    review2 = fake.messages["RetrievalReview"][1][-1].content
    assert "could not answer" in review2


def test_refusal_at_the_widest_scope_is_final(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.9)])
    drafts = [
        DraftAnswer(answerable=False, answer="확인할 수 없습니다.")
        for _ in range(env.rag.MAX_ROUNDS)
    ]
    fake = FakeLLM(simplePlan(), lambda content: answered("S1"), drafts)

    result = run(monkeypatch, backend, fake)

    assert result.status == "unanswerable"
    assert result.usage.rounds <= env.rag.MAX_ROUNDS
    assert fake.calls.count("DraftAnswer") == result.usage.rounds


def test_unknown_citation_withholds_the_whole_answer(monkeypatch):
    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.9)])
    drafts = [
        DraftAnswer(
            answerable=True, answer=f"목표는 30%입니다 [S1]. 기간은 3년 [S{n}]."
        )
        for n in range(7, 7 + env.rag.CITATION_RETRIES + 1)
    ]
    fake = FakeLLM(simplePlan(), [answered("S1")], drafts)

    result = run(monkeypatch, backend, fake)

    assert result.status == "rejected"
    assert result.answer == REJECTED_MESSAGE
    assert result.withheld_answer is not None
    assert result.citations == []
    assert result.verification.reason == "unknown_citation"
    assert result.verification.attempts == env.rag.CITATION_RETRIES + 1
    assert result.usage.llm_by_step["answer"] == env.rag.CITATION_RETRIES + 1


def test_answer_is_regenerated_after_failed_verification(monkeypatch):
    if env.rag.CITATION_RETRIES < 1:
        pytest.skip("citation retries disabled")

    backend = FakeBackend(lambda query, options: [hit("d1-0001", 0.9)])
    fake = FakeLLM(
        simplePlan(),
        [answered("S1")],
        [
            DraftAnswer(answerable=True, answer="목표는 30%입니다."),
            DraftAnswer(answerable=True, answer="목표는 30%입니다 [S1]."),
        ],
    )

    result = run(monkeypatch, backend, fake)

    assert result.status == "answered"
    assert result.verification.attempts == 2
