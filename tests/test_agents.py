"""Unit tests of the deterministic parts of the agents (no graph, no model)."""

from app.agent.assessment import assessEvidence, hintSources
from app.agent.evidence import selectEvidence
from app.agent.planning import normalizePlan
from app.agent.result import AgentStep, SearchCall
from app.agent.retrieval import (
    RetrievalReview,
    interpretReview,
    nearDuplicate,
    plannedSearches,
    scopeOptions,
    taskEvidence,
)
from app.agent.state import (
    NextSearch,
    QueryPlan,
    SearchTask,
    TaskRecord,
    searchSignature,
)
from app.config.env import env
from app.rag.types import Hit

QUESTION = "전체 질문"


def hit(chunkId: str, score: float = 0.9, source: str = "a.pdf") -> Hit:
    return Hit(
        chunk_id=chunkId, doc_id="d", source=source, ordinal=0, text="본문", score=score
    )


def record(index: int = 0, **fields) -> TaskRecord:
    task = fields.pop("task", SearchTask(query="질의", purpose=f"요구사항 {index}"))
    return TaskRecord(id=index, task=task, query=task.query, **fields)


# Planning -------------------------------------------------------------------


def test_plan_is_normalized_in_code():
    raw = QueryPlan(
        standalone_question=" ",
        tasks=[
            SearchTask(query=" A ", purpose="A", sources=["a.pdf", "x.pdf", "a.pdf"]),
            SearchTask(query="A"),
            SearchTask(query=""),
            *[SearchTask(query=f"Q{n}") for n in range(10)],
        ],
    )

    plan = normalizePlan(raw, "원래 질문", ["a.pdf", "b.pdf"])

    assert plan.standalone_question == "원래 질문"
    assert plan.tasks[0] == SearchTask(query="A", purpose="A", sources=["a.pdf"])
    assert len(plan.tasks) == env.rag.MAX_SUBQUERIES
    assert [task.query for task in plan.tasks].count("A") == 1


def test_failed_plan_falls_back_to_the_question():
    plan = normalizePlan(None, "원래 질문", [])

    assert plan.needs_search
    assert [task.query for task in plan.tasks] == ["원래 질문"]


# Search scope ---------------------------------------------------------------


def test_first_search_covers_named_documents_and_the_whole_collection():
    named = record(task=SearchTask(query="질의", sources=["a.pdf"]), sources=["a.pdf"])
    _, planned, action = plannedSearches(named, QUESTION)

    assert action == "start"
    assert [options.sources for _, options in planned] == [["a.pdf"], None]


def test_widening_steps_through_the_scope_levels():
    current = record()
    levels = []

    for _ in range(env.rag.MAX_EXPANSIONS + 1):
        current, planned, _ = plannedSearches(current, QUESTION)
        levels.append((current.level, [query for query, _ in planned]))
        current = current.model_copy(
            update={
                "searched": current.searched
                + [searchSignature(query, options) for query, options in planned],
                "next": NextSearch(action="widen"),
            }
        )

    assert levels[0] == (0, ["질의"])
    # From level 1 the full question is searched as well.
    assert levels[1] == (1, ["질의", QUESTION])
    assert levels[-1] == (env.rag.MAX_EXPANSIONS, ["질의", QUESTION])

    # Nothing new is left at the widest scope.
    assert plannedSearches(current, QUESTION)[1] == []


def test_reviewer_sees_passages_it_has_not_judged_first(monkeypatch):
    # Rows of one long table score alike and only one fits the budget.
    monkeypatch.setattr(env.rag, "EVIDENCE_TOKENS", 1)
    hits = [hit(f"c{n}", 0.99 - n / 1000) for n in range(1, 6)]

    def shown(**fields) -> list[str]:
        return [
            item.hit.chunk_id for item in taskEvidence(record(0, hits=hits, **fields))
        ]

    assert shown() == ["c1"]
    # A wider search shows a passage the reviewer has not judged yet...
    assert shown(reviewed=["c1"]) == ["c2"]
    # ...but supporting passages always come first...
    assert shown(reviewed=["c1", "c2"], supporting=["c1"]) == ["c1"]
    # ...and once everything was shown, the order is by score again.
    assert shown(reviewed=[f"c{n}" for n in range(1, 6)]) == ["c1"]


def test_a_search_already_run_is_not_repeated():
    options = scopeOptions(0, None)
    current = record(
        searched=[searchSignature("질의", options)],
        next=NextSearch(action="rewrite", query="질의"),
    )

    updated, planned, action = plannedSearches(current, QUESTION)

    assert action == "widen"
    assert updated.level == 1
    assert planned[0][1].neighbors == 1


# Review checks --------------------------------------------------------------


def evidenceFor(current: TaskRecord):
    return selectEvidence({0: current.hits}, 0.05, 6000)


def test_review_labels_must_be_retrieved_passages():
    current = record(hits=[hit("c1")])
    review = RetrievalReview(status="answered", labels=["S1", "S9"], action="done")

    decision = interpretReview(review, current, evidenceFor(current), [], QUESTION)

    assert decision.status == "answered"
    assert decision.supporting == ["c1"]
    assert decision.stop == "answered"


def test_answered_without_a_known_label_is_partial():
    current = record(hits=[hit("c1")])
    review = RetrievalReview(status="answered", labels=["S9"], action="done")

    decision = interpretReview(review, current, evidenceFor(current), [], QUESTION)

    assert decision.status == "partial"
    assert decision.next is not None


def test_narrowing_to_an_unknown_document_widens_instead():
    current = record(hits=[hit("c1")])
    review = RetrievalReview(
        status="partial", labels=["S1"], action="narrow", sources=["x.pdf"]
    )

    decision = interpretReview(
        review, current, evidenceFor(current), ["a.pdf"], QUESTION
    )

    assert decision.next == NextSearch(action="widen")


def test_giving_up_needs_a_wide_search_of_every_document():
    narrow = record(hits=[hit("c1")])
    review = RetrievalReview(status="missing", action="stop")

    assert interpretReview(review, narrow, evidenceFor(narrow), [], QUESTION).next == (
        NextSearch(action="widen")
    )

    wide = narrow.model_copy(
        update={
            "steps": [
                AgentStep(
                    round=1,
                    level=1,
                    action="widen",
                    calls=[SearchCall(query="질의", top_k=12, candidate_pool=120)],
                )
            ]
        }
    )
    decision = interpretReview(review, wide, evidenceFor(wide), [], QUESTION)

    assert decision.stop == "gave_up"
    assert decision.next is None


def test_reordered_rewrite_counts_as_the_same_query():
    assert nearDuplicate("정보보호 목표 2026년", ["2026년 정보보호 목표"])
    assert nearDuplicate("2026년 정보보호 목표 수치", ["2026년 정보보호 목표"])
    assert not nearDuplicate("위약금 비율", ["계약 해지 조건"])


# Evidence assessment ----------------------------------------------------------


def test_every_task_answered_is_complete():
    records = {0: record(0, status="answered"), 1: record(1, status="answered")}

    assessment, reruns = assessEvidence(records, 1, 3, False)

    assert assessment.complete
    assert assessment.decision == "answer"
    assert reruns == {}


def test_only_tasks_with_something_left_to_try_are_rerun():
    widen = NextSearch(action="widen")
    records = {
        0: record(0, status="answered", stop_reason="answered"),
        1: record(1, status="partial", stop_reason="step_limit", next=widen),
        2: record(2, status="missing", stop_reason="gave_up", next=None),
    }

    assessment, reruns = assessEvidence(records, 1, 3, False)

    assert assessment.decision == "rerun"
    assert reruns == {1: widen}
    assert assessment.missing == ["요구사항 1", "요구사항 2"]


def test_no_rerun_in_the_last_round_or_without_budget():
    records = {
        0: record(0, status="answered"),
        1: record(
            1,
            status="partial",
            stop_reason="step_limit",
            next=NextSearch(action="widen"),
        ),
    }

    for round, outOfBudget in [(3, False), (1, True)]:
        assessment, reruns = assessEvidence(records, round, 3, outOfBudget)

        assert reruns == {}
        assert assessment.decision == "answer"
        assert not assessment.complete


def test_nothing_found_does_not_reach_the_answer_model():
    missing = {0: record(0, status="missing", stop_reason="exhausted", next=None)}
    failed = missing | {
        1: record(1, status="failed", stop_reason="search_failed", rounds=2)
    }

    assert assessEvidence(missing, 1, 3, False)[0].decision == "no_evidence"
    assert assessEvidence(failed, 2, 3, False)[0].decision == "search_failed"


def test_relevant_passages_reach_the_answer_model_without_task_evidence():
    # The agents found no supporting passage, but a retrieved passage scores
    # above the relevance threshold: the answer model decides, not code.
    weak = {
        0: record(0, status="missing", stop_reason="gave_up", hits=[hit("c1", 0.05)])
    }
    strong = {
        0: record(0, status="missing", stop_reason="gave_up", hits=[hit("c1", 0.5)])
    }

    assert assessEvidence(weak, 1, 3, False, minScore=0.1)[0].decision == "no_evidence"
    assert assessEvidence(strong, 1, 3, False, minScore=0.1)[0].decision == "answer"
    assert not assessEvidence(strong, 1, 3, False, minScore=0.1)[0].complete


def test_a_failed_search_tool_gets_one_more_round():
    first = {0: record(0, status="failed", stop_reason="search_failed", rounds=1)}
    second = {0: first[0].model_copy(update={"rounds": 2})}

    assert assessEvidence(first, 1, 3, False)[1] == {0: NextSearch(action="retry")}
    assert assessEvidence(second, 2, 3, False)[1] == {}


def test_hints_name_documents_of_other_tasks_supporting_evidence():
    records = {
        0: record(
            0,
            hits=[hit("c1", source="b.pdf"), hit("c2", source="c.pdf")],
            supporting=["c1"],
        ),
        1: record(1, hits=[hit("c3", source="d.pdf")], supporting=["c3"]),
    }

    assert hintSources(records, exclude=1) == ["b.pdf"]


def test_no_progress_after_a_wide_search_stops_but_a_rewrite_still_runs():
    wideStep = AgentStep(
        round=1,
        level=1,
        action="widen",
        calls=[SearchCall(query="질의", top_k=12, candidate_pool=120)],
    )
    current = record(
        hits=[hit("c1"), hit("c2", 0.8)],
        status="partial",
        supporting=["c1"],
        steps=[wideStep],
    )
    evidence = evidenceFor(current)
    labelOf = {item.hit.chunk_id: item.label for item in evidence}

    def decide(**review):
        fields = {"status": "partial", "labels": [labelOf["c1"]]} | review
        return interpretReview(
            RetrievalReview(**fields), current, evidence, [], QUESTION
        )

    assert decide(action="widen").stop == "no_progress"
    # A new supporting passage is progress.
    assert decide(action="widen", labels=[labelOf["c1"], labelOf["c2"]]).stop == ""
    # A rewrite is a different search.
    assert decide(action="rewrite", query="다른 표현").next == NextSearch(
        action="rewrite", query="다른 표현"
    )
