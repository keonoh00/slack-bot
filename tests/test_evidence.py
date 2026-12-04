from app.agent.evidence import coveredQueries, formatEvidence, selectEvidence, unionHits
from app.rag.types import Hit


def hit(
    chunkId: str,
    score: float,
    ordinal: int = 0,
    source: str = "plan.pdf",
    text: str = "본문",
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


def test_union_keeps_best_score_per_chunk():
    merged = unionHits([hit("a", 0.3)], [hit("a", 0.5), hit("b", 0.4)])

    assert [(h.chunk_id, h.score) for h in merged] == [("a", 0.5), ("b", 0.4)]


def test_select_merges_sub_queries_round_robin_and_dedupes():
    perQuery = {
        0: [hit("a", 0.9, ordinal=5), hit("b", 0.8, ordinal=3)],
        1: [hit("c", 0.7, ordinal=9), hit("a", 0.6, ordinal=5)],
    }

    evidence = selectEvidence(perQuery, minScore=0.05, budgetTokens=10_000)

    # Ordered by document position and labeled in that order.
    assert [e.hit.chunk_id for e in evidence] == ["b", "a", "c"]
    assert [e.label for e in evidence] == ["S1", "S2", "S3"]
    assert {e.hit.chunk_id: e.queries for e in evidence} == {
        "a": [0, 1],
        "b": [0],
        "c": [1],
    }
    assert coveredQueries(evidence) == {0, 1}


def test_hits_below_min_score_are_dropped():
    evidence = selectEvidence(
        {0: [hit("a", 0.9)], 1: [hit("b", 0.01)]}, minScore=0.05, budgetTokens=10_000
    )

    assert [e.hit.chunk_id for e in evidence] == ["a"]
    assert coveredQueries(evidence) == {0}


def test_every_sub_query_is_represented_before_budget_runs_out():
    long = "가" * 400  # about 230 tokens each with the header allowance
    perQuery = {
        0: [hit("a1", 0.9, 1, text=long), hit("a2", 0.8, 2, text=long)],
        1: [hit("b1", 0.5, 3, text=long), hit("b2", 0.4, 4, text=long)],
    }

    evidence = selectEvidence(perQuery, minScore=0.05, budgetTokens=500)

    assert {e.hit.chunk_id for e in evidence} == {"a1", "b1"}


def test_first_hit_is_kept_even_if_it_exceeds_the_budget():
    evidence = selectEvidence({0: [hit("a", 0.9, text="가" * 5000)]}, 0.05, 100)

    assert len(evidence) == 1


def test_format_evidence_shows_label_source_and_location():
    evidence = selectEvidence(
        {0: [hit("a", 0.9, ordinal=2, text="목표는 30%")]}, 0.05, 1000
    )

    assert formatEvidence(evidence) == "[S1] 문서: plan.pdf | 위치: 3쪽\n목표는 30%"
