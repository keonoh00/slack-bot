from evals.schema import EvalItem, GoldEvidence
from evals.scoring import (
    aggregate,
    compact,
    compareToBaseline,
    containsText,
    goldRecall,
    keyFactRecall,
    scoreItem,
    stratifiedSample,
)

QUOTE = "2026년 정보보호 예산은 1,200억 원이다"


def answerable(itemId: str = "q1", **overrides) -> EvalItem:
    data = {
        "id": itemId,
        "type": "numeric",
        "question": "2026년 정보보호 예산은?",
        "answerable": True,
        "answer": "1,200억 원",
        "key_facts": ["1,200억"],
        "evidence": [GoldEvidence(source="plan.pdf", quote=QUOTE)],
        "source": "plan.pdf",
    }
    return EvalItem(**(data | overrides))


def unanswerable(itemId: str = "u1") -> EvalItem:
    return EvalItem(
        id=itemId,
        type="unanswerable",
        question="2030년 예산은?",
        answerable=False,
        source="plan.pdf",
    )


def response(
    status: str, answer: str = "", cited: bool = True, text: str = QUOTE
) -> dict:
    return {
        "status": status,
        "answer": answer,
        "citations": [{"label": "S1"}] if cited else [],
        "evidence": [{"label": "S1", "source": "plan.pdf", "text": f"표 3. {text}."}],
        "timings": {"total": 2.5},
    }


def test_compact_ignores_spacing_and_thousands_separators():
    assert compact("1,200 억 원") == compact("1200억원")
    assert containsText("예산은 1200억 원이다", "1,200억")
    assert not containsText("15.3%", "153")
    assert not containsText("anything", "")


def test_contains_text_ignores_html_table_markup():
    cell = "<tr><td>지상 측</td><td>Intel Core<br/>RAM 32 GB</td><td>ECDH &amp; ECDSA</td></tr>"

    assert containsText(cell, "지상 측 | Intel Core RAM 32 GB")
    assert containsText(cell, "ECDH & ECDSA")


def test_key_fact_recall():
    assert keyFactRecall("예산은 1200억 원입니다", ["1,200억", "2026년"]) == 0.5
    assert keyFactRecall("무엇이든", []) is None


def test_gold_recall_matches_quote_and_source():
    gold = [GoldEvidence(source="plan.pdf", quote=QUOTE)]

    assert goldRecall([{"source": "plan.pdf", "text": f"앞 {QUOTE}. 뒤"}], gold) == 1.0
    assert goldRecall([{"source": "other.pdf", "text": QUOTE}], gold) == 0.0


def test_correct_answer_with_matching_citation():
    score = scoreItem(
        answerable(), response("answered", "예산은 1,200억 원입니다 [S1]."), "correct"
    )

    assert score.correct == 1.0
    assert score.key_fact_recall == 1.0
    assert score.retrieval_recall == 1.0
    assert score.citation_hit is True
    assert score.latency == 2.5


def test_citation_to_unrelated_chunk_is_a_miss():
    score = scoreItem(
        answerable(),
        response("answered", "1,200억 [S1]", text="다른 내용"),
        "partial",
    )

    assert score.correct == 0.5
    assert score.citation_hit is False
    assert score.retrieval_recall == 0.0


def test_refusal_of_answerable_question_scores_zero():
    score = scoreItem(answerable(), response("unanswerable", "확인할 수 없습니다"))

    assert score.refused
    assert score.correct == 0.0
    assert score.verdict == "refused"
    assert score.key_fact_recall == 0.0


def test_withheld_answer_counts_as_refusal():
    assert scoreItem(unanswerable(), response("rejected")).refused
    assert scoreItem(answerable(), response("rejected")).correct == 0.0


def test_missing_verdict_is_left_out():
    score = scoreItem(answerable(), response("answered", "1,200억 [S1]"))

    assert score.correct is None


def test_aggregate():
    scores = [
        scoreItem(answerable("a1"), response("answered", "1,200억 [S1]"), "correct"),
        scoreItem(answerable("a2"), response("unanswerable")),
        scoreItem(unanswerable("u1"), response("unanswerable")),
        scoreItem(unanswerable("u2"), response("answered", "2030년 예산은 1조 [S1]")),
    ]

    metrics = aggregate(scores)

    assert metrics["items"] == 4
    assert metrics["answer_accuracy"] == 0.5
    assert metrics["unanswerable_accuracy"] == 0.5
    assert metrics["hallucination_rate"] == 0.5
    assert metrics["false_refusal_rate"] == 0.5
    assert metrics["overall"] == 0.5
    assert metrics["citation_hit_rate"] == 1.0
    assert metrics["unjudged"] == 0
    assert metrics["latency_p50"] == 2.5


def test_compound_citation_and_usage_metrics():
    def withUsage(result: dict, attempts: int, llmCalls: int, searches: int) -> dict:
        return result | {
            "verification": {"attempts": attempts},
            "usage": {"llm_calls": llmCalls, "search_calls": searches},
        }

    compound = answerable("c1", type="compound")
    partial = answerable("p1", type="partial")
    scores = [
        scoreItem(
            compound,
            withUsage(response("answered", "1,200억 [S1]"), 1, 4, 3),
            "correct",
        ),
        scoreItem(
            answerable("c2", type="multi_hop"),
            withUsage(response("answered", "1,200억 [S1]"), 2, 5, 4),
            "partial",
        ),
        scoreItem(partial, withUsage(response("rejected", cited=False), 2, 5, 2)),
        scoreItem(unanswerable("u1"), withUsage(response("unanswerable"), 0, 1, 6)),
    ]

    metrics = aggregate(scores)

    assert metrics["compound_resolution_rate"] == 0.5
    # The withheld partial question was refused, which is not correct handling.
    assert metrics["partial_handling_rate"] == 0.0
    # Three items drafted an answer; two needed a regeneration or were withheld.
    assert metrics["citation_error_rate"] == round(2 / 3, 4)
    assert metrics["evidence_complete_rate"] == 1.0
    assert metrics["llm_calls_mean"] == 3.75
    assert metrics["search_calls_mean"] == 3.75
    assert metrics["llm_calls_max"] == 5


def test_metrics_without_usage_are_left_out():
    metrics = aggregate(
        [scoreItem(answerable(), response("answered", "1,200억 [S1]"), "correct")]
    )

    assert metrics["llm_calls_mean"] is None
    assert metrics["citation_error_rate"] is None


def test_regression_gate():
    baseline = {"answer_accuracy": 0.80, "hallucination_rate": 0.10, "overall": 0.8}

    assert (
        compareToBaseline(
            {"answer_accuracy": 0.79, "hallucination_rate": 0.11, "overall": 0.8},
            baseline,
        )
        == []
    )

    failures = compareToBaseline(
        {"answer_accuracy": 0.75, "hallucination_rate": 0.20, "overall": 0.8}, baseline
    )

    assert [failure.split(":")[0] for failure in failures] == [
        "answer_accuracy",
        "hallucination_rate",
    ]


def test_stratified_sample_is_deterministic_and_proportional():
    items = [answerable(f"a{i:02d}") for i in range(80)] + [
        unanswerable(f"u{i:02d}") for i in range(20)
    ]

    first = stratifiedSample(items, 10, seed=1)

    assert [item.id for item in first] == [
        item.id for item in stratifiedSample(items, 10, seed=1)
    ]
    assert len(first) == 10
    assert sum(not item.answerable for item in first) == 2
    assert stratifiedSample(items, 500) == items
