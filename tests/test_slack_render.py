from app.agent.format.slack import renderAnswer
from app.agent.result import REJECTED_MESSAGE, AnswerResult, Citation, Verification


def result(
    status: str, answer: str, citations: list[Citation] | None = None
) -> AnswerResult:
    return AnswerResult(
        status=status,
        answerable=status == "answered",
        answer=answer,
        citations=citations or [],
        verification=Verification(ok=status != "rejected", reason="ok"),
        question="질문",
    )


def test_answer_gets_numbered_citations_and_sources():
    citations = [
        Citation(label="S2", chunk_id="d-0002", source="plan.pdf", location="3쪽"),
        Citation(
            label="S1",
            chunk_id="d-0001",
            source="plan.pdf",
            location="1쪽",
            section="1. 개요",
        ),
    ]
    text = renderAnswer(
        result("answered", "목표는 30%입니다 [S2]. 기간은 3년입니다 [S1].", citations)
    )

    assert text == (
        "목표는 30%입니다 [1]. 기간은 3년입니다 [2].\n\n"
        "*출처*\n[1] plan.pdf · 3쪽\n[2] plan.pdf · 1쪽 · 1. 개요"
    )


def test_formatted_body_is_rendered_instead_of_raw_answer():
    citations = [
        Citation(label="S1", chunk_id="d-0001", source="a.pdf", location="2쪽")
    ]
    text = renderAnswer(
        result("answered", "원문 [S1]", citations), body="- 정리된 답 [S1]"
    )

    assert text.startswith("- 정리된 답 [1]")


def test_withheld_answer_is_shown_as_is():
    assert renderAnswer(result("rejected", REJECTED_MESSAGE)) == REJECTED_MESSAGE
