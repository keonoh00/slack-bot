from app.agent.citations import (
    extractLabels,
    numberCitations,
    renderCitations,
    renderSources,
    verifyCitations,
)
from app.agent.result import Citation


def citation(label: str, source: str = "plan.pdf", location: str = "3쪽") -> Citation:
    return Citation(
        label=label, chunk_id=f"doc-{label}", source=source, location=location
    )


def test_extract_labels_handles_grouped_and_alternate_brackets():
    text = "가 [S1]. 나 [S2][S1]. 다 (S3, S4). 라 【S5】 마 [S6、S7]"

    assert extractLabels(text) == ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]


def test_text_without_brackets_is_not_a_citation():
    assert extractLabels("S1 문서에 따르면") == []


def test_valid_citations_pass():
    result = verifyCitations("목표는 30%입니다 [S1][S2].", {"S1", "S2"}, True)

    assert result.ok
    assert result.reason == "ok"
    assert result.cited == ["S1", "S2"]


def test_any_unknown_label_fails_the_whole_answer():
    result = verifyCitations("가 [S1]. 나 [S9].", {"S1", "S2"}, True)

    assert not result.ok
    assert result.reason == "unknown_citation"
    assert result.unknown == ["S9"]


def test_answer_without_citations_fails():
    result = verifyCitations("목표는 30%입니다.", {"S1"}, True)

    assert not result.ok
    assert result.reason == "no_citation"


def test_unanswerable_reply_needs_no_citation():
    assert verifyCitations("문서에서 확인할 수 없습니다.", {"S1"}, False).ok


def test_unanswerable_reply_with_unknown_citation_fails():
    assert not verifyCitations("확인할 수 없습니다 [S4].", {"S1"}, False).ok


def test_citations_are_numbered_in_order_of_use():
    citations = [citation("S1"), citation("S2"), citation("S3")]
    used = numberCitations("가 [S3]. 나 [S1][S3].", citations)

    assert [c.label for c in used] == ["S3", "S1"]
    assert renderCitations("가 [S3]. 나 [S1][S3].", used) == "가 [1]. 나 [2][1]."


def test_grouped_citations_render_as_separate_numbers():
    used = [citation("S1"), citation("S3")]

    assert renderCitations("가 [S1, S3].", used) == "가 [1][2]."


def test_sources_list():
    used = [
        citation("S2", "plan.pdf", "3–4쪽"),
        citation("S1", "회의.m4a", "01:05–02:00"),
    ]

    assert (
        renderSources(used)
        == "*출처*\n[1] plan.pdf · 3–4쪽\n[2] 회의.m4a · 01:05–02:00"
    )
    assert renderSources([]) == ""
