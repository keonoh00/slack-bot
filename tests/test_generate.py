import random

from evals.generate import composeItems, joinQuestions
from evals.schema import EvalItem, GoldEvidence


def item(itemId: str, kind: str, source: str, answerable: bool = True) -> EvalItem:
    return EvalItem(
        id=itemId,
        type=kind,
        question=f"{itemId} 질문",
        answerable=answerable,
        answer=f"{itemId} 답" if answerable else None,
        key_facts=[f"{itemId}-사실"] if answerable else [],
        evidence=[GoldEvidence(source=source, quote=f"{itemId} 인용")]
        if answerable
        else [],
        source=source,
    )


EXISTING = [
    item("a", "single", "a.pdf"),
    item("b", "numeric", "b.pdf"),
    item("c", "single", "a.pdf"),
    item("u", "unanswerable", "a.pdf", answerable=False),
]


def test_join_questions():
    assert joinQuestions("A는?", "B는?") == "A는? 그리고 B는?"
    assert joinQuestions("A를 알려줘", "B는?") == "A를 알려줘? 그리고 B는?"


def test_compound_items_need_both_answers():
    items = composeItems(EXISTING, {"compound": 2}, random.Random(0))

    assert len(items) == 2

    for composed in items:
        first, second = (
            next(i for i in EXISTING if i.id == part)
            for part in composed.meta["composed_from"]
        )
        # Two different documents where possible.
        assert first.source != second.source
        assert composed.type == "compound"
        assert composed.answerable
        assert composed.key_facts == first.key_facts + second.key_facts
        assert len(composed.evidence) == 2
        assert composed.question == joinQuestions(first.question, second.question)


def test_partial_items_keep_only_the_answerable_part_as_gold():
    items = composeItems(EXISTING, {"partial": 3}, random.Random(1))

    assert items

    for composed in items:
        parts = [
            next(i for i in EXISTING if i.id == part)
            for part in composed.meta["composed_from"]
        ]
        answerable = [part for part in parts if part.answerable]

        assert composed.type == "partial"
        assert len(answerable) == 1
        assert composed.key_facts == answerable[0].key_facts
        assert composed.evidence == answerable[0].evidence
        assert "문서에서 확인할 수 없다" in composed.answer


def test_composing_again_does_not_repeat_pairs():
    first = composeItems(EXISTING, {"partial": 3}, random.Random(1))
    again = composeItems(EXISTING + first, {"partial": 3}, random.Random(1))

    pairs = {tuple(i.meta["composed_from"]) for i in first + again}
    assert len(pairs) == len(first) + len(again)
    assert {i.id for i in again}.isdisjoint({i.id for i in first})
