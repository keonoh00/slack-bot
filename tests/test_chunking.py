from app.ingest.chunking import chunkParagraphs, isHeading, splitLong
from app.ingest.loaders import groupSegments


def test_heading_detection():
    assert isHeading("1. 개요")
    assert isHeading("Ⅱ. 추진 계획")
    assert isHeading("가. 목적")
    assert isHeading("제3조 정의")
    assert isHeading("□ 추진 배경")
    assert not isHeading("2026년 목표는 30%이다.")
    assert not isHeading("이 계획은 정보보호 수준을 높이기 위한 것이다.")
    assert not isHeading("구분 | 2026년")


def test_long_text_splits_at_sentence_ends():
    sentence = "가" * 399 + "."
    pieces = splitLong(" ".join([sentence] * 3), maxChars=1000)

    assert len(pieces) == 2
    assert all(len(piece) <= 1000 for piece in pieces)
    assert "".join(pieces).replace(" ", "") == sentence * 3


def test_text_without_sentence_ends_is_hard_wrapped():
    pieces = splitLong("가" * 2500, maxChars=1000)

    assert [len(piece) for piece in pieces] == [1000, 1000, 500]


def test_chunks_follow_headings_and_size():
    chunks = chunkParagraphs(["1. 개요", "내용 A", "2. 계획", "내용 B"], maxChars=20)

    assert [(c.section, c.text) for c in chunks] == [
        ("1. 개요", "1. 개요\n내용 A"),
        ("2. 계획", "2. 계획\n내용 B"),
    ]


def test_chunks_never_exceed_max_chars():
    paragraphs = [f"문단 {i} " + "내용" * 40 for i in range(30)]
    chunks = chunkParagraphs(paragraphs, maxChars=300)

    assert chunks
    assert all(len(chunk.text) <= 300 for chunk in chunks)


def test_transcript_segments_grouped_with_time_range():
    segments = [(0.0, 4.0, "가" * 300), (4.0, 9.5, "나" * 300), (9.5, 12.0, "다" * 300)]

    chunks = groupSegments(segments, maxChars=700)

    assert [(c.time_start, c.time_end) for c in chunks] == [(0.0, 9.5), (9.5, 12.0)]
    assert chunks[0].text == "가" * 300 + " " + "나" * 300
