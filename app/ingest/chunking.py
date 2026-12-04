"""Chunking for documents without page layout (HWP, text, transcripts)."""

import re
from dataclasses import dataclass, field

MAX_CHARS = 1000

_SENTENCE_END = re.compile(r"(?<=[.!?。])\s+")
_HEADING = re.compile(
    r"^(?:"
    r"[IVXⅠ-Ⅻ]+\s*[.)]"  # Ⅰ. / IV.
    r"|제\s*\d+\s*[장절관조]"  # 제1장, 제3조
    r"|\d+(?:\.\d+)*\s*[.)]?(?=\s)"  # 1. / 1.2 / 3)
    r"|[가-하]\s*[.)]"  # 가. / 나)
    r"|[□■◆◇○●▶▷]"  # bullet headings common in Korean reports
    r")\s*\S"
)


@dataclass
class DocChunk:
    text: str
    section: str = ""
    page_start: int | None = None
    page_end: int | None = None
    time_start: float | None = None
    time_end: float | None = None
    types: list[str] = field(default_factory=list)


def isHeading(paragraph: str) -> bool:
    paragraph = paragraph.strip()

    return (
        0 < len(paragraph) <= 40
        and "|" not in paragraph
        and not paragraph.endswith(("다.", "요.", "함.", "음."))
        and bool(_HEADING.match(paragraph))
    )


def splitLong(text: str, maxChars: int = MAX_CHARS) -> list[str]:
    """Split text longer than maxChars at sentence ends, then hard-wrap."""
    if len(text) <= maxChars:
        return [text]

    pieces: list[str] = []
    current = ""

    for sentence in _SENTENCE_END.split(text):
        while len(sentence) > maxChars:
            if current:
                pieces.append(current)
                current = ""

            pieces.append(sentence[:maxChars])
            sentence = sentence[maxChars:]

        if current and len(current) + 1 + len(sentence) > maxChars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}" if current else sentence

    if current:
        pieces.append(current)

    return pieces


def chunkParagraphs(paragraphs: list[str], maxChars: int = MAX_CHARS) -> list[DocChunk]:
    """Pack paragraphs into chunks of at most maxChars.

    Short heading-like paragraphs start a new chunk (once the current chunk
    has some content) and become the section of the chunks that follow.
    """
    chunks: list[DocChunk] = []
    current: list[str] = []
    size = 0
    section = ""
    chunkSection = ""

    def flush() -> None:
        nonlocal current, size

        if current:
            chunks.append(DocChunk(text="\n".join(current), section=chunkSection))

        current = []
        size = 0

    for paragraph in paragraphs:
        paragraph = paragraph.strip()

        if not paragraph:
            continue

        if isHeading(paragraph):
            if size >= maxChars * 0.3:
                flush()

            section = paragraph

            if not current:
                chunkSection = section

        for piece in splitLong(paragraph, maxChars):
            if current and size + 1 + len(piece) > maxChars:
                flush()

            if not current:
                chunkSection = section

            current.append(piece)
            size += len(piece) + 1

    flush()

    return chunks
