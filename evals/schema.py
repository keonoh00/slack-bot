"""Evaluation dataset format (one JSON object per line in a .jsonl file)."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

QuestionType = Literal["single", "numeric", "multi_hop", "unanswerable"]


class GoldEvidence(BaseModel):
    source: str
    # Verbatim span from the source chunk that supports the answer. Retrieved
    # chunks are matched by this text, so matching survives re-chunking.
    quote: str
    chunk_id: str | None = None
    page_start: int | None = None
    page_end: int | None = None


class EvalItem(BaseModel):
    id: str
    type: QuestionType
    question: str
    answerable: bool
    # Reference answer (None for unanswerable questions).
    answer: str | None = None
    # Short facts (numbers, names, dates) a correct answer must contain.
    key_facts: list[str] = Field(default_factory=list)
    evidence: list[GoldEvidence] = Field(default_factory=list)
    # Main document the question was written from.
    source: str | None = None
    # Set to true once a person has checked the item.
    reviewed: bool = False
    meta: dict = Field(default_factory=dict)


def loadDataset(path: Path) -> list[EvalItem]:
    items = []

    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                items.append(EvalItem.model_validate_json(line))
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error

    ids = [item.id for item in items]

    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate item ids")

    return items


def appendItems(path: Path, items: list[EvalItem]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as file:
        for item in items:
            file.write(item.model_dump_json() + "\n")
