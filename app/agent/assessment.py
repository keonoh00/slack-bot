"""Evidence assessment: can the whole question be answered? (code, no model)

Runs after every retrieval agent of a round has reported:

- complete     every task found evidence that answers it -> answer
- rerun        tasks still short of evidence that have something left to
               try (they stopped at the per-round step limit, or their
               search tool failed in the first round) are sent back to their
               agents, and only those; finished tasks keep their evidence
- answer       some tasks have evidence, or passages above the relevance
               threshold, and nothing is left to try: the answer covers what
               is supported and names what is missing
- no_evidence  no passage passed the relevance threshold: the fixed
               no-evidence reply, without asking the answer model
- search_failed nothing found and searches failed: say so instead of
               claiming the documents lack the answer

The answer step can send tasks back as well (see answering.py): when the
evidence the agents accepted turns out not to answer the question.
"""

from collections.abc import Mapping

from app.agent.result import Assessment
from app.agent.state import NextSearch, TaskRecord
from app.config.env import env


def requirementOf(record: TaskRecord) -> str:
    return record.task.purpose or record.task.query


def rerunAction(record: TaskRecord) -> NextSearch | None:
    """The search a re-run of a task short of evidence would start with."""
    if record.stop_reason == "step_limit" and record.next is not None:
        return record.next

    # A failing search tool gets one more round, not one per round.
    if record.stop_reason == "search_failed" and record.rounds < 2:
        return NextSearch(action="retry")

    return None


def assessEvidence(
    records: Mapping[int, TaskRecord],
    round: int,
    maxRounds: int,
    outOfBudget: bool,
    minScore: float | None = None,
) -> tuple[Assessment, dict[int, NextSearch]]:
    if minScore is None:
        minScore = env.rag.MIN_RERANK_SCORE

    ordered = sorted(records.items())
    answered = [index for index, record in ordered if record.status == "answered"]
    failed = [index for index, record in ordered if record.status == "failed"]
    short = [
        index
        for index, record in ordered
        if record.status not in ("answered", "failed")
    ]

    reruns: dict[int, NextSearch] = {}

    if round < maxRounds and not outOfBudget:
        for index in short + failed:
            if (action := rerunAction(records[index])) is not None:
                reruns[index] = action

    # The answer model is skipped only when no passage passed the relevance
    # threshold. An agent's "missing" alone is not enough: in evaluation a
    # strict review would otherwise have refused questions the passages
    # answered; the answer model still sees which requirements lack support.
    hasEvidence = any(
        record.status in ("answered", "partial")
        or any(hit.score >= minScore for hit in record.hits)
        for _, record in ordered
    )

    if reruns:
        decision = "rerun"
    elif hasEvidence:
        decision = "answer"
    elif failed:
        decision = "search_failed"
    else:
        decision = "no_evidence"

    assessment = Assessment(
        round=round,
        complete=not short and not failed,
        answered=answered,
        short=short,
        failed=failed,
        rerun=sorted(reruns),
        missing=[requirementOf(records[index]) for index in short + failed],
        decision=decision,
    )

    return assessment, reruns


def hintSources(records: Mapping[int, TaskRecord], exclude: int) -> list[str]:
    """Documents holding the supporting evidence of the other tasks."""
    names: list[str] = []

    for index, record in sorted(records.items()):
        if index == exclude:
            continue

        supporting = set(record.supporting)
        names += [hit.source for hit in record.hits if hit.chunk_id in supporting]

    return list(dict.fromkeys(names))
