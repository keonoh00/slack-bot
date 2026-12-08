"""Answer agent: writes the answer from the evidence the retrieval agents found.

The evidence of all tasks is merged into one labeled set (duplicates once,
chunks an agent found supporting first). The model gets the question, the
requirements with the labels of the passages found for each and the
passages, and answers with
[S#] citations. Citation checks stay in code (app/agent/citations.py): every
cited label must be a retrieved passage and a document answer must cite one;
otherwise the answer is regenerated, and if it still fails the whole answer
is withheld.

If the model cannot answer from evidence the agents accepted, the tasks that
can still search further are sent back to their agents with that feedback
(while rounds and budget remain) instead of refusing.
"""

import json
import logging
from collections.abc import Mapping

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from app.agent.assessment import requirementOf
from app.agent.citations import numberCitations, verifyCitations
from app.agent.evidence import Evidence, formatEvidence, selectEvidence
from app.agent.prompts import ANSWER_PROMPT, CITATION_RETRY_PROMPT
from app.agent.result import (
    Assessment,
    SubQueryStatus,
    Verification,
    citationFromEvidence,
    evidenceRef,
)
from app.agent.retrieval import canSearchMore
from app.agent.state import NextSearch, QueryPlan, RunContext, TaskRecord
from app.config.env import env

logger = logging.getLogger(__name__)

ANSWER_TOKENS = 4096
NOT_FOUND = "근거 구절 없음"
FEEDBACK_CHARS = 300


class DraftAnswer(BaseModel):
    answerable: bool
    answer: str


def collectEvidence(records: Mapping[int, TaskRecord]) -> list[Evidence]:
    return selectEvidence(
        {index: record.hits for index, record in records.items()},
        env.rag.MIN_RERANK_SCORE,
        env.rag.EVIDENCE_TOKENS,
        preferred={chunk for record in records.values() for chunk in record.supporting},
    )


def requirementLines(
    records: Mapping[int, TaskRecord], evidence: list[Evidence]
) -> str:
    """Requirements with the labels of the passages their agent found.

    The agents' verdicts (answered or partial) and their notes on what is
    missing are left out: in evaluation they made the answer withhold facts
    the passages did state. Only a requirement with no supporting passage
    is marked, so the answer says it could not be confirmed.
    """
    labelOf = {item.hit.chunk_id: item.label for item in evidence}
    lines = []

    for number, (_, record) in enumerate(sorted(records.items()), start=1):
        labels = "".join(
            f"[{labelOf[chunk]}]" for chunk in record.supporting if chunk in labelOf
        )
        lines.append(
            f"{number}. {requirementOf(record)} " + (labels or f"— {NOT_FOUND}")
        )

    return "\n".join(lines)


def retryProblem(verification: Verification | None) -> str:
    if verification is None:
        return "the response was not valid JSON with answerable and answer."

    if verification.reason == "unknown_citation":
        return f"it cites labels that are not in the evidence: {', '.join(verification.unknown)}."

    return "it states facts but cites no evidence label."


async def writeAnswer(
    run: RunContext,
    question: str,
    queryPlan: QueryPlan,
    history: list[BaseMessage],
    records: Mapping[int, TaskRecord],
    evidence: list[Evidence],
) -> tuple[DraftAnswer | None, Verification | None, int]:
    labels = [item.label for item in evidence]
    standalone = queryPlan.standalone_question

    if standalone != question:
        standalone += f"\n(원래 질문: {question})"

    prompt = f"질문: {standalone}\n\n"

    if queryPlan.intent:
        prompt += f"질문 의도: {queryPlan.intent}\n\n"

    prompt += (
        f"요구사항별 검색 결과:\n{requirementLines(records, evidence)}\n\n"
        f"근거:\n{formatEvidence(evidence)}"
    )
    messages: list[BaseMessage] = [
        SystemMessage(content=ANSWER_PROMPT),
        *history,
        HumanMessage(content=prompt),
    ]

    draft: DraftAnswer | None = None
    verification: Verification | None = None
    attempts = 0

    while attempts <= env.rag.CITATION_RETRIES:
        attempts += 1
        draft = await run.askJson("answer", DraftAnswer, messages, ANSWER_TOKENS)

        if draft is not None:
            verification = verifyCitations(draft.answer, labels, draft.answerable)
            verification.attempts = attempts

            if verification.ok:
                break

            logger.warning("Citation verification failed: %s", verification)
            messages.append(
                AIMessage(content=json.dumps(draft.model_dump(), ensure_ascii=False))
            )
        else:
            verification = None

        messages.append(
            HumanMessage(
                content=CITATION_RETRY_PROMPT.format(
                    problem=retryProblem(verification),
                    labels=", ".join(labels),
                )
            )
        )

    return draft, verification, attempts


def refusalReruns(
    records: Mapping[int, TaskRecord], question: str
) -> dict[int, NextSearch]:
    """Tasks to search again when the evidence did not answer the question."""
    reruns: dict[int, NextSearch] = {}

    for index, record in sorted(records.items()):
        if record.stop_reason == "step_limit" and record.next is not None:
            action = record.next
        elif record.status in ("answered", "partial"):
            action = NextSearch(action="widen")
        else:
            continue

        if canSearchMore(record, action, question):
            reruns[index] = action

    return reruns


def refusalFeedback(draft: DraftAnswer) -> str:
    reason = " ".join(draft.answer.split())[:FEEDBACK_CHARS]
    return f"The answer step could not answer the question from the evidence found so far: {reason}"


def subQueryStatuses(records: Mapping[int, TaskRecord]) -> list[SubQueryStatus]:
    statuses = []

    for _, record in sorted(records.items()):
        statuses.append(
            SubQueryStatus(
                query=record.task.query,
                status=record.status if record.status != "pending" else "missing",
                expansions=max((step.level for step in record.steps), default=0),
                purpose=record.task.purpose,
                evidence_needed=record.task.evidence,
                sources=record.task.sources,
                final_query=record.query,
                supporting=record.supporting,
                missing=record.missing,
                rounds=record.rounds,
                stop_reason=record.stop_reason,
                steps=record.steps,
            )
        )

    return statuses


def baseResult(
    question: str,
    queryPlan: QueryPlan,
    records: Mapping[int, TaskRecord],
    evidence: list[Evidence],
    assessment: Assessment | None,
) -> dict:
    subQueries = subQueryStatuses(records)

    return {
        "question": question,
        "standalone_question": queryPlan.standalone_question,
        "intent": queryPlan.intent,
        "sub_queries": subQueries,
        "target_sources": list(
            dict.fromkeys(name for task in queryPlan.tasks for name in task.sources)
        ),
        "expansions": max((item.expansions for item in subQueries), default=0),
        "assessment": assessment,
        "evidence": [evidenceRef(item) for item in evidence],
    }


def citedAnswer(draft: DraftAnswer, evidence: list[Evidence]):
    return numberCitations(
        draft.answer, [citationFromEvidence(item) for item in evidence]
    )
