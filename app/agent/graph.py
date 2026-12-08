"""Document question-answering pipeline (LangGraph).

    plan ──► retrieval agents ──► assess ──► answer ──► END
     │       (one per task,  ▲      │          │
     │        in parallel)   │      │          │
     │                       ├──────┘          │  re-run only the tasks short
     │                       │                 │  of evidence (assess), or the
     │                       └─────────────────┘  tasks whose evidence did not
     │                                            answer the question (answer)
     └──► chat ──► END                            (no document search needed)

plan      Planning agent (app/agent/planning.py): one model call that
          rewrites the question to stand alone, states its intent and splits
          it into independent search tasks (query, purpose, needed evidence,
          named documents).
retrieval Retrieval agents (app/agent/retrieval.py): a subgraph per task,
          run in parallel with Send. Each searches through the search tool
          (MCP or in process), reviews the results and decides its next
          search (rewrite the query, widen or narrow the scope) until the
          task is answered or it hits its limits.
assess    Evidence assessment (app/agent/assessment.py), in code: is every
          requirement covered? Re-runs only the tasks still short of
          evidence; never asks the answer model when nothing was found.
answer    Answer agent (app/agent/answering.py): answers from the merged
          evidence with [S#] citations, checked in code; regenerated once,
          then withheld if a citation is still not a retrieved passage.
chat      Small talk that needs no search.

Limits per question: RAG_MAX_ROUNDS retrieval rounds, RAG_AGENT_STEPS
searches per agent per round, RAG_MAX_SEARCH_CALLS search tool calls and
RAG_TIME_BUDGET seconds before no new search starts.
"""

import logging
import re
import time
from collections.abc import Sequence
from functools import lru_cache
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.agent.answering import (
    DraftAnswer,
    baseResult,
    citedAnswer,
    collectEvidence,
    refusalFeedback,
    refusalReruns,
    writeAnswer,
)
from app.agent.assessment import assessEvidence, hintSources, requirementOf
from app.agent.planning import initialRecords, planQuestion
from app.agent.prompts import CHAT_PROMPT
from app.agent.result import (
    ERROR_MESSAGE,
    NO_EVIDENCE_MESSAGE,
    REJECTED_MESSAGE,
    SEARCH_FAILED_MESSAGE,
    AnswerResult,
    Assessment,
    Verification,
)
from app.agent.retrieval import RetrievalReview, agentInput, buildRetrievalAgent
from app.agent.state import (
    NextSearch,
    QueryPlan,
    RunContext,
    SearchTask,
    TaskRecord,
    getRun,
    mergeTasks,
)
from app.config.env import env
from app.rag.backend import openSearchBackend

__all__ = [
    "DraftAnswer",
    "QueryPlan",
    "RetrievalReview",
    "SearchTask",
    "answerQuestion",
    "buildPipeline",
]

logger = logging.getLogger(__name__)

HISTORY_MESSAGES = 6
HISTORY_CHARS = 1500
MENTION = re.compile(r"<@[A-Z0-9]+(?:\|[^>]*)?>")


class PipelineState(TypedDict, total=False):
    question: str
    history: list[BaseMessage]
    plan: QueryPlan
    tasks: Annotated[dict[int, TaskRecord], mergeTasks]
    round: int
    # Tasks to send to their agents this round, with the search each starts
    # with and why it is searched again.
    pending: dict[int, NextSearch]
    feedback: dict[int, str]
    roundStarted: float
    assessment: Assessment
    result: AnswerResult
    timings: dict[str, float]


def trimHistory(history: Sequence[BaseMessage] | None) -> list[BaseMessage]:
    trimmed = []

    for message in list(history or [])[-HISTORY_MESSAGES:]:
        content = str(message.content)

        if len(content) > HISTORY_CHARS:
            content = content[:HISTORY_CHARS] + " …"

        trimmed.append(message.model_copy(update={"content": content}))

    return trimmed


def addTiming(state: PipelineState, name: str, started: float) -> dict[str, float]:
    timings = dict(state.get("timings", {}))
    timings[name] = round(timings.get(name, 0.0) + time.perf_counter() - started, 3)
    return timings


async def plan(state: PipelineState, config: RunnableConfig) -> dict:
    started = time.perf_counter()
    run = getRun(config)
    queryPlan = await planQuestion(run, state["question"], state.get("history", []))
    records = initialRecords(queryPlan)

    return {
        "plan": queryPlan,
        "tasks": records,
        "round": 1,
        "pending": {index: NextSearch(action="start") for index in records},
        "feedback": {},
        "roundStarted": time.perf_counter(),
        "timings": addTiming(state, "plan", started),
    }


def dispatch(state: PipelineState) -> list[Send]:
    """One retrieval agent per pending task, run in parallel."""
    records = state["tasks"]
    question = state["plan"].standalone_question
    feedback = state.get("feedback", {})

    return [
        Send(
            "retrieval_agent",
            agentInput(
                records[index].model_copy(update={"next": action, "stop_reason": ""}),
                question,
                state["round"],
                feedback.get(index, ""),
                hintSources(records, index),
                [
                    requirementOf(other)
                    for otherIndex, other in sorted(records.items())
                    if otherIndex != index
                ],
            ),
        )
        for index, action in sorted(state.get("pending", {}).items())
    ]


def afterPlan(state: PipelineState):
    if not state["plan"].needs_search:
        return "chat"

    return dispatch(state)


def rerunFeedback(record: TaskRecord) -> str:
    if record.stop_reason == "search_failed":
        return "The search tool failed in the previous round; search again."

    note = f" Still missing: {record.missing}" if record.missing else ""
    return f"The previous round ended before this task was answered.{note}"


async def assess(state: PipelineState, config: RunnableConfig) -> dict:
    run = getRun(config)
    records = state["tasks"]
    round = state["round"]
    timings = addTiming(state, f"round_{round}", state["roundStarted"])
    run.usage.rounds = round

    assessment, reruns = assessEvidence(
        records, round, env.rag.MAX_ROUNDS, run.outOfBudget()
    )
    logger.info("Assessment: %s", assessment.model_dump_json())
    update: dict = {"assessment": assessment, "pending": {}, "timings": timings}

    if assessment.decision == "rerun":
        return update | {
            "pending": reruns,
            "feedback": {index: rerunFeedback(records[index]) for index in reruns},
            "round": round + 1,
            "roundStarted": time.perf_counter(),
        }

    if assessment.decision in ("no_evidence", "search_failed"):
        failed = assessment.decision == "search_failed"
        update["result"] = AnswerResult(
            status="error" if failed else "unanswerable",
            answerable=False,
            answer=SEARCH_FAILED_MESSAGE if failed else NO_EVIDENCE_MESSAGE,
            verification=Verification(
                ok=True, reason="not_checked" if failed else "ok"
            ),
            **baseResult(state["question"], state["plan"], records, [], assessment),
        )

    return update


def afterAssess(state: PipelineState):
    if state.get("pending"):
        return dispatch(state)

    return END if state.get("result") is not None else "answer"


async def answer(state: PipelineState, config: RunnableConfig) -> dict:
    started = time.perf_counter()
    run = getRun(config)
    records = state["tasks"]
    queryPlan = state["plan"]
    round = state["round"]
    evidence = collectEvidence(records)

    draft, verification, attempts = await writeAnswer(
        run,
        state["question"],
        queryPlan,
        state.get("history", []),
        records,
        evidence,
    )

    if (
        draft is not None
        and verification is not None
        and verification.ok
        and not draft.answerable
        and round < env.rag.MAX_ROUNDS
        and not run.outOfBudget()
        and (reruns := refusalReruns(records, queryPlan.standalone_question))
    ):
        # The agents accepted evidence that did not answer the question, e.g.
        # because the plan limited a search to the wrong document. Search
        # further instead of refusing.
        logger.info("No answer from the evidence; re-running tasks %s", sorted(reruns))
        feedback = refusalFeedback(draft)

        return {
            "pending": reruns,
            "feedback": dict.fromkeys(reruns, feedback),
            "round": round + 1,
            "roundStarted": time.perf_counter(),
            "timings": addTiming(state, "answer", started),
        }

    common = baseResult(
        state["question"], queryPlan, records, evidence, state.get("assessment")
    )

    if draft is None or verification is None:
        result = AnswerResult(
            status="error",
            answerable=False,
            answer=ERROR_MESSAGE,
            verification=Verification(
                ok=False, reason="not_checked", attempts=attempts
            ),
            **common,
        )
    elif not verification.ok:
        result = AnswerResult(
            status="rejected",
            answerable=False,
            answer=REJECTED_MESSAGE,
            withheld_answer=draft.answer,
            verification=verification,
            **common,
        )
    else:
        result = AnswerResult(
            status="answered" if draft.answerable else "unanswerable",
            answerable=draft.answerable,
            answer=draft.answer.strip(),
            citations=citedAnswer(draft, evidence),
            verification=verification,
            **common,
        )

    return {
        "result": result,
        "pending": {},
        "timings": addTiming(state, "answer", started),
    }


def afterAnswer(state: PipelineState):
    if state.get("pending"):
        return dispatch(state)

    return END


async def chat(state: PipelineState, config: RunnableConfig) -> dict:
    started = time.perf_counter()
    messages = [
        SystemMessage(content=CHAT_PROMPT),
        *state.get("history", []),
        HumanMessage(content=state["question"]),
    ]
    text = await getRun(config).askText("chat", messages, 1024)

    result = AnswerResult(
        status="chat",
        answerable=False,
        answer=text.strip(),
        verification=Verification(ok=True, reason="not_checked"),
        question=state["question"],
        standalone_question=state["plan"].standalone_question,
        intent=state["plan"].intent,
    )

    return {"result": result, "timings": addTiming(state, "chat", started)}


@lru_cache(maxsize=1)
def buildPipeline():
    builder = StateGraph(PipelineState)

    builder.add_node("plan", plan)
    builder.add_node("retrieval_agent", buildRetrievalAgent())
    builder.add_node("assess", assess)
    builder.add_node("answer", answer)
    builder.add_node("chat", chat)

    builder.add_edge(START, "plan")
    builder.add_conditional_edges("plan", afterPlan, ["retrieval_agent", "chat"])
    builder.add_edge("retrieval_agent", "assess")
    builder.add_conditional_edges(
        "assess", afterAssess, ["retrieval_agent", "answer", END]
    )
    builder.add_conditional_edges("answer", afterAnswer, ["retrieval_agent", END])
    builder.add_edge("chat", END)

    return builder.compile()


async def answerQuestion(
    question: str,
    history: Sequence[BaseMessage] | None = None,
) -> AnswerResult:
    question = MENTION.sub("", question).strip()

    if not question:
        return AnswerResult(
            status="chat",
            answerable=False,
            answer="질문 내용을 함께 보내 주세요.",
            verification=Verification(ok=True, reason="not_checked"),
            question=question,
        )

    started = time.perf_counter()

    async with openSearchBackend() as backend:
        run = RunContext(
            backend=backend,
            timeBudget=env.rag.TIME_BUDGET,
            maxSearchCalls=env.rag.MAX_SEARCH_CALLS,
        )
        state = await buildPipeline().ainvoke(
            {"question": question, "history": trimHistory(history)},
            config={"configurable": {"run": run}, "recursion_limit": 100},
        )

    result: AnswerResult = state["result"]
    timings = dict(state.get("timings", {}))
    timings["total"] = round(time.perf_counter() - started, 3)

    return result.model_copy(
        update={
            "timings": timings,
            "search_backend": backend.name,
            "usage": run.usage.model_copy(),
        }
    )
