"""Retrieval agent: works on one search task until its evidence suffices.

Every task of the plan gets its own agent. LangGraph runs them in parallel
(one Send per task); they share nothing but the search tool and the
question's limits (RunContext).

    search ──► review ──► report ──► (evidence assessment)
      ▲          │
      └──────────┘  rewrite / widen / narrow / retry

search  Calls the search tool for the agent's current query and scope: the
        MCP tool search_documents when RAG_MCP_URL is set, otherwise the
        same search in process. Hybrid search and cross-encoder reranking
        happen inside the tool. A search the task already ran is never
        repeated, and an identical search by another agent is shared.
review  Decides in code where it can: with no passage above the reranker
        threshold the task is "missing" and the scope is widened; a search
        that failed is retried once. Otherwise the agent's model judges
        whether the passages answer the task and picks the next action:
        done, rewrite the query, widen the scope, narrow it to documents,
        or stop. Code checks the decision: cited labels must exist, a query
        already searched becomes a wider scope, and the agent may give up
        only after it has searched the whole collection at a wider scope.
report  Hands the task record back to the main graph. The agent stops when
        the task is answered, after RAG_AGENT_STEPS searches in a round,
        when nothing new is left to search, or when the question's search
        call or time budget runs out.

Scope levels (RAG_MAX_EXPANSIONS is the widest):
  0  top_k results from the candidate pool, in the documents the question
     names; when it names documents, the whole collection is searched too
  1  all documents (or the ones the agent narrowed to), 3x candidates,
     2x results, ±1 neighboring chunks, and the full question as well
  2  6x candidates, ±2 neighboring chunks
"""

import asyncio
import logging
import re
import time
from functools import lru_cache
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.agent.evidence import Evidence, formatEvidence, selectEvidence, unionHits
from app.agent.prompts import REVIEW_PROMPT
from app.agent.result import AgentStep, SearchCall, TaskStatus
from app.agent.state import (
    NextSearch,
    SearchBudgetExceeded,
    StopReason,
    TaskRecord,
    getRun,
    mergeTasks,
    searchSignature,
)
from app.config.env import env
from app.rag.types import Hit, SearchOptions

logger = logging.getLogger(__name__)

REVIEW_TOKENS = 1024
# Failed search steps in a row before the agent gives up on the tool.
MAX_FAILURES = 2
# Documents listed to the agent for narrowing; beyond this only the ones it
# has seen in results or hints.
MAX_LISTED_DOCUMENTS = 40
HISTORY_LINES = 8
# Query rewrites per task. Further rewrites become a wider search: in tests
# the model otherwise kept adding synonyms to a query for information that
# is not in the documents.
MAX_REWRITES = 1
# A rewrite whose character bigrams overlap an earlier query this much
# (Jaccard) is not a new query; it becomes a wider search instead.
REWRITE_SIMILARITY = 0.8


class RetrievalReview(BaseModel):
    status: Literal["answered", "partial", "missing"]
    labels: list[str] = Field(default_factory=list)
    missing: str = ""
    action: Literal["done", "rewrite", "widen", "narrow", "stop"] = "done"
    query: str = ""
    sources: list[str] = Field(default_factory=list)


class AgentOutput(TypedDict, total=False):
    tasks: Annotated[dict[int, TaskRecord], mergeTasks]


class AgentState(AgentOutput, total=False):
    record: TaskRecord
    # Standalone question, for the review and the widest scope.
    question: str
    round: int
    # Why the task is searched again (from the evidence assessment or the
    # answer step).
    feedback: str
    # Documents where other tasks of the question found their evidence.
    hints: list[str]
    # What the other tasks of the question cover (searched by other agents).
    others: list[str]
    # Searches run this round, and failed steps in a row.
    steps: int
    failures: int
    # Set when the agent stops.
    halt: StopReason


def scopeOptions(level: int, sources: list[str] | None) -> SearchOptions:
    pool = env.rag.CANDIDATE_POOL
    topK = env.rag.TOP_K

    if level <= 0:
        return SearchOptions(top_k=topK, candidate_pool=pool, sources=sources or None)

    multiplier = 3 if level == 1 else 6

    return SearchOptions(
        top_k=min(topK * 2, 50),
        candidate_pool=min(pool * multiplier, 500),
        sources=sources or None,
        neighbors=min(level, 2),
    )


def plannedSearches(
    record: TaskRecord, question: str
) -> tuple[TaskRecord, list[tuple[str, SearchOptions]], str]:
    """Apply record.next and list the searches it needs that were not run yet.

    When the action has nothing new to search (a repeated query, a scope
    already searched) it escalates to a wider scope; at the widest scope
    with nothing new the list is empty. Returns the updated record, the
    searches and the action actually taken.
    """
    maxLevel = env.rag.MAX_EXPANSIONS
    action = record.next or NextSearch(action="widen")
    question = question.strip()

    for _ in range(maxLevel + 2):
        level, query, sources = record.level, record.query, record.sources

        if action.action == "widen":
            level = min(level + 1, maxLevel)
            sources = None
            query = action.query.strip() or query
        elif action.action == "rewrite":
            query = action.query.strip() or query
        elif action.action == "narrow":
            sources = action.sources or None

        options = scopeOptions(level, sources)
        planned = [(query, options)]

        if level == 0 and sources and sources == (record.task.sources or None):
            # The documents the question names are searched on their own so
            # they are always represented, and the whole collection too, so
            # that a record about them the plan did not name is still found.
            planned.append((query, options.model_copy(update={"sources": None})))

        if level >= 1 and question and question != query:
            # The question as asked, in case the task query lost a detail;
            # agents share this identical search.
            planned.append((question, options))

        fresh: dict[str, tuple[str, SearchOptions]] = {}

        for plannedQuery, plannedOptions in planned:
            key = searchSignature(plannedQuery, plannedOptions)

            if key not in record.searched:
                fresh.setdefault(key, (plannedQuery, plannedOptions))

        updated = record.model_copy(
            update={"level": level, "query": query, "sources": sources}
        )

        if fresh:
            return updated, list(fresh.values()), action.action

        if level >= maxLevel:
            return updated, [], action.action

        record, action = updated, NextSearch(action="widen")

    return record, [], action.action


def canSearchMore(record: TaskRecord, action: NextSearch, question: str) -> bool:
    return bool(
        plannedSearches(record.model_copy(update={"next": action}), question)[1]
    )


def searchedEverything(record: TaskRecord) -> bool:
    """Whether the whole collection was searched at a wider scope."""
    wide = min(1, env.rag.MAX_EXPANSIONS)

    return any(
        step.level >= wide
        and any(call.sources is None and not call.error for call in step.calls)
        for step in record.steps
    )


def bigrams(text: str) -> set[str]:
    compact = re.sub(r"[\W_]+", "", text.lower())
    return {compact[i : i + 2] for i in range(len(compact) - 1)}


def nearDuplicate(query: str, previous: list[str]) -> bool:
    """A rewrite that only reorders or adds a word to an earlier query."""
    new = bigrams(query)

    for earlier in previous:
        old = bigrams(earlier)

        if new and old and len(new & old) / len(new | old) >= REWRITE_SIMILARITY:
            return True

    return False


def rewritesUsed(record: TaskRecord) -> int:
    return sum(1 for step in record.steps if step.action == "rewrite")


def taskEvidence(record: TaskRecord) -> list[Evidence]:
    """Passages for the reviewer: supporting ones, then those not yet shown.

    Many chunks can score alike (rows of one long table), and only a few fit
    the token budget. Without the `seen` ordering a wider search would show
    the reviewer the same top passages again and never the new ones.
    """
    return selectEvidence(
        {record.id: record.hits},
        env.rag.MIN_RERANK_SCORE,
        env.rag.EVIDENCE_TOKENS,
        preferred=record.supporting,
        seen=record.reviewed,
    )


async def runSearch(run, query: str, options: SearchOptions):
    started = time.perf_counter()

    try:
        hits, shared = await run.search(query, options)
        return hits, shared, "", time.perf_counter() - started
    except SearchBudgetExceeded:
        return [], False, "budget", 0.0
    except TimeoutError:
        return [], False, "timeout", time.perf_counter() - started
    except Exception as error:
        logger.warning("Search failed: %r", query, exc_info=True)
        return (
            [],
            False,
            f"{type(error).__name__}: {error}"[:300],
            (time.perf_counter() - started),
        )


async def search(state: AgentState, config: RunnableConfig) -> dict:
    run = getRun(config)
    started = time.perf_counter()
    record = state["record"]
    updated, planned, action = plannedSearches(record, state.get("question", ""))

    if not planned:
        return {
            "record": updated.model_copy(
                update={"next": None, "stop_reason": "exhausted"}
            ),
            "halt": "exhausted",
        }

    if run.outOfBudget():
        return {
            "record": record.model_copy(update={"stop_reason": "budget"}),
            "halt": "budget",
        }

    results = await asyncio.gather(
        *(runSearch(run, query, options) for query, options in planned)
    )

    threshold = env.rag.MIN_RERANK_SCORE
    known = {hit.chunk_id for hit in record.hits}
    hits: list[Hit] = record.hits
    searched = list(record.searched)
    calls: list[SearchCall] = []

    for (query, options), (found, shared, error, seconds) in zip(
        planned, results, strict=True
    ):
        call = SearchCall(
            query=query,
            sources=options.sources,
            top_k=options.top_k,
            candidate_pool=options.candidate_pool,
            neighbors=options.neighbors,
            shared=shared,
            error=error,
            seconds=round(seconds, 3),
        )

        if not error:
            call.results = len(found)
            call.relevant = sum(1 for hit in found if hit.score >= threshold)
            call.new = sum(1 for hit in found if hit.chunk_id not in known)
            call.top_score = (
                round(max(hit.score for hit in found), 4) if found else None
            )
            known |= {hit.chunk_id for hit in found}
            hits = unionHits(hits, found)
            searched.append(searchSignature(query, options))

        calls.append(call)

    if all(call.error == "budget" for call in calls):
        return {
            "record": record.model_copy(update={"stop_reason": "budget"}),
            "halt": "budget",
        }

    step = AgentStep(
        round=state.get("round", 1), level=updated.level, action=action, calls=calls
    )
    logger.info(
        "Task %d round %d: %s level=%d searches=%d new=%d",
        record.id,
        step.round,
        action,
        updated.level,
        len(calls),
        sum(call.new for call in calls),
    )

    return {
        "record": updated.model_copy(
            update={
                "hits": hits,
                "searched": searched,
                "steps": [*updated.steps, step],
                "seconds": round(record.seconds + time.perf_counter() - started, 3),
            }
        ),
        "steps": state.get("steps", 0) + 1,
        "halt": "",
    }


def describeCall(call: SearchCall) -> str:
    scope = "all documents" if not call.sources else ", ".join(call.sources)
    detail = f"{call.results} results, {call.relevant} above the relevance threshold"

    if call.error:
        detail = f"failed ({call.error})"

    return (
        f'"{call.query}" | {scope} | pool {call.candidate_pool}, '
        f"±{call.neighbors} neighbors | {detail}"
    )


def listedDocuments(
    record: TaskRecord, documents: list[str], hints: list[str]
) -> list[str]:
    if len(documents) <= MAX_LISTED_DOCUMENTS:
        return documents

    seen = [hit.source for hit in record.hits] + hints + record.task.sources
    return [name for name in dict.fromkeys(seen) if name in documents]


def reviewMessages(
    state: AgentState, evidence: list[Evidence], documents: list[str]
) -> list:
    record = state["record"]
    task = record.task
    calls = [call for step in record.steps for call in step.calls][-HISTORY_LINES:]
    hints = state.get("hints", [])
    lines = [f"Your task: {task.purpose or task.query}"]

    if task.evidence:
        lines.append(f"Evidence your task needs: {task.evidence}")

    lines.append(f"Full question (context only): {state.get('question', '')}")

    if others := state.get("others"):
        lines.append(
            "Parts searched by other agents (not your task):\n"
            + "\n".join(f"- {item}" for item in others)
        )

    lines += [
        f"Current query: {record.query}",
        "Searches so far:\n" + "\n".join(f"- {describeCall(call)}" for call in calls),
    ]

    if feedback := state.get("feedback"):
        lines.append(f"Feedback: {feedback}")

    if hints:
        lines.append(
            "Documents where other parts of the question were answered: "
            + ", ".join(hints)
        )

    listed = listedDocuments(record, documents, hints)

    if listed:
        lines.append("Documents:\n" + "\n".join(f"- {name}" for name in listed))

    lines.append(f"Passages:\n{formatEvidence(evidence)}")

    return [
        SystemMessage(content=REVIEW_PROMPT),
        HumanMessage(content="\n\n".join(lines)),
    ]


class Decision(BaseModel):
    status: TaskStatus
    supporting: list[str] = Field(default_factory=list)
    missing: str = ""
    next: NextSearch | None = None
    stop: StopReason = ""
    decision: str = ""


def interpretReview(
    review: RetrievalReview,
    record: TaskRecord,
    evidence: list[Evidence],
    documents: list[str],
    question: str,
) -> Decision:
    """Check the agent's review against what was actually retrieved."""
    byLabel = {item.label: item.hit.chunk_id for item in evidence}
    supporting = [
        byLabel[label] for label in dict.fromkeys(review.labels) if label in byLabel
    ]
    status: TaskStatus = review.status

    # A claim of an answer without a passage behind it is not trusted.
    if status == "answered" and not supporting:
        status = "partial"

    if status == "missing":
        supporting = []

    if status == "answered":
        return Decision(
            status=status, supporting=supporting, stop="answered", decision="done"
        )

    missing = review.missing.strip()
    action = review.action
    rewritten = rewritesUsed(record) >= MAX_REWRITES

    if action == "done":
        action = "stop"

    # Nothing relevant after searching every document at a wider scope, with
    # the query rewrite already tried: the information is not there.
    if status == "missing" and rewritten and searchedEverything(record):
        action = "stop"

    # Asked to widen again after a wider search of every document that changed
    # neither the verdict nor the supporting passages: stop. (In evaluation,
    # widening further at that point never turned a task into an answer.) A
    # rewrite or a narrowed search is still a different search, so it runs.
    if (
        action == "widen"
        and record.steps
        and record.steps[-1].action in ("widen", "retry")
        and record.status == status
        and set(supporting) <= set(record.supporting)
        and searchedEverything(record)
    ):
        return Decision(
            status=status,
            supporting=record.supporting,
            missing=missing,
            stop="no_progress",
            decision="stop",
        )

    triedQueries = [call.query for step in record.steps for call in step.calls]

    if (
        action == "rewrite"
        and review.query.strip()
        and not rewritten
        and not nearDuplicate(review.query, triedQueries)
    ):
        nextSearch = NextSearch(action="rewrite", query=review.query.strip())
    elif action == "narrow" and (
        names := [name for name in dict.fromkeys(review.sources) if name in documents]
    ):
        nextSearch = NextSearch(action="narrow", sources=names)
    elif action == "stop" and searchedEverything(record):
        return Decision(
            status=status,
            supporting=supporting,
            missing=missing,
            stop="gave_up",
            decision="stop",
        )
    else:
        # widen, or a rewrite/narrow/stop that could not be accepted.
        nextSearch = NextSearch(
            action="widen", query=review.query.strip() if action == "widen" else ""
        )

    if not canSearchMore(record, nextSearch, question):
        return Decision(
            status=status,
            supporting=supporting,
            missing=missing,
            stop="exhausted",
            decision=nextSearch.action,
        )

    return Decision(
        status=status,
        supporting=supporting,
        missing=missing,
        next=nextSearch,
        decision=nextSearch.action,
    )


def ruleDecision(record: TaskRecord, question: str) -> Decision:
    """No passage above the relevance threshold: widen while possible."""
    widen = NextSearch(action="widen")

    if canSearchMore(record, widen, question):
        return Decision(status="missing", next=widen, decision="widen")

    return Decision(status="missing", stop="exhausted", decision="stop")


async def review(state: AgentState, config: RunnableConfig) -> dict:
    run = getRun(config)
    started = time.perf_counter()
    record = state["record"]
    question = state.get("question", "")
    step = record.steps[-1]
    failures = state.get("failures", 0)
    decidedBy: Literal["model", "rule"] = "rule"
    note = ""
    shown: list[str] = []

    if all(call.error for call in step.calls):
        failures += 1
        note = "; ".join(dict.fromkeys(call.error for call in step.calls))

        if failures < MAX_FAILURES:
            decision = Decision(
                status=record.status if record.status != "pending" else "failed",
                supporting=record.supporting,
                missing=record.missing,
                next=NextSearch(action="retry"),
                decision="retry",
            )
        else:
            found = bool(taskEvidence(record))
            decision = Decision(
                status=record.status
                if found and record.status != "pending"
                else "failed",
                supporting=record.supporting,
                missing=record.missing,
                stop="search_failed",
                decision="stop",
            )
    else:
        failures = 0
        evidence = taskEvidence(record)
        shown = [item.hit.chunk_id for item in evidence]

        if not evidence:
            decision = ruleDecision(record, question)
        else:
            try:
                result = await run.askJson(
                    "review",
                    RetrievalReview,
                    reviewMessages(state, evidence, run.documents),
                    REVIEW_TOKENS,
                )
            except ValueError:
                logger.warning("Evidence too long to review", exc_info=True)
                result = None

            if result is None:
                # Relevant passages exist but the review failed: keep them as
                # partial evidence and keep searching.
                logger.warning("Task %d: review failed; widening", record.id)
                decision = interpretReview(
                    RetrievalReview(status="partial", action="widen"),
                    record,
                    evidence,
                    run.documents,
                    question,
                )
                best = sorted(evidence, key=lambda item: item.hit.score, reverse=True)
                decision.supporting = [item.hit.chunk_id for item in best[:3]]
            else:
                decidedBy = "model"
                decision = interpretReview(
                    result, record, evidence, run.documents, question
                )

        note = decision.missing

    stop = decision.stop
    nextSearch = decision.next

    if not stop and run.outOfBudget():
        stop = "budget"
    elif not stop and state.get("steps", 0) >= env.rag.AGENT_STEPS:
        stop = "step_limit"

    steps = [
        *record.steps[:-1],
        step.model_copy(
            update={
                "status": decision.status,
                "decided_by": decidedBy,
                "decision": decision.decision,
                "note": note,
            }
        ),
    ]
    updated = record.model_copy(
        update={
            "status": decision.status,
            "supporting": decision.supporting,
            "reviewed": list(dict.fromkeys([*record.reviewed, *shown])),
            "missing": decision.missing,
            "next": nextSearch,
            "stop_reason": stop,
            "steps": steps,
            "seconds": round(record.seconds + time.perf_counter() - started, 3),
        }
    )
    logger.info(
        "Task %d review: status=%s decision=%s stop=%s by=%s",
        record.id,
        decision.status,
        decision.decision,
        stop or "-",
        decidedBy,
    )

    return {"record": updated, "failures": failures, "halt": stop}


def afterSearch(state: AgentState) -> str:
    return "report" if state.get("halt") else "review"


def afterReview(state: AgentState) -> str:
    return "report" if state.get("halt") else "search"


def report(state: AgentState) -> dict:
    record = state["record"]
    status = record.status

    if status == "pending":
        status = "missing"

    return {
        "tasks": {
            record.id: record.model_copy(
                update={"status": status, "rounds": record.rounds + 1}
            )
        }
    }


@lru_cache(maxsize=1)
def buildRetrievalAgent():
    builder = StateGraph(AgentState, output_schema=AgentOutput)

    builder.add_node("search", search)
    builder.add_node("review", review)
    builder.add_node("report", report)

    builder.add_edge(START, "search")
    builder.add_conditional_edges("search", afterSearch, ["review", "report"])
    builder.add_conditional_edges("review", afterReview, ["search", "report"])
    builder.add_edge("report", END)

    return builder.compile(name="retrieval_agent")


def agentInput(
    record: TaskRecord,
    question: str,
    round: int,
    feedback: str = "",
    hints: list[str] | None = None,
    others: list[str] | None = None,
) -> AgentState:
    return {
        "record": record,
        "question": question,
        "round": round,
        "feedback": feedback,
        "hints": hints or [],
        "others": others or [],
        "steps": 0,
        "failures": 0,
        "halt": "",
    }
