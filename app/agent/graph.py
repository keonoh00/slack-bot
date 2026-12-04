"""Document question-answering pipeline.

    plan ──► retrieve ──► judge ──► answer ──► END
     │          ▲  ▲        │         │
     │          │  └ expand ┘         │  (evidence insufficient: widen the scope)
     │          └──── expand ─────────┘  (no answer from the evidence: widen)
     └──► chat ──► END                   (no document search needed)

plan      Rewrite the question to stand alone and split it into sub-queries.
retrieve  Hybrid (dense + keyword) search with cross-encoder reranking for
          each pending sub-query, then merge all sub-query results into one
          labeled evidence set. Documents the question names are searched
          on their own and the whole collection alongside them.
judge     Decide per sub-query whether the evidence answers it. Sub-queries
          that are partial or missing are searched again with a wider scope:
            level 1: all documents, 3x candidates, 2x results, ±1 neighbor
                     chunks, plus a broader query suggested by the judge
            level 2: 6x candidates, ±2 neighbor chunks, plus the full question
answer    Answer from the evidence with [S#] citations. Every cited label must
          be a retrieved passage; otherwise the answer is regenerated, and if
          it still fails, the whole answer is withheld. If the evidence turns
          out not to answer the question after all, the scope is widened the
          same way while levels remain.
"""

import asyncio
import json
import logging
import re
import time
from collections.abc import Sequence
from functools import lru_cache
from typing import Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.agent.citations import numberCitations, verifyCitations
from app.agent.evidence import (
    Evidence,
    coveredQueries,
    formatEvidence,
    selectEvidence,
    unionHits,
)
from app.agent.llm import invokeJson, invokeText
from app.agent.prompts import (
    ANSWER_PROMPT,
    CHAT_PROMPT,
    CITATION_RETRY_PROMPT,
    JUDGE_PROMPT,
    PLAN_PROMPT,
)
from app.agent.result import (
    ERROR_MESSAGE,
    NO_EVIDENCE_MESSAGE,
    REJECTED_MESSAGE,
    AnswerResult,
    SubQueryStatus,
    Verification,
    citationFromEvidence,
    evidenceRef,
)
from app.config.env import env
from app.rag.backend import SearchBackend, openSearchBackend
from app.rag.types import Hit, SearchOptions

logger = logging.getLogger(__name__)

HISTORY_MESSAGES = 6
HISTORY_CHARS = 1500
PLAN_TOKENS = 1024
JUDGE_TOKENS = 1536
ANSWER_TOKENS = 4096
MENTION = re.compile(r"<@[A-Z0-9]+(?:\|[^>]*)?>")

Status = Literal["answered", "partial", "missing"]


class QueryPlan(BaseModel):
    needs_search: bool = True
    standalone_question: str = ""
    sub_queries: list[str] = Field(default_factory=list)
    target_sources: list[str] = Field(default_factory=list)


class SubQueryAssessment(BaseModel):
    index: int
    status: Status
    labels: list[str] = Field(default_factory=list)
    broader_query: str = ""


class Judgement(BaseModel):
    assessments: list[SubQueryAssessment] = Field(default_factory=list)
    sufficient: bool = False


class DraftAnswer(BaseModel):
    answerable: bool
    answer: str


class PipelineState(TypedDict, total=False):
    question: str
    history: list[BaseMessage]
    plan: QueryPlan
    # Scope level of the next/latest retrieval (0 = initial search).
    level: int
    # Sub-query indices to search at `level`.
    pending: list[int]
    hits: dict[int, list[Hit]]
    broader: dict[int, str]
    statuses: dict[int, Status]
    expanded: dict[int, int]
    evidence: list[Evidence]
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


def scopeOptions(level: int, plan: QueryPlan) -> SearchOptions:
    pool = env.rag.CANDIDATE_POOL
    topK = env.rag.TOP_K

    if level <= 0:
        return SearchOptions(
            top_k=topK,
            candidate_pool=pool,
            sources=plan.target_sources or None,
        )

    multiplier = 3 if level == 1 else 6

    return SearchOptions(
        top_k=min(topK * 2, 50),
        candidate_pool=min(pool * multiplier, 500),
        sources=None,
        neighbors=min(level, 2),
    )


def numbered(items: Sequence[str]) -> str:
    return "\n".join(f"{i}. {item}" for i, item in enumerate(items, start=1))


def addTiming(state: PipelineState, name: str, started: float) -> dict[str, float]:
    timings = dict(state.get("timings", {}))
    timings[name] = round(timings.get(name, 0.0) + time.perf_counter() - started, 3)
    return timings


def getBackend(config: RunnableConfig) -> SearchBackend:
    return config["configurable"]["backend"]


async def plan(state: PipelineState, config: RunnableConfig) -> dict:
    started = time.perf_counter()
    question = state["question"]

    try:
        documents = [doc.source for doc in await getBackend(config).documents()]
    except Exception:
        logger.warning("Could not list documents", exc_info=True)
        documents = []

    messages = [
        SystemMessage(
            content=PLAN_PROMPT.format(
                documents="\n".join(f"- {name}" for name in documents) or "(unknown)",
                max_queries=env.rag.MAX_SUBQUERIES,
            )
        ),
        *state.get("history", []),
        HumanMessage(content=question),
    ]

    result = await invokeJson(QueryPlan, messages, PLAN_TOKENS)

    if result is None:
        logger.warning("Query planning failed; searching with the question as is")
        result = QueryPlan()

    standalone = result.standalone_question.strip() or question
    subQueries = list(
        dict.fromkeys(query.strip() for query in result.sub_queries if query.strip())
    )[: env.rag.MAX_SUBQUERIES] or [standalone]
    targets = [name for name in result.target_sources if name in documents]

    queryPlan = QueryPlan(
        needs_search=result.needs_search,
        standalone_question=standalone,
        sub_queries=subQueries,
        target_sources=targets,
    )
    logger.info("Plan: %s", queryPlan.model_dump_json())

    return {
        "plan": queryPlan,
        "level": 0,
        "pending": list(range(len(subQueries))),
        "hits": {},
        "broader": {},
        "statuses": {},
        "expanded": {},
        "evidence": [],
        "timings": addTiming(state, "plan", started),
    }


def afterPlan(state: PipelineState) -> str:
    return "retrieve" if state["plan"].needs_search else "chat"


async def retrieve(state: PipelineState, config: RunnableConfig) -> dict:
    started = time.perf_counter()
    backend = getBackend(config)
    queryPlan = state["plan"]
    level = state.get("level", 0)
    options = scopeOptions(level, queryPlan)

    scopes = [options]

    if options.sources:
        # The named documents are searched on their own so they are always
        # represented, and the whole collection too, so that a record about
        # them the plan did not name (meeting notes, a review) is still found.
        scopes.append(options.model_copy(update={"sources": None}))

    searches: list[tuple[int, str, SearchOptions]] = []

    for index in state.get("pending", []):
        queries = [queryPlan.sub_queries[index]]

        if level >= 1 and (broader := state.get("broader", {}).get(index)):
            queries.append(broader)

        if level >= 2:
            queries.append(queryPlan.standalone_question)

        searches += [
            (index, query, scope)
            for query in dict.fromkeys(queries)
            for scope in scopes
        ]

    results = await asyncio.gather(
        *(backend.search(query, scope) for _, query, scope in searches)
    )

    hits = dict(state.get("hits", {}))

    for (index, _, _), found in zip(searches, results, strict=True):
        hits[index] = unionHits(hits.get(index, []), found)

    evidence = selectEvidence(hits, env.rag.MIN_RERANK_SCORE, env.rag.EVIDENCE_TOKENS)
    logger.info(
        "Retrieved level=%d searches=%d evidence=%d",
        level,
        len(searches),
        len(evidence),
    )

    return {
        "hits": hits,
        "evidence": evidence,
        "timings": addTiming(state, f"retrieve_{level}", started),
    }


async def judge(state: PipelineState) -> dict:
    started = time.perf_counter()
    queryPlan = state["plan"]
    evidence = state.get("evidence", [])
    level = state.get("level", 0)
    count = len(queryPlan.sub_queries)
    covered = coveredQueries(evidence)
    labels = {item.label for item in evidence}

    # Without any passage above the relevance threshold a sub-query is missing;
    # the model is only asked when there is evidence to judge.
    statuses: dict[int, Status] = {
        i: ("answered" if i in covered else "missing") for i in range(count)
    }
    broader = dict(state.get("broader", {}))

    if evidence:
        messages = [
            SystemMessage(content=JUDGE_PROMPT),
            HumanMessage(
                content=(
                    f"Question: {queryPlan.standalone_question}\n\n"
                    f"Sub-questions:\n{numbered(queryPlan.sub_queries)}\n\n"
                    f"Evidence:\n{formatEvidence(evidence)}"
                )
            ),
        ]

        try:
            judgement = await invokeJson(Judgement, messages, JUDGE_TOKENS)
        except ValueError:
            logger.warning("Evidence too long to judge", exc_info=True)
            judgement = None

        if judgement is None:
            logger.warning("Sufficiency check failed; using retrieval coverage only")
        else:
            for assessment in judgement.assessments:
                index = assessment.index - 1

                if not 0 <= index < count:
                    continue

                status = assessment.status
                supported = [label for label in assessment.labels if label in labels]

                if status == "answered" and not supported:
                    status = "partial"

                statuses[index] = status

                if assessment.broader_query.strip():
                    broader[index] = assessment.broader_query.strip()

    insufficient = [i for i, status in statuses.items() if status != "answered"]
    update: dict = {
        "statuses": statuses,
        "broader": broader,
        "pending": [],
        "timings": addTiming(state, "judge", started),
    }

    if insufficient and level < env.rag.MAX_EXPANSIONS:
        expanded = dict(state.get("expanded", {}))

        for index in insufficient:
            expanded[index] = expanded.get(index, 0) + 1

        update |= {"pending": insufficient, "level": level + 1, "expanded": expanded}
        logger.info(
            "Expanding search scope to level %d for %s", level + 1, insufficient
        )

    return update


def afterJudge(state: PipelineState) -> str:
    return "retrieve" if state.get("pending") else "answer"


def retryProblem(verification: Verification | None) -> str:
    if verification is None:
        return "the response was not valid JSON with answerable and answer."

    if verification.reason == "unknown_citation":
        return f"it cites labels that are not in the evidence: {', '.join(verification.unknown)}."

    return "it states facts but cites no evidence label."


def baseResult(state: PipelineState) -> dict:
    queryPlan = state["plan"]
    statuses = state.get("statuses", {})
    expanded = state.get("expanded", {})

    return {
        "question": state["question"],
        "standalone_question": queryPlan.standalone_question,
        "sub_queries": [
            SubQueryStatus(
                query=query,
                status=statuses.get(i, "missing"),
                expansions=expanded.get(i, 0),
            )
            for i, query in enumerate(queryPlan.sub_queries)
        ],
        "target_sources": queryPlan.target_sources,
        "expansions": state.get("level", 0),
        "evidence": [evidenceRef(item) for item in state.get("evidence", [])],
    }


async def answer(state: PipelineState) -> dict:
    started = time.perf_counter()
    queryPlan = state["plan"]
    evidence = state.get("evidence", [])

    if not evidence:
        result = AnswerResult(
            status="unanswerable",
            answerable=False,
            answer=NO_EVIDENCE_MESSAGE,
            verification=Verification(ok=True, reason="ok"),
            **baseResult(state),
        )
        return {"result": result, "timings": addTiming(state, "answer", started)}

    labels = [item.label for item in evidence]
    question = queryPlan.standalone_question

    if question != state["question"]:
        question += f"\n(원래 질문: {state['question']})"

    messages: list[BaseMessage] = [
        SystemMessage(content=ANSWER_PROMPT),
        *state.get("history", []),
        HumanMessage(
            content=(
                f"질문: {question}\n\n"
                f"하위 질문:\n{numbered(queryPlan.sub_queries)}\n\n"
                f"근거:\n{formatEvidence(evidence)}"
            )
        ),
    ]

    draft: DraftAnswer | None = None
    verification: Verification | None = None
    attempts = 0

    while attempts <= env.rag.CITATION_RETRIES:
        attempts += 1
        draft = await invokeJson(DraftAnswer, messages, ANSWER_TOKENS)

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

    level = state.get("level", 0)

    if (
        draft is not None
        and verification is not None
        and verification.ok
        and not draft.answerable
        and level < env.rag.MAX_EXPANSIONS
    ):
        # The judge found the evidence sufficient but the answer could not be
        # written from it, e.g. because the plan limited the search to the
        # wrong document. Widen the scope and answer again instead of refusing.
        pending = list(range(len(queryPlan.sub_queries)))
        expanded = dict(state.get("expanded", {}))

        for index in pending:
            expanded[index] = expanded.get(index, 0) + 1

        logger.info(
            "No answer from the evidence at level %d; widening to level %d",
            level,
            level + 1,
        )
        return {
            "pending": pending,
            "level": level + 1,
            "expanded": expanded,
            "timings": addTiming(state, "answer", started),
        }

    common = baseResult(state)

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
        citations = numberCitations(
            draft.answer, [citationFromEvidence(item) for item in evidence]
        )
        result = AnswerResult(
            status="answered" if draft.answerable else "unanswerable",
            answerable=draft.answerable,
            answer=draft.answer.strip(),
            citations=citations,
            verification=verification,
            **common,
        )

    return {"result": result, "timings": addTiming(state, "answer", started)}


def afterAnswer(state: PipelineState) -> str:
    return "retrieve" if state.get("pending") else END


async def chat(state: PipelineState) -> dict:
    started = time.perf_counter()
    messages = [
        SystemMessage(content=CHAT_PROMPT),
        *state.get("history", []),
        HumanMessage(content=state["question"]),
    ]
    text = await invokeText(messages, 1024)

    result = AnswerResult(
        status="chat",
        answerable=False,
        answer=text.strip(),
        verification=Verification(ok=True, reason="not_checked"),
        question=state["question"],
        standalone_question=state["plan"].standalone_question,
    )

    return {"result": result, "timings": addTiming(state, "chat", started)}


@lru_cache(maxsize=1)
def buildPipeline():
    builder = StateGraph(PipelineState)

    builder.add_node("plan", plan)
    builder.add_node("retrieve", retrieve)
    builder.add_node("judge", judge)
    builder.add_node("answer", answer)
    builder.add_node("chat", chat)

    builder.add_edge(START, "plan")
    builder.add_conditional_edges("plan", afterPlan, ["retrieve", "chat"])
    builder.add_edge("retrieve", "judge")
    builder.add_conditional_edges("judge", afterJudge, ["retrieve", "answer"])
    builder.add_conditional_edges("answer", afterAnswer, ["retrieve", END])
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
        state = await buildPipeline().ainvoke(
            {"question": question, "history": trimHistory(history)},
            config={"configurable": {"backend": backend}},
        )

    result: AnswerResult = state["result"]
    timings = dict(state.get("timings", {}))
    timings["total"] = round(time.perf_counter() - started, 3)

    return result.model_copy(
        update={"timings": timings, "search_backend": backend.name}
    )
