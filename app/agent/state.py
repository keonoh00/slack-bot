"""Data shared by the agents of the answer pipeline.

The planning agent turns a question into SearchTasks. Each task gets a
TaskRecord that its retrieval agent updates: the search history, the
evidence collected, its status and the next search it would run. Records
survive between rounds so a re-run continues where the agent stopped.

RunContext holds what every node of one question shares and must not be
copied per branch: the search backend, the limits and the usage counters.
"""

import asyncio
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from app.agent import llm
from app.agent.result import AgentStep, TaskStatus, Usage
from app.rag.backend import SearchBackend
from app.rag.types import Hit, SearchOptions

# Why a retrieval agent stopped.
StopReason = Literal[
    "",
    # The evidence answers the task.
    "answered",
    # Out of searches for this round; `next` holds the search it would run.
    "step_limit",
    # The agent judged that the documents do not contain the information.
    "gave_up",
    # A wider search of every document changed neither the verdict nor the
    # supporting passages.
    "no_progress",
    # Every scope and query the agent could try was already searched.
    "exhausted",
    # The question's search or time budget ran out.
    "budget",
    # The search tool kept failing.
    "search_failed",
]


class SearchTask(BaseModel):
    """One independent search job planned from the question."""

    query: str
    # Which part of the question the task answers.
    purpose: str = ""
    # What a passage must state for that part to be answered.
    evidence: str = ""
    # Documents the question names for this part.
    sources: list[str] = Field(default_factory=list)


class QueryPlan(BaseModel):
    needs_search: bool = True
    standalone_question: str = ""
    # What the user wants to know and in what form.
    intent: str = ""
    tasks: list[SearchTask] = Field(default_factory=list)


class NextSearch(BaseModel):
    """The search a retrieval agent runs next."""

    action: Literal["start", "rewrite", "widen", "narrow", "retry"]
    query: str = ""
    sources: list[str] = Field(default_factory=list)


class TaskRecord(BaseModel):
    id: int
    task: SearchTask
    status: TaskStatus = "pending"
    # Current scope level, query and document filter.
    level: int = 0
    query: str = ""
    sources: list[str] | None = None
    # Every hit found so far, deduplicated by chunk, best score first.
    hits: list[Hit] = Field(default_factory=list)
    # Chunks the agent found to support the task.
    supporting: list[str] = Field(default_factory=list)
    # Chunks already shown to the agent's reviewer. A wider search shows the
    # reviewer passages it has not judged before these.
    reviewed: list[str] = Field(default_factory=list)
    # What is still missing, in the agent's words.
    missing: str = ""
    steps: list[AgentStep] = Field(default_factory=list)
    rounds: int = 0
    next: NextSearch | None = Field(default_factory=lambda: NextSearch(action="start"))
    stop_reason: StopReason = ""
    # Signatures of the searches already run, so none is repeated.
    searched: list[str] = Field(default_factory=list)
    seconds: float = 0.0


def mergeTasks(
    current: Mapping[int, TaskRecord] | None, update: Mapping[int, TaskRecord] | None
) -> dict[int, TaskRecord]:
    """LangGraph reducer: parallel agents each report their own record."""
    return {**(current or {}), **(update or {})}


class SearchBudgetExceeded(Exception):
    """The question's search tool call limit is used up."""


def searchSignature(query: str, options: SearchOptions) -> str:
    return json.dumps(
        [
            query.strip(),
            sorted(options.sources) if options.sources else None,
            options.top_k,
            options.candidate_pool,
            options.neighbors,
        ],
        ensure_ascii=False,
    )


@dataclass
class RunContext:
    backend: SearchBackend
    timeBudget: float
    maxSearchCalls: int
    documents: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    started: float = field(default_factory=time.perf_counter)
    # In-flight and finished searches by signature, shared by the agents so
    # two of them never send the same search twice.
    _searches: dict[str, asyncio.Future] = field(default_factory=dict)

    def timeLeft(self) -> float:
        return self.timeBudget - (time.perf_counter() - self.started)

    def searchesLeft(self) -> int:
        return self.maxSearchCalls - self.usage.search_calls

    def outOfBudget(self) -> bool:
        return self.timeLeft() <= 0 or self.searchesLeft() <= 0

    async def search(
        self, query: str, options: SearchOptions
    ) -> tuple[list[Hit], bool]:
        """Call the search tool; returns (hits, shared with an earlier call)."""
        key = searchSignature(query, options)

        if (pending := self._searches.get(key)) is not None:
            return list(await asyncio.shield(pending)), True

        # Checked and counted before the first await, so agents running in
        # parallel cannot overshoot the limit together.
        if self.searchesLeft() <= 0:
            raise SearchBudgetExceeded()

        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._searches[key] = future
        self.usage.search_calls += 1

        try:
            hits = await asyncio.wait_for(
                self.backend.search(query, options), timeout=max(self.timeLeft(), 5.0)
            )
        except asyncio.CancelledError:
            del self._searches[key]
            future.cancel()
            raise
        except Exception as error:
            self.usage.search_failures += 1
            del self._searches[key]
            future.set_exception(error)
            # Nobody else may be waiting; do not warn about an unread exception.
            future.exception()
            raise

        future.set_result(hits)
        return list(hits), False

    def countLlm(self, step: str) -> None:
        self.usage.llm_calls += 1
        self.usage.llm_by_step[step] = self.usage.llm_by_step.get(step, 0) + 1

    async def askJson[T: BaseModel](
        self, step: str, schema: type[T], messages: Sequence, maxTokens: int
    ) -> T | None:
        self.countLlm(step)
        return await llm.invokeJson(schema, messages, maxTokens)

    async def askText(self, step: str, messages: Sequence, maxTokens: int) -> str:
        self.countLlm(step)
        return await llm.invokeText(messages, maxTokens)


def getRun(config) -> RunContext:
    return config["configurable"]["run"]
