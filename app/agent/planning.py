"""Planning agent: turns the question into independent search tasks.

One model call analyses the question (intent, standalone wording) and
splits it into up to RAG_MAX_SUBQUERIES tasks, each with its own query,
purpose, the evidence it needs and the documents it names. Everything after
that call is code: queries are deduplicated, document names are checked
against the index, and a failed call falls back to one task with the
question as is.
"""

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.prompts import PLAN_PROMPT
from app.agent.state import QueryPlan, RunContext, SearchTask, TaskRecord
from app.config.env import env

logger = logging.getLogger(__name__)

PLAN_TOKENS = 1536


def normalizePlan(
    result: QueryPlan | None, question: str, documents: list[str]
) -> QueryPlan:
    if result is None:
        logger.warning("Query planning failed; searching with the question as is")
        result = QueryPlan()

    standalone = result.standalone_question.strip() or question
    tasks: list[SearchTask] = []
    seen: set[str] = set()

    for task in result.tasks:
        query = task.query.strip()

        if not query or query in seen:
            continue

        seen.add(query)
        tasks.append(
            SearchTask(
                query=query,
                purpose=task.purpose.strip(),
                evidence=task.evidence.strip(),
                sources=[
                    name for name in dict.fromkeys(task.sources) if name in documents
                ],
            )
        )

    tasks = tasks[: env.rag.MAX_SUBQUERIES] or [
        SearchTask(query=standalone, purpose=standalone)
    ]

    return QueryPlan(
        needs_search=result.needs_search,
        standalone_question=standalone,
        intent=result.intent.strip(),
        tasks=tasks,
    )


async def planQuestion(run: RunContext, question: str, history: list) -> QueryPlan:
    try:
        run.documents = [doc.source for doc in await run.backend.documents()]
    except Exception:
        logger.warning("Could not list documents", exc_info=True)
        run.documents = []

    messages = [
        SystemMessage(
            content=PLAN_PROMPT.format(
                documents="\n".join(f"- {name}" for name in run.documents)
                or "(unknown)",
                max_queries=env.rag.MAX_SUBQUERIES,
            )
        ),
        *history,
        HumanMessage(content=question),
    ]

    result = await run.askJson("plan", QueryPlan, messages, PLAN_TOKENS)
    queryPlan = normalizePlan(result, question, run.documents)
    logger.info("Plan: %s", queryPlan.model_dump_json())

    return queryPlan


def initialRecords(queryPlan: QueryPlan) -> dict[int, TaskRecord]:
    return {
        index: TaskRecord(
            id=index,
            task=task,
            query=task.query,
            sources=task.sources or None,
        )
        for index, task in enumerate(queryPlan.tasks)
    }
