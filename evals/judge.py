"""LLM grading of answers against reference answers.

Uses EVAL_JUDGE_BASE_URL / EVAL_JUDGE_MODEL / EVAL_JUDGE_API_KEY when set,
so a different (ideally stronger) model can grade; otherwise the vLLM model.
"""

import os
from functools import lru_cache
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.agent.llm import invokeJson

JUDGE_PROMPT = """
You grade answers from a document question-answering system.
Compare the system answer with the reference answer for the question.

- correct: states the key information of the reference answer and nothing
  that contradicts it. Different wording, formatting or extra correct detail
  is fine.
- partial: some but not all key information, or correct with a minor error.
- incorrect: wrong, contradicts the reference, misses the key information,
  or says it cannot answer.

When the reference answer says that part of the question cannot be
answered from the documents, the system answer must say so for that part
too: answering that part with a definite fact is incorrect, while saying it
could not be confirmed is right. Saying the whole question cannot be
answered is incorrect when the reference answers part of it.

Ignore citation markers such as [S1]. Return JSON with "verdict"
("correct", "partial" or "incorrect") and a one-sentence "reason".
"""


class Verdict(BaseModel):
    verdict: Literal["correct", "partial", "incorrect"]
    reason: str = ""


@lru_cache(maxsize=1)
def getJudgeModel() -> ChatOpenAI:
    from app.config.env import env

    return ChatOpenAI(
        model=os.environ.get("EVAL_JUDGE_MODEL", env.vllm.MODEL),
        base_url=os.environ.get("EVAL_JUDGE_BASE_URL", env.vllm.URL),
        api_key=os.environ.get("EVAL_JUDGE_API_KEY")
        or env.vllm.API_KEY.get_secret_value(),
        temperature=0,
    )


async def judgeAnswer(
    question: str, reference: str, answer: str
) -> tuple[str | None, str]:
    """Return (verdict, reason). Verdict is None if grading failed."""
    messages = [
        SystemMessage(content=JUDGE_PROMPT),
        HumanMessage(
            content=(
                f"Question:\n{question}\n\n"
                f"Reference answer:\n{reference}\n\n"
                f"System answer:\n{answer}"
            )
        ),
    ]

    verdict = await invokeJson(Verdict, messages, 512, model=getJudgeModel())

    if verdict is None:
        return None, "judge returned no valid verdict"

    return verdict.verdict, verdict.reason
