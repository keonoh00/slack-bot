"""Chat model access shared by the pipeline steps."""

import logging
from collections.abc import Sequence
from functools import lru_cache

from langchain_core.messages import BaseMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from app.agent.jsonutil import inlineRefs, parseJsonObject

logger = logging.getLogger(__name__)

SAFETY_MARGIN = 2048
MIN_OUTPUT_TOKENS = 256


@lru_cache(maxsize=4)
def getChatModel(temperature: float | None = None) -> ChatOpenAI:
    from app.config.env import env

    return ChatOpenAI(
        model=env.vllm.MODEL,
        base_url=env.vllm.URL,
        api_key=env.vllm.API_KEY,
        temperature=temperature,
        extra_body={
            "chat_template_kwargs": {
                "enable_thinking": False,
            }
        },
    )


def outputBudget(messages: Sequence[BaseMessage], cap: int) -> int:
    """Output tokens that fit in the context window, at most `cap`."""
    from app.config.env import env

    inputTokens = count_tokens_approximately(messages, chars_per_token=2.0)
    available = env.vllm.MAX_LEN - inputTokens - SAFETY_MARGIN

    return min(cap, available)


async def invokeText(
    messages: Sequence[BaseMessage],
    maxTokens: int,
    temperature: float | None = None,
) -> str:
    budget = outputBudget(messages, maxTokens)

    if budget < MIN_OUTPUT_TOKENS:
        raise ValueError("Input context is too long for the model.")

    response = await (
        getChatModel(temperature).bind(max_tokens=budget).ainvoke(list(messages))
    )

    return str(response.content)


async def invokeJson[T: BaseModel](
    schema: type[T],
    messages: Sequence[BaseMessage],
    maxTokens: int,
    model: ChatOpenAI | None = None,
) -> T | None:
    """Ask for a JSON object matching `schema`.

    Uses guided decoding (response_format=json_schema) when the server
    supports it, and falls back to parsing JSON out of a plain response.
    Returns None when no valid object could be obtained.
    """
    budget = outputBudget(messages, maxTokens)

    if budget < MIN_OUTPUT_TOKENS:
        raise ValueError("Input context is too long for the model.")

    model = model or getChatModel(0)
    responseFormat = {
        "type": "json_schema",
        "json_schema": {
            "name": schema.__name__,
            "schema": inlineRefs(schema.model_json_schema()),
        },
    }

    attempts = [
        model.bind(max_tokens=budget, response_format=responseFormat),
        model.bind(max_tokens=budget),
    ]

    for attempt, runnable in enumerate(attempts):
        try:
            response = await runnable.ainvoke(list(messages))
        except Exception:
            if attempt == len(attempts) - 1:
                raise

            logger.warning(
                "Guided JSON request failed; retrying without it", exc_info=True
            )
            continue

        data = parseJsonObject(str(response.content))

        if data is None:
            logger.warning("%s: response was not JSON", schema.__name__)
            continue

        try:
            return schema.model_validate(data)
        except ValidationError:
            logger.warning(
                "%s: JSON did not match schema", schema.__name__, exc_info=True
            )

    return None
