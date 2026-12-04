"""Helpers for getting JSON out of model responses."""

import json
import re
from typing import Any

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parseJsonObject(text: str) -> dict[str, Any] | None:
    """Parse the first JSON object in a model response.

    Accepts plain JSON, JSON inside a ``` fence, or JSON surrounded by text.
    """
    if not text:
        return None

    candidates = [text.strip()]
    candidates += [match.strip() for match in _FENCE.findall(text)]

    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except ValueError:
            continue

        if isinstance(value, dict):
            return value

    decoder = json.JSONDecoder()

    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except ValueError:
            continue

        if isinstance(value, dict):
            return value

    return None


def inlineRefs(schema: dict[str, Any]) -> dict[str, Any]:
    """Inline $ref/$defs so the schema works with simple guided decoders."""
    definitions = schema.get("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")

            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                target = definitions[ref.removeprefix("#/$defs/")]
                merged = {**target, **{k: v for k, v in node.items() if k != "$ref"}}
                return resolve(merged)

            return {k: resolve(v) for k, v in node.items() if k != "$defs"}

        if isinstance(node, list):
            return [resolve(item) for item in node]

        return node

    return resolve(schema)
