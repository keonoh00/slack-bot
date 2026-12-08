import json

from app.agent.graph import QueryPlan
from app.agent.jsonutil import inlineRefs, parseJsonObject


def test_plain_json():
    assert parseJsonObject('{"a": 1}') == {"a": 1}


def test_fenced_json():
    assert parseJsonObject('결과:\n```json\n{"a": [1, 2]}\n```') == {"a": [1, 2]}


def test_json_inside_text():
    assert parseJsonObject('답변은 다음과 같습니다 {"a": {"b": "}"}} 끝') == {
        "a": {"b": "}"}
    }


def test_non_object_or_invalid_json():
    assert parseJsonObject("[1, 2]") is None
    assert parseJsonObject("not json") is None
    assert parseJsonObject("") is None


def test_inline_refs_removes_defs():
    schema = inlineRefs(QueryPlan.model_json_schema())
    dumped = json.dumps(schema)

    assert "$ref" not in dumped
    assert "$defs" not in dumped
    # The nested search task schema is inlined.
    assert "purpose" in dumped
