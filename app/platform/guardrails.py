import json
import re
from collections.abc import Iterable
from typing import Any


_PII_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?<![A-Z0-9])[A-Z]{5}[0-9]{4}[A-Z](?![A-Z0-9])", re.IGNORECASE),
        "[REDACTED_PAN]",
    ),
    (
        re.compile(r"(?<![0-9])[0-9]{4}[\s-]?[0-9]{4}[\s-]?[0-9]{4}(?![0-9])"),
        "[REDACTED_AADHAAR]",
    ),
    (
        re.compile(r"(?<![0-9])(?:\+?91[\s.-]?)?[6-9][0-9]{9}(?![0-9])"),
        "[REDACTED_PHONE]",
    ),
    (
        re.compile(
            r"(?<![A-Z0-9._%+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}(?![A-Z0-9-])",
            re.IGNORECASE,
        ),
        "[REDACTED_EMAIL]",
    ),
)
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def redact_pii(text: str) -> str:
    normalized = text.translate(_DEVANAGARI_DIGITS)
    matches = sorted(
        (
            match.start(),
            match.end(),
            replacement,
        )
        for pattern, replacement in _PII_PATTERNS
        for match in pattern.finditer(normalized)
    )
    if not matches:
        return text

    parts: list[str] = []
    last_end = 0
    for start, end, replacement in matches:
        if start < last_end:
            continue
        parts.extend((text[last_end:start], replacement))
        last_end = end
    parts.append(text[last_end:])
    return "".join(parts)


def redact_nested(value: Any) -> Any:
    if isinstance(value, str):
        return redact_pii(value)
    if isinstance(value, list):
        return [redact_nested(item) for item in value]
    if isinstance(value, dict):
        return {key: redact_nested(item) for key, item in value.items()}
    return value


def contains_blocked_topic(text: str, blocked_topics: Iterable[str]) -> bool:
    normalized = text.casefold()
    return any(topic.strip() and topic.casefold() in normalized for topic in blocked_topics)


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def json_matches_schema(value: Any, schema: dict[str, Any]) -> bool:
    expected_type = schema.get("type")
    type_matches = {
        "object": lambda item: isinstance(item, dict),
        "array": lambda item: isinstance(item, list),
        "string": lambda item: isinstance(item, str),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
        "boolean": lambda item: isinstance(item, bool),
        "null": lambda item: item is None,
    }
    expected_types = expected_type if isinstance(expected_type, list) else [expected_type]
    valid_types = [
        type_matches[name]
        for name in expected_types
        if isinstance(name, str) and name in type_matches
    ]
    if valid_types and not any(check(value) for check in valid_types):
        return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    if isinstance(value, dict):
        required = schema.get("required", [])
        if any(key not in value for key in required):
            return False
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False and any(
            key not in properties for key in value
        ):
            return False
        if any(
            key in properties and not json_matches_schema(item, properties[key])
            for key, item in value.items()
        ):
            return False
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        if any(not json_matches_schema(item, schema["items"]) for item in value):
            return False
    return True


def response_schema(response_format: dict[str, Any] | None) -> dict[str, Any] | None:
    if not response_format:
        return None
    if response_format.get("type") == "json_object":
        return {"type": "object"}
    json_schema = response_format.get("json_schema")
    if response_format.get("type") == "json_schema" and isinstance(json_schema, dict):
        schema = json_schema.get("schema")
        if isinstance(schema, dict):
            return schema
    return None


def validate_json_response(
    content: str, schema: dict[str, Any]
) -> tuple[bool, Any | None]:
    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        return False, None
    return json_matches_schema(value, schema), value
