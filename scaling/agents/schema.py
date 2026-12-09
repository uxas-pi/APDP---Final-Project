"""
REPLY PARSING AND VALIDATION. SHARED SET: byte-identical for all three of us.

Turns a model's text reply into a SlotPrediction, or raises SchemaError with a
reason the model can act on. The agent re-asks up to MAX_PARSE_RETRIES times;
a reply that is still unusable is a RECORDED FAILURE (NodeResult.error), never
a silent drop and never a guess at what the model meant.

Normalisation is deliberately narrow: case, spaces and hyphens in categorical
values, and the literal "null"/"none"/"n/a" for optional text. Anything beyond
that is rejected, because lenient parsing would quietly change what an agent
"said" and make the scaling signal depend on the parser.
"""

from __future__ import annotations

import json

from core.types import DIRECTIONS, OUTCOME_VALUES, SlotPrediction

MAX_PARSE_RETRIES = 3

REQUIRED_KEYS = (
    "primary_finding",
    "direction_of_effect",
    "primary_outcome_met",
    "mechanism_proposed",
    "null_or_negative_results",
    "authors_stated_limitation",
)

_NONE_WORDS = {"null", "none", "n/a", "na"}


class SchemaError(ValueError):
    """The reply cannot be turned into a SlotPrediction. The message says why,
    and is shown back to the model on a retry."""


def extract_json_object(text: str) -> dict:
    """The first JSON object in `text`, tolerating markdown fences and prose
    before or after it."""
    if not isinstance(text, str) or not text.strip():
        raise SchemaError("the reply was empty")
    s = text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else ""
        s = s.rsplit("```", 1)[0]
    decoder = json.JSONDecoder()
    start = s.find("{")
    while start != -1:
        try:
            obj, _end = decoder.raw_decode(s, start)
        except json.JSONDecodeError:
            start = s.find("{", start + 1)
            continue
        if isinstance(obj, dict):
            return obj
        start = s.find("{", start + 1)
    raise SchemaError("the reply did not contain a valid JSON object")


def _category(d: dict, key: str, allowed: tuple[str, ...]) -> str:
    v = d[key]
    if not isinstance(v, str):
        raise SchemaError(f'"{key}" must be a string, one of {list(allowed)}')
    norm = v.strip().lower().replace(" ", "_").replace("-", "_")
    if norm not in allowed:
        raise SchemaError(f'"{key}" is {v!r}; it must be one of {list(allowed)}')
    return norm


def _optional_text(d: dict, key: str) -> str | None:
    v = d[key]
    if v is None:
        return None
    if not isinstance(v, str):
        raise SchemaError(f'"{key}" must be text or null')
    v = v.strip()
    return None if not v or v.lower() in _NONE_WORDS else v


def parse_prediction(text: str) -> SlotPrediction:
    """Parse and validate one reply. Raises SchemaError."""
    d = extract_json_object(text)
    missing = [k for k in REQUIRED_KEYS if k not in d]
    if missing:
        raise SchemaError(f"missing key(s): {', '.join(missing)}")

    finding = d["primary_finding"]
    if not isinstance(finding, str) or not finding.strip():
        raise SchemaError('"primary_finding" must be non-empty text')

    nulls = d["null_or_negative_results"]
    if nulls is None:
        nulls = []
    if not isinstance(nulls, list) or not all(isinstance(x, str) for x in nulls):
        raise SchemaError('"null_or_negative_results" must be a list of strings')

    reasoning = d.get("reasoning", "")
    if reasoning is None:
        reasoning = ""
    if not isinstance(reasoning, str):
        raise SchemaError('"reasoning" must be text')

    return SlotPrediction(
        primary_finding=finding.strip(),
        direction_of_effect=_category(d, "direction_of_effect", DIRECTIONS),
        primary_outcome_met=_category(d, "primary_outcome_met", OUTCOME_VALUES),
        mechanism_proposed=_optional_text(d, "mechanism_proposed"),
        null_or_negative_results=tuple(x.strip() for x in nulls if x.strip()),
        authors_stated_limitation=_optional_text(d, "authors_stated_limitation"),
        reasoning=reasoning.strip(),
    )
