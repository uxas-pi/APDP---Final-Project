"""agents/schema.py: what is accepted, what is normalised, what is refused."""

from __future__ import annotations

import json

import pytest

from agents.prompt import REPLY_KEYS
from agents.schema import REQUIRED_KEYS, SchemaError, extract_json_object, parse_prediction
from core.types import ALL_SLOTS, DIRECTIONS, OUTCOME_VALUES


def reply(**over) -> dict:
    d = {
        "primary_finding": "Compound X lowered fasting glucose versus vehicle.",
        "direction_of_effect": "decrease",
        "primary_outcome_met": "yes",
        "mechanism_proposed": "GLP-1 receptor agonism.",
        "null_or_negative_results": ["Body weight did not change."],
        "authors_stated_limitation": "Short treatment duration.",
        "reasoning": "The design is a glucose-lowering test.",
    }
    d.update(over)
    return d


def parse(d) -> object:
    return parse_prediction(json.dumps(d))


def test_reply_keys_cover_every_slot_plus_reasoning():
    assert set(REPLY_KEYS) == set(ALL_SLOTS) | {"reasoning"}
    assert set(REQUIRED_KEYS) == set(ALL_SLOTS)


def test_valid_reply_parses():
    p = parse(reply())
    assert p.direction_of_effect == "decrease" and p.primary_outcome_met == "yes"
    assert p.null_or_negative_results == ("Body weight did not change.",)
    assert p.reasoning.startswith("The design")


def test_every_allowed_categorical_value_is_accepted():
    for v in DIRECTIONS:
        assert parse(reply(direction_of_effect=v)).direction_of_effect == v
    for v in OUTCOME_VALUES:
        assert parse(reply(primary_outcome_met=v)).primary_outcome_met == v


@pytest.mark.parametrize("raw,want", [
    ("Decrease", "decrease"), (" INCREASE ", "increase"), ("no change", "no_change"),
    ("no-change", "no_change"), ("Not Applicable", "not_applicable"),
])
def test_direction_is_normalised(raw, want):
    assert parse(reply(direction_of_effect=raw)).direction_of_effect == want


@pytest.mark.parametrize("bad", ["up", "reduced", "", "increase/decrease", None, 3])
def test_bad_direction_is_refused(bad):
    with pytest.raises(SchemaError):
        parse(reply(direction_of_effect=bad))


@pytest.mark.parametrize("bad", ["maybe", "true", "", None, True])
def test_bad_outcome_is_refused(bad):
    with pytest.raises(SchemaError):
        parse(reply(primary_outcome_met=bad))


@pytest.mark.parametrize("raw", [None, "", "  ", "null", "None", "N/A"])
def test_optional_text_becomes_none(raw):
    p = parse(reply(mechanism_proposed=raw, authors_stated_limitation=raw))
    assert p.mechanism_proposed is None and p.authors_stated_limitation is None


def test_optional_text_must_be_text():
    with pytest.raises(SchemaError):
        parse(reply(mechanism_proposed=["a"]))


def test_null_results_none_and_empty_are_an_empty_tuple():
    assert parse(reply(null_or_negative_results=None)).null_or_negative_results == ()
    assert parse(reply(null_or_negative_results=[])).null_or_negative_results == ()


def test_null_results_drops_blank_items_and_strips():
    p = parse(reply(null_or_negative_results=["  a  ", "", "  "]))
    assert p.null_or_negative_results == ("a",)


@pytest.mark.parametrize("bad", ["a single string", [1, 2], [["nested"]], {"a": 1}])
def test_null_results_must_be_a_list_of_strings(bad):
    with pytest.raises(SchemaError):
        parse(reply(null_or_negative_results=bad))


@pytest.mark.parametrize("bad", ["", "   ", None, 5])
def test_primary_finding_must_be_real_text(bad):
    with pytest.raises(SchemaError):
        parse(reply(primary_finding=bad))


@pytest.mark.parametrize("key", REQUIRED_KEYS)
def test_missing_required_key_is_named_in_the_error(key):
    d = reply()
    del d[key]
    with pytest.raises(SchemaError, match=key):
        parse(d)


def test_reasoning_is_optional():
    d = reply()
    del d["reasoning"]
    assert parse(d).reasoning == ""
    assert parse(reply(reasoning=None)).reasoning == ""


def test_extra_keys_are_ignored():
    assert parse(reply(confidence="high")).direction_of_effect == "decrease"


# ---------------------------------------------------------------- extraction

def test_markdown_fence_is_tolerated():
    text = "```json\n" + json.dumps(reply()) + "\n```"
    assert parse_prediction(text).primary_outcome_met == "yes"


def test_bare_fence_is_tolerated():
    assert parse_prediction("```\n" + json.dumps(reply()) + "\n```").primary_outcome_met == "yes"


def test_prose_around_the_object_is_tolerated():
    text = "Here is my prediction:\n" + json.dumps(reply()) + "\nHope that helps."
    assert parse_prediction(text).primary_outcome_met == "yes"


def test_first_object_wins_and_braces_in_prose_do_not_break_it():
    text = "Note {not json} then " + json.dumps(reply())
    assert parse_prediction(text).direction_of_effect == "decrease"


@pytest.mark.parametrize("bad", ["", "   ", "no json here", "{", '{"a": ', "[1, 2, 3]", "null", None])
def test_unparseable_replies_are_refused(bad):
    with pytest.raises(SchemaError):
        parse_prediction(bad)


def test_truncated_json_is_refused():
    with pytest.raises(SchemaError):
        parse_prediction(json.dumps(reply())[:-15])


def test_extract_returns_a_dict():
    assert extract_json_object('{"a": 1}') == {"a": 1}
