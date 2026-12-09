"""Tests for the rule-based aggregator (PIPELINE_SPEC.md Stage 4)."""

from __future__ import annotations

import pytest

from core.types import SlotPrediction
from orchestration.aggregate import MIN_SUPPORT, Aggregator


def make(direction="increase", hypothesis="yes", finding="a finding",
         nulls=(), mechanism=None, unexpected=None, reasoning="PRIVATE"):
    return SlotPrediction(
        primary_finding=finding,
        direction_of_effect=direction,
        primary_outcome_met=hypothesis,
        mechanism_proposed=mechanism,
        null_or_negative_results=tuple(nulls),
        authors_stated_limitation=unexpected,
        reasoning=reasoning,
    )


@pytest.fixture
def aggregator() -> Aggregator:
    return Aggregator()


# ------------------------------------------------------------- categoricals

def test_plurality_wins(aggregator):
    preds = (make(direction="increase"), make(direction="increase"),
             make(direction="decrease"))
    merged, stats = aggregator.combine(preds)
    assert merged.direction_of_effect == "increase"
    assert stats["categorical"]["direction_of_effect"]["distribution"] == {"increase": 2, "decrease": 1}
    assert stats["categorical"]["direction_of_effect"]["winner_share"] == pytest.approx(2 / 3)


def test_tie_goes_to_the_first_in_input_order(aggregator):
    """The runner sorts by in-degree then seed, so first means most connected,
    lowest seed - the spec's tie-break, expressed as ordering."""
    merged, _ = aggregator.combine((make(direction="decrease"), make(direction="increase")))
    assert merged.direction_of_effect == "decrease"

    flipped, _ = aggregator.combine((make(direction="increase"), make(direction="decrease")))
    assert flipped.direction_of_effect == "increase"


def test_unanimity_is_reported(aggregator):
    _, stats = aggregator.combine(tuple(make(direction="mixed") for _ in range(5)))
    assert stats["categorical"]["direction_of_effect"]["unanimous"] is True
    assert stats["categorical"]["direction_of_effect"]["winner_share"] == 1.0


def test_vote_distribution_is_kept_because_spread_is_itself_a_result(aggregator):
    preds = tuple(make(direction=d) for d in
                  ["increase", "decrease", "no_change", "mixed", "increase"])
    _, stats = aggregator.combine(preds)
    assert sum(stats["categorical"]["direction_of_effect"]["distribution"].values()) == 5


# ------------------------------------------------------------------- lists

def test_union_then_drop_below_support(aggregator):
    """At n=10 the floor is 2 agents, so a lone claim is dropped."""
    preds = tuple(
        make(nulls=["shared finding"] + ([f"unique {i}"] if i == 0 else []))
        for i in range(10)
    )
    merged, stats = aggregator.combine(preds)
    assert "shared finding" in merged.null_or_negative_results
    assert not any(m.startswith("unique") for m in merged.null_or_negative_results)
    assert stats["list"]["null_or_negative_results"]["dropped_below_support"] == 1


def test_support_floor_is_inert_at_n_equals_four(aggregator):
    """MIN_SUPPORT * 4 = 0.8, so one agent out of four is already enough.
    Worth knowing when reading n=4 rows: nothing is ever filtered there."""
    preds = tuple(make(nulls=[f"only agent {i} said this"]) for i in range(4))
    merged, stats = aggregator.combine(preds)
    assert len(merged.null_or_negative_results) == 4
    assert stats["list"]["null_or_negative_results"]["dropped_below_support"] == 0
    assert MIN_SUPPORT * 4 < 1


def test_duplicate_entries_from_one_agent_count_once(aggregator):
    preds = (make(nulls=["same", "same", "SAME"]), make(nulls=["other"]),
             make(nulls=["other"]), make(nulls=["other"]), make(nulls=["other"]))
    _, stats = aggregator.combine(preds)
    assert stats["list"]["null_or_negative_results"]["support"]["same"] == 1


def test_entries_are_matched_case_and_whitespace_insensitively(aggregator):
    preds = (make(nulls=["No   Weight Change"]), make(nulls=["no weight change"]))
    _, stats = aggregator.combine(preds)
    assert stats["list"]["null_or_negative_results"]["proposed"] == 1


# --------------------------------------------------------------- free text

def test_largest_cluster_medoid_is_returned(aggregator):
    preds = (
        make(finding="the drug lowered blood glucose in mice"),
        make(finding="the drug reduced blood glucose in mice"),
        make(finding="the drug decreased blood glucose in the mice"),
        make(finding="no effect was seen on tumour growth at all"),
    )
    merged, stats = aggregator.combine(preds)
    assert "glucose" in merged.primary_finding
    assert stats["free_text"]["primary_finding"]["largest_cluster"] == 3
    assert stats["free_text"]["primary_finding"]["agreement"] == pytest.approx(0.75)


def test_cluster_count_and_silhouette_are_reported(aggregator):
    preds = (make(finding="alpha beta gamma delta"), make(finding="alpha beta gamma delta"),
             make(finding="completely different words here"))
    _, stats = aggregator.combine(preds)
    free = stats["free_text"]["primary_finding"]
    assert free["n_clusters"] == 2
    assert free["silhouette"] is not None


def test_silhouette_is_none_when_undefined(aggregator):
    """One cluster means there is no other cluster to separate from. None says
    'not measurable', which 0.0 would not."""
    preds = tuple(make(finding="identical text") for _ in range(3))
    _, stats = aggregator.combine(preds)
    assert stats["free_text"]["primary_finding"]["n_clusters"] == 1
    assert stats["free_text"]["primary_finding"]["silhouette"] is None


def test_optional_slots_may_be_absent_everywhere(aggregator):
    merged, stats = aggregator.combine(tuple(make(mechanism=None) for _ in range(3)))
    assert merged.mechanism_proposed is None
    assert stats["free_text"]["mechanism_proposed"]["n_present"] == 0


# ------------------------------------------------------------- invariants

def test_result_carries_no_reasoning(aggregator):
    """An aggregate has no private reasoning, and an empty one keeps
    as_artifact() a no-op."""
    merged, _ = aggregator.combine((make(reasoning="SECRET A"), make(reasoning="SECRET B")))
    assert merged.reasoning == ""
    assert merged.as_artifact() == merged


def test_deterministic(aggregator):
    preds = tuple(make(direction=d, finding=f"finding {i}")
                  for i, d in enumerate(["increase", "decrease", "increase"]))
    first, first_stats = aggregator.combine(preds)
    second, second_stats = aggregator.combine(preds)
    assert first == second
    assert first_stats == second_stats


def test_single_prediction_passes_through(aggregator):
    only = make(direction="mixed", finding="just the one", nulls=["a"])
    merged, stats = aggregator.combine((only,))
    assert merged.direction_of_effect == "mixed"
    assert merged.primary_finding == "just the one"
    assert stats["n_agents"] == 1


def test_empty_input_is_an_error(aggregator):
    with pytest.raises(ValueError):
        aggregator.combine(())


def test_no_llm_is_reachable_from_this_module():
    """Aggregation must stay rule-based: an LLM aggregator would make its own
    capability a confound with n, which is the variable under study."""
    import orchestration.aggregate as module

    source = module.__file__
    with open(source, encoding="utf-8") as handle:
        text = handle.read().lower()
    for forbidden in ("openai", "import requests", "httpx", "aiohttp", "base_url"):
        assert forbidden not in text, f"aggregate.py must not reference {forbidden}"
