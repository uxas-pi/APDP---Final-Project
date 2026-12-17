"""Tests for Banu's fixtures in tests/mocks.py. If these fail, every scoring
and aggregation test built on the mocks is untrustworthy."""

from collections import Counter

import pytest

from core.types import ALL_SLOTS, CATEGORICAL_SLOTS, SlotPrediction
from tests.mocks import (
    agreeing_count,
    categorical_values,
    mock_key,
    mock_predictions,
)


def n_agreeing(preds, slot):
    key = mock_key()
    return sum(getattr(p, slot) == getattr(key, slot) for p in preds)


def test_key_fills_every_slot():
    key = mock_key()
    for slot in ALL_SLOTS:
        assert getattr(key, slot) not in (None, "", ())
    assert key.reasoning == ""


def test_categorical_values_come_from_the_type():
    for slot in CATEGORICAL_SLOTS:
        values = categorical_values(slot)
        assert len(values) >= 2
        assert getattr(mock_key(), slot) in values


@pytest.mark.parametrize("n", [1, 4, 16, 64, 128])
def test_returns_n_predictions(n):
    preds = mock_predictions(n, 0.5)
    assert len(preds) == n
    assert all(isinstance(p, SlotPrediction) for p in preds)


def test_full_agreement_matches_key():
    key = mock_key()
    for p in mock_predictions(16, 1.0):
        assert p.as_artifact() == key


def test_zero_agreement_matches_key_nowhere():
    for slot in ALL_SLOTS:
        assert n_agreeing(mock_predictions(16, 0.0), slot) == 0


@pytest.mark.parametrize("n,agreement", [(10, 0.3), (16, 0.75), (64, 0.5), (128, 0.1), (4, 0.5)])
def test_agreement_count_is_exact(n, agreement):
    preds = mock_predictions(n, agreement, seed=7)
    for slot in ALL_SLOTS:
        assert n_agreeing(preds, slot) == agreeing_count(n, agreement)


def test_rounding_halves_up():
    assert agreeing_count(1, 0.5) == 1
    assert agreeing_count(5, 0.5) == 3
    assert agreeing_count(10, 0.3) == 3


def test_per_slot_agreement():
    first, *rest = ALL_SLOTS
    preds = mock_predictions(20, {first: 0.25})
    assert n_agreeing(preds, first) == 5
    for slot in rest:  # unlisted slots default to full agreement
        assert n_agreeing(preds, slot) == 20


def test_spread_dissenters_differ_from_each_other():
    preds = mock_predictions(10, 0.0, dissent="spread")
    for slot in ALL_SLOTS:
        distinct = {repr(getattr(p, slot)) for p in preds}
        if slot in CATEGORICAL_SLOTS:  # limited by how many alternatives exist
            assert len(distinct) == min(10, len(categorical_values(slot)) - 1)
        else:
            assert len(distinct) == 10


def test_spread_categoricals_split_evenly():
    for slot in CATEGORICAL_SLOTS:
        alternatives = len(categorical_values(slot)) - 1
        n = alternatives * 3
        counts = Counter(getattr(p, slot) for p in mock_predictions(n, 0.0))
        assert set(counts.values()) == {3}


def test_bloc_dissenters_agree_with_each_other():
    preds = mock_predictions(10, 0.3, dissent="bloc")
    key = mock_key()
    for slot in ALL_SLOTS:
        wrong = {repr(getattr(p, slot)) for p in preds if getattr(p, slot) != getattr(key, slot)}
        assert len(wrong) == 1


def test_bloc_can_outvote_consensus():
    # 4 agree, 6 dissent as one bloc: a plurality vote must pick the bloc.
    slot = CATEGORICAL_SLOTS[0]
    counts = Counter(getattr(p, slot) for p in mock_predictions(10, 0.4, dissent="bloc"))
    winner, _ = counts.most_common(1)[0]
    assert winner != getattr(mock_key(), slot)


def test_deterministic_under_seed():
    assert mock_predictions(32, 0.5, seed=3) == mock_predictions(32, 0.5, seed=3)


def test_seed_changes_which_agents_agree():
    assert mock_predictions(32, 0.5, seed=1) != mock_predictions(32, 0.5, seed=2)


def test_reasoning_present_and_stripped_by_artifact():
    for p in mock_predictions(4, 0.5):
        assert p.reasoning
        assert p.as_artifact().reasoning == ""


def test_round_trips_through_dict():
    for p in mock_predictions(8, 0.5):
        assert SlotPrediction.from_dict(p.to_dict()) == p


@pytest.mark.parametrize("kwargs", [
    {"n": 0},
    {"n": 4, "agreement": 1.5},
    {"n": 4, "agreement": -0.1},
    {"n": 4, "agreement": {"not_a_slot": 0.5}},
    {"n": 4, "dissent": "chaos"},
])
def test_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        mock_predictions(**kwargs)
