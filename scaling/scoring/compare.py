"""
Deterministic slot comparisons. No model, no randomness, no I/O.

    categorical slots  exact match            -> 1.0 or 0.0
    list slots         F1 over matched items  -> [0, 1]

List slots are matched SEMANTICALLY (scoring/score.py): items that are equal
after normalisation are paired here, for free; whatever is left goes to the
LLM judge, which pairs items that state the same finding in other words.
Exact matching alone is not enough for this dataset: null_or_negative_results items are
full sentences (median 4 per paper), which an agent will never reproduce
verbatim, so an exact-only F1 would be ~0 everywhere.

Pairing is one-to-one: each predicted item counts for at most one reference
item and vice versa, so repeating a correct item cannot inflate the score.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_SPACE = re.compile(r"\s+")
_TRAILING = re.compile(r"[\s.;,:!]+$")


def normalise(text: str) -> str:
    return _TRAILING.sub("", _SPACE.sub(" ", text.casefold())).strip()


def exact_match(predicted, reference) -> float:
    return 1.0 if predicted == reference else 0.0


def dedupe(items: Iterable[str]) -> list[str]:
    """Drop blank items and items that duplicate an earlier one after
    normalisation. Keeps the first original wording, in order."""
    seen, out = set(), []
    for x in items:
        k = normalise(x)
        if k and k not in seen:
            seen.add(k)
            out.append(x)
    return out


def exact_pairs(predicted: list[str], reference: list[str]) -> list[tuple[int, int]]:
    """One-to-one (predicted index, reference index) pairs of items that are
    equal after normalisation."""
    ref_index = {}
    for j, r in enumerate(reference):
        ref_index.setdefault(normalise(r), j)
    pairs, used = [], set()
    for i, p in enumerate(predicted):
        j = ref_index.get(normalise(p))
        if j is not None and j not in used:
            used.add(j)
            pairs.append((i, j))
    return pairs


def one_to_one(pairs: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Keep the first pair for each predicted and each reference index."""
    used_p, used_r, out = set(), set(), []
    for i, j in pairs:
        if i not in used_p and j not in used_r:
            used_p.add(i)
            used_r.add(j)
            out.append((i, j))
    return out


def f1_from_matches(tp: int, n_pred: int, n_ref: int) -> dict:
    """F1 with the empty cases made explicit:

    both empty           1.0  -- correctly predicted "no null results"
    one empty            0.0
    otherwise            2PR / (P + R)
    """
    if n_pred == 0 and n_ref == 0:
        return {"f1": 1.0, "precision": 1.0, "recall": 1.0, "tp": 0, "n_pred": 0, "n_ref": 0}
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_ref if n_ref else 0.0
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"f1": f1, "precision": precision, "recall": recall,
            "tp": tp, "n_pred": n_pred, "n_ref": n_ref}


def set_f1(predicted: Iterable[str], reference: Iterable[str]) -> dict:
    """Exact-only F1 (normalised). The deterministic floor of the semantic
    score, and what the scorer uses when nothing is left for the judge."""
    p, r = dedupe(predicted), dedupe(reference)
    return f1_from_matches(len(exact_pairs(p, r)), len(p), len(r))
