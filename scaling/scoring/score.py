"""
Score one prediction against one key. Every slot ends up in [0, 1].

    categorical  exact match                          (compare.exact_match)
    list         F1 over semantically matched items   (compare + judge.match)
    free text    LLM judge grade, `repeats` times     (judge.grade)

Lists: items equal after normalisation are paired first, for free; only the
leftover items go to the judge, which pairs those that state the same finding
in other words. If nothing is left on one side the judge is not called. Both
lists empty scores 1.0, exactly one empty scores 0.0.

Free text: absent (None or blank) on either side never reaches the judge:
both absent scores 1.0, one absent scores 0.0.

Every judge call is made `repeats` times with seeds seed+0, seed+1, ... At
temperature 0 the repeats should agree; how often they do not is the judge's
self-consistency, which calibration reports. A repeat that fails is
recorded, excluded from the mean, and counted.

`overall` is the unweighted mean of the slot scores. It is a convenience;
the analysis can weight slots however it likes from the per-slot scores.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import pathlib

from core.types import CATEGORICAL_SLOTS, FREE_TEXT_SLOTS, LIST_SLOTS, SlotPrediction
from metrics.manifest import normalised_digest

from .compare import dedupe, exact_match, exact_pairs, f1_from_matches
from .judge import Judge, Verdict
from .loader import Key

_HERE = pathlib.Path(__file__).resolve().parent
JUDGE_FILES = ("compare.py", "judge.py", "score.py", "loader.py")

SCORE_NAME = "score.json"

# score.json keys. A cell is scored iff score.json exists; merge_results.py
# will read these, so they are fixed the same way MANIFEST_FIELDS is.
SCORE_FIELDS = (
    "cell", "run_id", "prediction_sha256", "key_sha256",
    # whether the key is ground truth: False means a MODEL DRAFT, and the
    # score is not a benchmark score (dataset CLAUDE.md, rule 5)
    "key_annotator", "key_human_verified",
    "judge_model", "judge_sha256", "judge_temperature", "repeats", "seed",
    "result", "started_at", "ended_at",
)
RESULT_FIELDS = ("slots", "overall", "judge")


def validate_score(s: dict) -> None:
    for label, d, wanted in (("score", s, SCORE_FIELDS),
                             ("score.result", s.get("result"), RESULT_FIELDS)):
        if not isinstance(d, dict):
            raise ValueError(f"{label} must be a dict")
        missing = [k for k in wanted if k not in d]
        extra = [k for k in d if k not in wanted]
        if missing or extra:
            raise ValueError(f"{label}: missing {missing}, unexpected {extra}")
    if not isinstance(s["key_human_verified"], bool):
        raise ValueError("key_human_verified must be true or false")
    json.dumps(s, allow_nan=False)


def judge_sha256(scoring_config: dict) -> str:
    """Digest of everything that decides a score: the scoring code (including
    how evidence is built) and the `scoring` block of experiment.yaml.
    Recorded in every score.json so scores from different judges never mix."""
    h = hashlib.sha256()
    for name in JUDGE_FILES:
        h.update(f"{name}:{normalised_digest(_HERE / name)}\n".encode())
    h.update(json.dumps(scoring_config, sort_keys=True).encode())
    return h.hexdigest()


def _absent(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def _mean(xs: list[float | None]) -> float | None:
    ok = [x for x in xs if x is not None]
    return sum(ok) / len(ok) if ok else None


async def _repeat(call, repeats: int, seed: int, sem: asyncio.Semaphore | None) -> list[Verdict]:
    async def one(i: int) -> Verdict:
        if sem is None:
            return await call(seed + i)
        async with sem:
            return await call(seed + i)
    return list(await asyncio.gather(*(one(i) for i in range(repeats))))


async def _free_text(slot: str, pred: SlotPrediction, key: Key, judge: Judge,
                     repeats: int, seed: int, sem) -> tuple[dict, list[Verdict]]:
    p, r = getattr(pred, slot), getattr(key.slots, slot)
    if _absent(p) and _absent(r):
        return {"method": "both_absent", "scores": [1.0], "score": 1.0}, []
    if _absent(p) or _absent(r):
        return {"method": "one_absent", "scores": [0.0], "score": 0.0}, []

    verdicts = await _repeat(
        lambda s: judge.grade(slot, p, r, key.evidence_for(slot), s), repeats, seed, sem)
    scores = [v.score for v in verdicts]
    return {
        "method": "llm_judge",
        "scores": scores,
        "score": _mean(scores),
        "replies": [v.raw for v in verdicts],
        "errors": [v.error for v in verdicts if v.error],
    }, verdicts


async def _list(slot: str, pred: SlotPrediction, key: Key, judge: Judge,
                repeats: int, seed: int, sem) -> tuple[dict, list[Verdict]]:
    p, r = dedupe(getattr(pred, slot)), dedupe(getattr(key.slots, slot))
    if not p or not r:
        f = f1_from_matches(0, len(p), len(r))
        method = "both_absent" if not p and not r else "one_absent"
        return {"method": method, "scores": [f["f1"]], "score": f["f1"], "detail": [f]}, []

    exact = exact_pairs(p, r)
    done_p, done_r = {i for i, _ in exact}, {j for _, j in exact}
    left_p = [i for i in range(len(p)) if i not in done_p]
    left_r = [j for j in range(len(r)) if j not in done_r]
    if not left_p or not left_r:
        f = f1_from_matches(len(exact), len(p), len(r))
        return {"method": "exact_items", "scores": [f["f1"]], "score": f["f1"],
                "exact_pairs": exact, "detail": [f]}, []

    verdicts = await _repeat(
        lambda s: judge.match(slot, [p[i] for i in left_p], [r[j] for j in left_r],
                              key.evidence_for(slot), s), repeats, seed, sem)
    scores, details, pairs_per_repeat = [], [], []
    for v in verdicts:
        if v.pairs is None:
            scores.append(None)
            details.append(None)
            pairs_per_repeat.append(None)
            continue
        # translate the judge's indices (into the leftovers) back to full lists
        judged = [(left_p[i], left_r[j]) for i, j in v.pairs]
        f = f1_from_matches(len(exact) + len(judged), len(p), len(r))
        scores.append(f["f1"])
        details.append(f)
        pairs_per_repeat.append(judged)
    return {
        "method": "semantic_items",
        "scores": scores,
        "score": _mean(scores),
        "exact_pairs": exact,
        "judged_pairs": pairs_per_repeat,
        "detail": details,
        "replies": [v.raw for v in verdicts],
        "errors": [v.error for v in verdicts if v.error],
    }, verdicts


async def score_prediction(pred: SlotPrediction, key: Key, judge: Judge, *,
                           repeats: int = 1, seed: int = 0,
                           sem: asyncio.Semaphore | None = None) -> dict:
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    slots: dict[str, dict] = {}

    for s in CATEGORICAL_SLOTS:
        v = exact_match(getattr(pred, s), getattr(key.slots, s))
        slots[s] = {"method": "exact", "scores": [v], "score": v,
                    "predicted": getattr(pred, s), "reference": getattr(key.slots, s)}

    judged = [(s, _list) for s in LIST_SLOTS] + [(s, _free_text) for s in FREE_TEXT_SLOTS]
    results = await asyncio.gather(*(
        fn(s, pred, key, judge, repeats, seed, sem) for s, fn in judged))
    verdicts: list[Verdict] = []
    for (s, _), (entry, vs) in zip(judged, results):
        slots[s] = entry
        verdicts.extend(vs)

    return {
        "slots": slots,
        "overall": _mean([e["score"] for e in slots.values()]),
        "judge": {
            "name": judge.name,
            "calls": sum(v.attempts for v in verdicts),
            "failures": sum(v.failed for v in verdicts),
            "prompt_tokens": sum(v.prompt_tokens for v in verdicts),
            "completion_tokens": sum(v.completion_tokens for v in verdicts),
            "latency_ms": sum(v.latency_ms for v in verdicts),
        },
    }
