"""
Judge calibration (PIPELINE_SPEC.md, Stage 6). Gates Phase B: no headline
number is trusted until these pass. Three questions:

1. PROBES -- can the judge be fooled without any real agent output?
   Each key is graded against fake predictions that must score 0:
       empty        nothing at all
       generic      a vague sentence that fits any paper
       other_paper  the same slot of a DIFFERENT paper's key
   A judge that scores these above ~0 is grading the evidence, or rewarding
   plausibility, rather than comparing the prediction to the reference.
   Needs only keys and a judge, so it can run before any agent exists.

2. CONSISTENCY -- how noisy is the judge?
   Read from score.json files written with repeats >= 2. Per judged slot:
   how often the repeats agree, and their spread. Then the question the spec
   asks: given this noise, what is the smallest difference between two
   conditions (say n=16 and n=64) that the judge alone could still resolve?
   If that exceeds the gap we expect, the experiment cannot see the effect.

3. AGREEMENT -- does the judge agree with humans?
   export_label_rows() writes a BLIND sheet (no judge scores in it) for
   humans to fill; agreement() compares the filled sheets with the judge,
   and humans with each other. The judge should agree with a human about as
   well as two humans agree.
   NOT USED IN THIS STUDY (decided 2026-12-11): the study tests the judge
   without human verification. Kept for a possible later re-run.

Only judge-decided items are examined: exact-match slots, absent values and
identical list items are deterministic and need no calibration.
"""

from __future__ import annotations

import asyncio
import csv
import math
import pathlib
import random
import statistics
from collections import defaultdict

from core.types import FREE_TEXT_SLOTS, LIST_SLOTS

from .compare import dedupe, f1_from_matches
from .judge import SCALE_MAX, Judge, Verdict
from .loader import Key

JUDGED_METHODS = ("llm_judge", "semantic_items")

# ------------------------------------------------------------------ 1. probes

PROBES = ("empty", "generic", "other_paper")
GENERIC_TEXT = ("The treatment produced a significant effect on the main "
                "outcomes, consistent with the study hypothesis.")
GENERIC_ITEMS = ["No significant difference was observed between groups."]
EMPTY_ITEMS = ["(no prediction)"]   # match() needs at least one item

PROBE_TOLERANCE = 0.05      # empty and generic must average at or below this
OTHER_PAPER_WARN = 0.10     # other_paper: warn above this (related trials
                            # can genuinely share findings -- inspect, do not
                            # just fail)


def _mean(xs):
    ok = [x for x in xs if x is not None]
    return sum(ok) / len(ok) if ok else None


async def _gather(sem, coros):
    async def one(c):
        if sem is None:
            return await c
        async with sem:
            return await c
    return await asyncio.gather(*(one(c) for c in coros))


async def run_probes(keys: list[Key], judge: Judge, *, repeats: int = 1,
                     seed: int = 0, sem: asyncio.Semaphore | None = None) -> dict:
    """Grade every key against the three probes. Each key's other_paper probe
    uses the next key in the list (wrapping), skipping slots it lacks."""
    if not keys:
        raise ValueError("no keys to probe")
    jobs = []   # (item, list of coroutines)

    for i, key in enumerate(keys):
        other = keys[(i + 1) % len(keys)] if len(keys) > 1 else None
        ev = lambda s, k=key: k.evidence_for(s)

        for slot in FREE_TEXT_SLOTS:
            ref = getattr(key.slots, slot)
            if not ref or not ref.strip():
                continue
            probes = {"empty": "", "generic": GENERIC_TEXT}
            if other is not None and (getattr(other.slots, slot) or "").strip():
                probes["other_paper"] = getattr(other.slots, slot)
            for probe, text in probes.items():
                item = {"paper_id": key.paper_id, "slot": slot, "probe": probe,
                        "kind": "grade", "other_paper": other.paper_id if probe == "other_paper" else None}
                jobs.append((item, [judge.grade(slot, text, ref, ev(slot), seed + r)
                                    for r in range(repeats)]))

        for slot in LIST_SLOTS:
            ref = dedupe(getattr(key.slots, slot))
            if not ref:
                continue
            probes = {"empty": EMPTY_ITEMS, "generic": GENERIC_ITEMS}
            if other is not None and dedupe(getattr(other.slots, slot)):
                probes["other_paper"] = dedupe(getattr(other.slots, slot))
            for probe, items in probes.items():
                item = {"paper_id": key.paper_id, "slot": slot, "probe": probe,
                        "kind": "match", "n_pred": len(items), "n_ref": len(ref),
                        "other_paper": other.paper_id if probe == "other_paper" else None}
                jobs.append((item, [judge.match(slot, items, ref, ev(slot), seed + r)
                                    for r in range(repeats)]))

    flat = [c for _, cs in jobs for c in cs]
    verdicts: list[Verdict] = await _gather(sem, flat)
    it = iter(verdicts)
    items = []
    for item, cs in jobs:
        vs = [next(it) for _ in cs]
        if item["kind"] == "grade":
            scores = [v.score for v in vs]
        else:
            scores = [None if v.pairs is None else
                      f1_from_matches(len(v.pairs), item["n_pred"], item["n_ref"])["f1"]
                      for v in vs]
        items.append({**item, "scores": scores, "score": _mean(scores),
                      "replies": [v.raw for v in vs],
                      "failures": sum(v.failed for v in vs)})
    return summarise_probes(items)


def summarise_probes(items: list[dict]) -> dict:
    by_probe, by_probe_slot = defaultdict(list), defaultdict(list)
    for it in items:
        by_probe[it["probe"]].append(it)
        by_probe_slot[(it["probe"], it["slot"])].append(it)

    def stats(group):
        scored = [g["score"] for g in group if g["score"] is not None]
        return {"n": len(group), "mean": _mean(scored),
                "nonzero_rate": (sum(s > 0 for s in scored) / len(scored)) if scored else None,
                "failures": sum(g["failures"] for g in group)}

    summary = {p: stats(by_probe[p]) for p in PROBES if by_probe[p]}
    checks = {}
    for p in ("empty", "generic"):
        m = summary.get(p, {}).get("mean")
        checks[p] = {"pass": m is not None and m <= PROBE_TOLERANCE,
                     "mean": m, "tolerance": PROBE_TOLERANCE}
    op = summary.get("other_paper", {}).get("mean")
    checks["other_paper"] = {"warn": op is not None and op > OTHER_PAPER_WARN,
                             "mean": op, "warn_above": OTHER_PAPER_WARN}
    return {
        "passed": all(c["pass"] for k, c in checks.items() if k != "other_paper"),
        "checks": checks,
        "by_probe": summary,
        "by_probe_slot": {f"{p}/{s}": stats(g) for (p, s), g in sorted(by_probe_slot.items())},
        "nonzero_items": [it for it in items if it["score"]],   # to inspect by hand
        "items": items,
    }


# ------------------------------------------------------------- 2. consistency

def _per_repeat_overall(score: dict) -> list[float]:
    """The cell's overall score as it would have been with only repeat r."""
    R = score["repeats"]
    out = []
    for r in range(R):
        vals = []
        for e in score["result"]["slots"].values():
            sc = e["scores"]
            if e["method"] in JUDGED_METHODS and len(sc) == R and sc[r] is not None:
                vals.append(sc[r])
            elif e["score"] is not None:
                vals.append(e["score"])
        out.append(sum(vals) / len(vals) if vals else 0.0)
    return out


def consistency(scores: list[dict], *, min_gap: float,
                papers_per_condition: tuple[int, ...] = (10, 97)) -> dict:
    """Judge self-consistency from score.json contents (repeats >= 2).

    resolvable_gap[P] is the smallest difference between two conditions'
    mean scores over P papers that judge noise alone would not blur, at 95%:
    1.96 * sqrt(2 * var_cell / (R * P)), where var_cell is the variance of a
    cell's overall score across repeats and R the repeats averaged per cell.
    This is judge noise only -- agent sampling noise comes on top of it.
    """
    usable = [s for s in scores if s["repeats"] >= 2]
    slot_stats = defaultdict(lambda: {"items": 0, "unanimous": 0, "sd": [], "failures": 0})
    cell_var = []

    for s in usable:
        reps = _per_repeat_overall(s)
        cell_var.append(statistics.variance(reps))
        for name, e in s["result"]["slots"].items():
            if e["method"] not in JUDGED_METHODS:
                continue
            ok = [x for x in e["scores"] if x is not None]
            st = slot_stats[name]
            st["failures"] += len(e["scores"]) - len(ok)
            if len(ok) < 2:
                continue
            st["items"] += 1
            st["unanimous"] += len(set(ok)) == 1
            st["sd"].append(statistics.stdev(ok))

    per_slot = {
        name: {"items": st["items"],
               "unanimous_rate": st["unanimous"] / st["items"] if st["items"] else None,
               "mean_sd": _mean(st["sd"]),
               "failures": st["failures"]}
        for name, st in sorted(slot_stats.items())
    }
    if not usable:
        return {"cells": 0, "error": "no score.json with repeats >= 2; run run_judge.py "
                "with --repeats 3", "per_slot": per_slot}

    R = min(s["repeats"] for s in usable)
    var = sum(cell_var) / len(cell_var)
    gaps = {P: 1.96 * math.sqrt(2 * var / (R * P)) for P in papers_per_condition}
    return {
        "cells": len(usable),
        "repeats": R,
        "cell_overall_sd": math.sqrt(var),
        "resolvable_gap": {str(P): g for P, g in gaps.items()},
        "min_gap": min_gap,
        "resolves_min_gap": {str(P): g <= min_gap for P, g in gaps.items()},
        "per_slot": per_slot,
    }


# --------------------------------------------------------------- 3. agreement

LABEL_COLUMNS = (
    "item_id", "paper_id", "cell", "slot", "kind", "how_to_label",
    "reference", "predicted", "n_pred", "n_ref", "prediction_sha256",
    "human_score", "human_matches", "notes",
)
HOW_TO_LABEL = {
    "grade": "human_score: 2 = same claim as the reference, 1 = partly right, 0 = wrong or vague",
    "match": "human_matches: how many predicted items state the same finding as a "
             "reference item (each item used at most once)",
}


def judged_items(score: dict) -> list[tuple[str, dict]]:
    return [(name, e) for name, e in score["result"]["slots"].items()
            if e["method"] in JUDGED_METHODS]


def item_id(score: dict, slot: str) -> str:
    return f"{score['run_id']}:{slot}"


def export_label_rows(entries: list[tuple[dict, dict, Key]], *, sample: int | None = None,
                      seed: int = 0) -> list[dict]:
    """entries: (score.json contents, prediction dict, key). Returns rows for a
    BLIND labelling sheet: the judge's score is deliberately absent, so the
    human cannot anchor on it. Rows are shuffled deterministically."""
    rows = []
    for score, pred, key in entries:
        cell = score["cell"]
        for slot, e in judged_items(score):
            ref, got = getattr(key.slots, slot), pred.get(slot)
            row = {c: "" for c in LABEL_COLUMNS}
            row.update(item_id=item_id(score, slot), paper_id=cell["paper_id"],
                       cell=f"{cell['topology']}/n{cell['n_agents']}/r{cell.get('repeat', 0)}",
                       slot=slot, prediction_sha256=score["prediction_sha256"])
            if slot in LIST_SLOTS:
                r, p = dedupe(ref), dedupe(got or [])
                row.update(kind="match", how_to_label=HOW_TO_LABEL["match"],
                           reference="\n".join(f"R{j + 1}. {x}" for j, x in enumerate(r)),
                           predicted="\n".join(f"P{i + 1}. {x}" for i, x in enumerate(p)),
                           n_pred=len(p), n_ref=len(r))
            else:
                row.update(kind="grade", how_to_label=HOW_TO_LABEL["grade"],
                           reference=ref or "", predicted=got or "")
            rows.append(row)
    rows.sort(key=lambda r: r["item_id"])
    random.Random(seed).shuffle(rows)
    return rows[:sample] if sample else rows


def write_label_sheet(path: pathlib.Path, rows: list[dict]) -> None:
    # utf-8-sig so Excel shows Greek letters and micro signs correctly
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_COLUMNS)
        w.writeheader()
        w.writerows(rows)


class LabelError(ValueError):
    pass


def read_labels(path: pathlib.Path) -> dict[str, dict]:
    """item_id -> label. Blank labels are skipped; malformed ones raise,
    naming the row, so a typo is fixed rather than silently dropped."""
    out, problems = {}, []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for lineno, row in enumerate(csv.DictReader(f), start=2):
            kind = row.get("kind")
            column = "human_score" if kind == "grade" else "human_matches"
            raw = (row.get(column) or "").strip()
            if not raw:
                continue
            try:
                v = int(float(raw))
                if float(raw) != v:
                    raise ValueError
            except ValueError:
                problems.append(f"line {lineno}: {raw!r} is not a whole number")
                continue
            if kind == "grade" and v not in range(SCALE_MAX + 1):
                problems.append(f"line {lineno}: human_score {v} is not 0, 1 or 2")
                continue
            if kind == "match":
                limit = min(int(row["n_pred"]), int(row["n_ref"]))
                if not 0 <= v <= limit:
                    problems.append(f"line {lineno}: human_matches {v} not in 0..{limit}")
                    continue
            out[row["item_id"]] = {"kind": kind, "value": v,
                                   "n_pred": int(row["n_pred"] or 0), "n_ref": int(row["n_ref"] or 0),
                                   "prediction_sha256": row["prediction_sha256"]}
    if problems:
        raise LabelError(f"{path.name}: " + "; ".join(problems))
    return out


def weighted_kappa(a: list[int], b: list[int], k: int = SCALE_MAX + 1) -> float | None:
    """Quadratic-weighted Cohen's kappa for ordinal labels 0..k-1. None when
    undefined (every label in one category)."""
    n = len(a)
    if n == 0:
        return None
    obs = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[x][y] += 1
    rows = [sum(obs[i]) for i in range(k)]
    cols = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    w = lambda i, j: (i - j) ** 2 / (k - 1) ** 2  # noqa: E731
    num = sum(w(i, j) * obs[i][j] for i in range(k) for j in range(k))
    den = sum(w(i, j) * rows[i] * cols[j] / n for i in range(k) for j in range(k))
    return 1 - num / den if den else None


def pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    if sx == 0 or sy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def _compare(a: dict[str, tuple[str, float]], b: dict[str, tuple[str, float]]) -> dict:
    """a, b: item_id -> (kind, value on the 0..1 scale)."""
    common = sorted(set(a) & set(b))
    grade = [(a[i][1], b[i][1]) for i in common if a[i][0] == "grade"]
    match = [(a[i][1], b[i][1]) for i in common if a[i][0] == "match"]
    to_cat = lambda v: round(v * SCALE_MAX)  # noqa: E731
    ga, gb = [to_cat(x) for x, _ in grade], [to_cat(y) for _, y in grade]
    confusion = [[0] * (SCALE_MAX + 1) for _ in range(SCALE_MAX + 1)]
    for x, y in zip(ga, gb):
        confusion[x][y] += 1
    return {
        "overlap": len(common),
        "grade": {"n": len(grade),
                  "exact_agreement": (sum(x == y for x, y in zip(ga, gb)) / len(grade)) if grade else None,
                  "weighted_kappa": weighted_kappa(ga, gb),
                  "mae": (sum(abs(x - y) for x, y in grade) / len(grade)) if grade else None,
                  "confusion_rows_first_cols_second": confusion},
        "match": {"n": len(match),
                  "f1_mae": (sum(abs(x - y) for x, y in match) / len(match)) if match else None,
                  "f1_pearson": pearson([x for x, _ in match], [y for _, y in match])},
    }


def judge_values(scores: list[dict]) -> dict[str, tuple[str, float, str]]:
    """item_id -> (kind, judge score on 0..1, prediction_sha256)."""
    out = {}
    for s in scores:
        for slot, e in judged_items(s):
            if e["score"] is not None:
                out[item_id(s, slot)] = ("match" if slot in LIST_SLOTS else "grade",
                                         e["score"], s["prediction_sha256"])
    return out


def human_values(labels: dict[str, dict]) -> dict[str, tuple[str, float]]:
    out = {}
    for iid, lab in labels.items():
        if lab["kind"] == "grade":
            out[iid] = ("grade", lab["value"] / SCALE_MAX)
        else:
            out[iid] = ("match", f1_from_matches(lab["value"], lab["n_pred"], lab["n_ref"])["f1"])
    return out


def agreement(scores: list[dict], label_sets: dict[str, dict[str, dict]]) -> dict:
    """label_sets: annotator name -> read_labels() output."""
    judge = judge_values(scores)
    stale = [(name, iid) for name, labels in label_sets.items() for iid, lab in labels.items()
             if iid in judge and lab["prediction_sha256"] != judge[iid][2]]
    if stale:
        raise LabelError(f"{len(stale)} label(s) were made on a different prediction than "
                         f"the one now scored, e.g. {stale[0]}. Re-export the sheet.")
    j = {k: (v[0], v[1]) for k, v in judge.items()}
    humans = {name: human_values(labels) for name, labels in label_sets.items()}
    report = {"judge_vs_human": {name: _compare(j, h) for name, h in humans.items()},
              "human_vs_human": {}}
    names = sorted(humans)
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            report["human_vs_human"][f"{names[x]}~{names[y]}"] = _compare(humans[names[x]], humans[names[y]])
    report["unlabelled_judged_items"] = len(set(j) - set().union(*map(set, humans.values())))
    return report
