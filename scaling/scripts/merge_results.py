#!/usr/bin/env python3
"""
Merge everyone's results into one table, or refuse.

Three people sweep in parallel. Before their numbers can sit in one table,
every run must have been produced by the same shared code, the same config
and the same dataset. This script checks that from the manifests and refuses
the merge, naming the runs that disagree, if any of these differ:

    core_sha256      the five shared-set files (scripts/core_hash.py)
    config_sha256    config/experiment.yaml (includes experiment id and split)
    dataset_sha256   every agent-visible context file

It also refuses on duplicate cells, manifests that break the contract in
core/types.py, and manifests sitting under a path that does not match the cell
they describe (a copied or renamed directory).

SCORES. A cell's score.json (written by run_judge.py) is merged in as score
columns. Scores are refused when they could mislead:

    a score.json that is invalid, or belongs to a different run than the
      manifest beside it, or was made on a prediction.json that has since
      changed (a stale score)
    scores from more than one judge: judge_sha256, judge_model and repeats
      must agree across every scored run
    the same paper scored against different keys (key_sha256) -- e.g. one
      person used the model-draft key and another a corrected one

Scores against keys that are not human-verified are merged, but the merge
says so loudly: they are not benchmark scores (dataset CLAUDE.md, rule 5).
Unscored cells get empty score columns, unless --require-scores is given,
in which case any unscored cell refuses the merge (use it for the final
analysis).

EXPECTED CELLS. A cell whose every node failed writes no manifest, so on its
own it would simply be absent from the table. --expect takes the cell list
(build_cell_list's output, one or more files) and refuses the merge if any
listed cell has no manifest, naming them, or if a manifest describes a cell
the list does not contain. A cell list is JSON Lines, one cell per line:

    {"topology": "tree", "n_agents": 16, "paper_id": "PMC1234567", "repeat": 0}

exactly those four keys (Cell.to_dict()); blank lines are ignored.

    python scripts/merge_results.py runs/uzayr runs/vrishab runs/banu
    python scripts/merge_results.py runs/* --require-scores --out analysis/merged_results.csv
    python scripts/merge_results.py runs/* --expect cells/chain.jsonl cells/star.jsonl cells/tree.jsonl

Each argument is a directory searched recursively for manifest.json. Only
complete cells have one, so incomplete cells are skipped by construction --
use --expect to make the skipped ones visible.

Exit status: 0 merged, 1 refused, 2 nothing found.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import pathlib
import sys
from collections import defaultdict
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.types import ALL_SLOTS, MANIFEST_FIELDS, Cell  # noqa: E402
from metrics.manifest import (  # noqa: E402
    MANIFEST_NAME, SUB_FIELDS, ManifestError, atomic_write_text, normalised_digest,
    validate_manifest,
)
from scoring.score import SCORE_NAME, validate_score  # noqa: E402

PROVENANCE = ("core_sha256", "config_sha256", "dataset_sha256")
JUDGE_PROVENANCE = ("judge_sha256", "judge_model", "repeats")
PREDICTION_NAME = "prediction.json"
DEFAULT_OUT = ROOT / "analysis" / "merged_results.csv"
EXAMPLES = 3  # example paths printed per disagreeing group


@dataclass(frozen=True)
class Run:
    path: pathlib.Path          # the manifest.json
    source: pathlib.Path        # which argument it was found under
    manifest: dict
    score: dict | None = None   # score.json beside it, if judged

    @property
    def cell(self) -> Cell:
        return Cell.from_dict(self.manifest["cell"])

    @property
    def who(self) -> str:
        return f"{self.manifest['owner']} ({self.source})"


# ----------------------------------------------------------------- collecting

def _read_score(manifest_path: pathlib.Path, manifest: dict) -> tuple[dict | None, str | None]:
    """The score.json beside a manifest, checked against it. (score, problem)."""
    path = manifest_path.parent / SCORE_NAME
    if not path.exists():
        return None, None
    try:
        s = json.loads(path.read_text(encoding="utf-8"))
        validate_score(s)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as e:
        return None, f"invalid score {path}: {e}"
    if s["run_id"] != manifest["run_id"] or s["cell"] != manifest["cell"]:
        return None, (f"score belongs to another run {path}: run_id {s['run_id']!r}, "
                      f"manifest has {manifest['run_id']!r}. Re-judge this cell.")
    pred = manifest_path.parent / PREDICTION_NAME
    if not pred.is_file():
        return None, f"scored but {PREDICTION_NAME} is missing: {pred}"
    if normalised_digest(pred) != s["prediction_sha256"]:
        return None, f"stale score {path}: {PREDICTION_NAME} changed after it was scored. Re-judge."
    return s, None


def collect(sources: list[pathlib.Path]) -> tuple[list[Run], list[str]]:
    runs, problems = [], []
    for src in sources:
        if not src.is_dir():
            problems.append(f"not a directory: {src}")
            continue
        for path in sorted(src.rglob(MANIFEST_NAME)):
            try:
                m = json.loads(path.read_text(encoding="utf-8"))
                validate_manifest(m)
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                problems.append(f"unreadable manifest {path}: {e}")
                continue
            except ManifestError as e:
                problems.append(f"manifest breaks the contract {path}: {e}")
                continue
            score, problem = _read_score(path, m)
            if problem:
                problems.append(problem)
            runs.append(Run(path, src, m, score))
    return runs, problems


# ------------------------------------------------------------------- checking

def _disagreement(field: str, groups: dict, total: int, what: str = "runs") -> str:
    lines = [f"{field} disagrees across {total} {what} ({len(groups)} distinct values):"]
    for value, members in sorted(groups.items(), key=lambda kv: (-len(kv[1]), str(kv[0]))):
        by_who: dict[str, list[Run]] = defaultdict(list)
        for r in members:
            by_who[r.who].append(r)
        lines.append(f"  {value}  {len(members)} run(s)")
        for who, rs in sorted(by_who.items()):
            lines.append(f"      {who}: {len(rs)} run(s), e.g.")
            lines.extend(f"        {r.path}" for r in rs[:EXAMPLES])
    return "\n".join(lines)


def check_provenance(runs: list[Run]) -> list[str]:
    problems = []
    for field in PROVENANCE:
        groups: dict[str, list[Run]] = defaultdict(list)
        for r in runs:
            groups[r.manifest[field]].append(r)
        if len(groups) > 1:
            problems.append(_disagreement(field, groups, len(runs)))
    return problems


def check_judge(runs: list[Run]) -> list[str]:
    scored = [r for r in runs if r.score]
    problems = []
    for field in JUDGE_PROVENANCE:
        groups: dict[str, list[Run]] = defaultdict(list)
        for r in scored:
            groups[str(r.score[field])].append(r)
        if len(groups) > 1:
            problems.append(_disagreement(field, groups, len(scored), "scored runs"))
    return problems


def check_keys(runs: list[Run]) -> list[str]:
    by_paper: dict[str, dict[str, list[Run]]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if r.score:
            by_paper[r.cell.paper_id][r.score["key_sha256"]].append(r)
    return [_disagreement(f"key_sha256 for {paper}", groups,
                          sum(map(len, groups.values())), "scored runs of this paper")
            for paper, groups in sorted(by_paper.items()) if len(groups) > 1]


def check_required_scores(runs: list[Run]) -> list[str]:
    missing = [r for r in runs if not r.score]
    if not missing:
        return []
    by_who: dict[str, list[Run]] = defaultdict(list)
    for r in missing:
        by_who[r.who].append(r)
    lines = [f"--require-scores: {len(missing)} of {len(runs)} runs have no {SCORE_NAME}:"]
    for who, rs in sorted(by_who.items()):
        lines.append(f"    {who}: {len(rs)}, e.g. {rs[0].path.parent}")
    return ["\n".join(lines)]


def check_duplicates(runs: list[Run]) -> list[str]:
    seen: dict[Cell, list[Run]] = defaultdict(list)
    for r in runs:
        seen[r.cell].append(r)
    return [
        f"cell {cell.rel_path()} appears {len(rs)} times:\n"
        + "\n".join(f"    {r.who}: {r.path}" for r in rs)
        for cell, rs in sorted(seen.items(), key=lambda kv: kv[0].rel_path())
        if len(rs) > 1
    ]


def check_paths(runs: list[Run]) -> list[str]:
    problems = []
    for r in runs:
        want = pathlib.PurePosixPath(r.cell.rel_path()).parts
        got = r.path.parent.parts
        if tuple(got[-len(want):]) != want:
            problems.append(f"manifest describes {r.cell.rel_path()} but sits at {r.path}")
    return problems


CELL_KEYS = ("topology", "n_agents", "paper_id", "repeat")


def _cell_problem(d) -> str | None:
    """Why a cell-list entry is not a cell, or None."""
    if not isinstance(d, dict):
        return f"expected an object, got {type(d).__name__}"
    missing = [k for k in CELL_KEYS if k not in d]
    extra = [k for k in d if k not in CELL_KEYS]
    if missing or extra:
        return f"keys must be exactly {list(CELL_KEYS)}: missing {missing}, unexpected {extra}"
    for k in ("topology", "paper_id"):
        if not isinstance(d[k], str) or not d[k]:
            return f"{k} must be a non-empty string, got {d[k]!r}"
    for k, low in (("n_agents", 1), ("repeat", 0)):
        if isinstance(d[k], bool) or not isinstance(d[k], int) or d[k] < low:
            return f"{k} must be an integer >= {low}, got {d[k]!r}"
    return None


def read_expected(paths: list[pathlib.Path]) -> tuple[list[Cell], list[str]]:
    """The cells the sweep was meant to produce, from one or more cell lists."""
    cells: list[Cell] = []
    where: dict[Cell, str] = {}
    problems: list[str] = []
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8-sig")
        except OSError as e:
            problems.append(f"cannot read cell list {path}: {e}")
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            loc = f"{path}:{i}"
            try:
                d = json.loads(line)
            except json.JSONDecodeError as e:
                problems.append(f"cell list {loc}: not JSON: {e}")
                continue
            problem = _cell_problem(d)
            if problem:
                problems.append(f"cell list {loc}: {problem}")
                continue
            cell = Cell.from_dict(d)
            if cell in where:
                problems.append(f"cell list {loc}: {cell.rel_path()} already listed at {where[cell]}")
                continue
            where[cell] = loc
            cells.append(cell)
    if not cells and not problems:
        problems.append("--expect: the cell list(s) contain no cells: " + ", ".join(map(str, paths)))
    return cells, problems


def _cell_group_lines(cells: list[Cell]) -> list[str]:
    groups: dict[tuple[str, int], list[Cell]] = defaultdict(list)
    for c in cells:
        groups[(c.topology, c.n_agents)].append(c)
    lines = []
    for (topo, n), cs in sorted(groups.items()):
        cs.sort(key=lambda c: (c.paper_id, c.repeat))
        eg = ", ".join(c.rel_path() for c in cs[:EXAMPLES])
        lines.append(f"    {topo} n={n}: {len(cs)}, e.g. {eg}")
    return lines


def check_expected(runs: list[Run], expected: list[Cell]) -> list[str]:
    """Every listed cell has a manifest, and every manifest is a listed cell."""
    got = {r.cell for r in runs}
    want = set(expected)
    problems = []
    missing = [c for c in expected if c not in got]
    if missing:
        problems.append("\n".join(
            [f"--expect: {len(missing)} of {len(want)} expected cells have no manifest "
             "(not run, still running, or every node failed):"]
            + _cell_group_lines(missing)))
    unexpected = sorted({r.cell for r in runs if r.cell not in want}, key=Cell.rel_path)
    if unexpected:
        problems.append("\n".join(
            [f"--expect: {len(unexpected)} cell(s) have a manifest but are not in the cell list:"]
            + _cell_group_lines(unexpected)))
    return problems


def distinct_git_shas(runs: list[Run]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for r in runs:
        out[str(r.manifest["git_sha"])].add(r.manifest["owner"])
    return out


# -------------------------------------------------------------------- output

SCORE_COLUMNS = (
    ["score.overall"] + [f"score.{s}" for s in ALL_SLOTS]
    + ["score.judge_calls", "score.judge_failures",
       "judge_model", "judge_sha256", "judge_repeats", "key_sha256", "key_human_verified"]
)


def flat_columns() -> list[str]:
    cols = ["topology", "n_agents", "paper_id", "repeat"]
    for f in MANIFEST_FIELDS:
        if f == "cell":
            continue
        if f in SUB_FIELDS:
            cols.extend(f"{f}.{sub}" for sub in SUB_FIELDS[f])
        else:
            cols.append(f)
    return cols + SCORE_COLUMNS + ["manifest_path"]


def _score_columns(s: dict | None) -> dict:
    if not s:
        return {c: "" for c in SCORE_COLUMNS}
    res = s["result"]
    row = {"score.overall": res["overall"]}
    row.update({f"score.{slot}": res["slots"].get(slot, {}).get("score") for slot in ALL_SLOTS})
    row.update({
        "score.judge_calls": res["judge"]["calls"],
        "score.judge_failures": res["judge"]["failures"],
        "judge_model": s["judge_model"],
        "judge_sha256": s["judge_sha256"],
        "judge_repeats": s["repeats"],
        "key_sha256": s["key_sha256"],
        "key_human_verified": s["key_human_verified"],
    })
    return {k: ("" if v is None else v) for k, v in row.items()}


def flatten(r: Run) -> dict:
    m = r.manifest
    row = dict(m["cell"])
    for f in MANIFEST_FIELDS:
        if f == "cell":
            continue
        if f in SUB_FIELDS:
            row.update({f"{f}.{k}": v for k, v in m[f].items()})
        elif f == "aggregation_stats":
            row[f] = json.dumps(m[f], sort_keys=True)
        else:
            row[f] = m[f]
    row.update(_score_columns(r.score))
    row["manifest_path"] = str(r.path)
    return row


def to_csv(runs: list[Run]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=flat_columns(), lineterminator="\n")
    w.writeheader()
    for r in sorted(runs, key=lambda r: (r.cell.topology, r.cell.n_agents,
                                         r.cell.paper_id, r.cell.repeat)):
        w.writerow(flatten(r))
    return buf.getvalue()


def summary(runs: list[Run]) -> str:
    groups: dict[tuple, list[Run]] = defaultdict(list)
    for r in runs:
        groups[(r.manifest["owner"], r.cell.topology, r.cell.n_agents)].append(r)
    lines = [f"  {'owner':<10}{'topology':<14}{'n':>5}{'cells':>8}{'scored':>8}{'mean score':>12}"]
    for (o, t, n), rs in sorted(groups.items()):
        overall = [r.score["result"]["overall"] for r in rs
                   if r.score and r.score["result"]["overall"] is not None]
        mean = f"{sum(overall) / len(overall):.3f}" if overall else "-"
        lines.append(f"  {o:<10}{t:<14}{n:>5}{len(rs):>8}{len(overall):>8}{mean:>12}")
    return "\n".join(lines)


# ---------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sources", nargs="+", type=pathlib.Path,
                    help="result directories, one per person (searched recursively)")
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--require-scores", action="store_true",
                    help="refuse if any complete cell has no score.json")
    ap.add_argument("--expect", nargs="+", type=pathlib.Path, metavar="CELL_LIST",
                    help="cell list(s), JSON Lines: refuse if a listed cell has no "
                         "manifest or a manifest is not listed")
    args = ap.parse_args(argv)

    runs, problems = collect(args.sources)
    if runs:
        problems += check_provenance(runs)
        problems += check_duplicates(runs)
        problems += check_paths(runs)
        problems += check_judge(runs)
        problems += check_keys(runs)
        if args.require_scores:
            problems += check_required_scores(runs)
    expected: list[Cell] = []
    if args.expect:
        expected, list_problems = read_expected(args.expect)
        problems += list_problems
        if not list_problems:
            problems += check_expected(runs, expected)

    if problems:
        print(f"MERGE REFUSED -- {len(problems)} problem(s). Nothing was written.\n")
        for p in problems:
            print(p, end="\n\n")
        return 1
    if not runs:
        print("nothing to merge: no manifest.json under", *map(str, args.sources))
        return 2

    shas = distinct_git_shas(runs)
    if len(shas) > 1:
        print("note: runs come from different git commits. Allowed -- the shared")
        print("set is identical (core_sha256 matched) -- but recorded here:")
        for sha, owners in sorted(shas.items()):
            print(f"  {sha}  {', '.join(sorted(owners))}")
        print()

    atomic_write_text(args.out, to_csv(runs))
    scored = [r for r in runs if r.score]
    print(f"MERGED {len(runs)} cells ({len(scored)} scored) -> {args.out}")
    if expected:
        print(f"  all {len(expected)} expected cells present")
    for field in PROVENANCE:
        print(f"  {field:<15} {runs[0].manifest[field]}")
    if scored:
        print(f"  {'judge_sha256':<15} {scored[0].score['judge_sha256']}  "
              f"({scored[0].score['judge_model']}, repeats={scored[0].score['repeats']})")
    print()
    print(summary(runs))

    drafts = sum(not r.score["key_human_verified"] for r in scored)
    if drafts:
        print(f"\nWARNING: {drafts} of {len(scored)} scored cells were judged against keys that")
        print("are NOT human-verified (a MODEL DRAFT). These are not benchmark scores -- say")
        print("so wherever they are reported. Column key_human_verified marks each row.")
    if len(scored) < len(runs):
        print(f"\nnote: {len(runs) - len(scored)} cell(s) are not scored yet; their score columns"
              " are empty. Use --require-scores for the final analysis.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
