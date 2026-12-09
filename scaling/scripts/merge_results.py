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

    python scripts/merge_results.py runs/uzayr runs/vrishab runs/banu
    python scripts/merge_results.py runs/* --out analysis/merged_results.csv

Each argument is a directory searched recursively for manifest.json. Only
complete cells have one, so incomplete cells are skipped by construction.

Exit status: 0 merged, 1 refused, 2 nothing found.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import pathlib
import sys
from collections import defaultdict
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.types import MANIFEST_FIELDS, Cell  # noqa: E402
from metrics.manifest import (  # noqa: E402
    MANIFEST_NAME, SUB_FIELDS, ManifestError, atomic_write_text, validate_manifest,
)

PROVENANCE = ("core_sha256", "config_sha256", "dataset_sha256")
DEFAULT_OUT = ROOT / "analysis" / "merged_results.csv"
EXAMPLES = 3  # example paths printed per disagreeing group


@dataclass(frozen=True)
class Run:
    path: pathlib.Path     # the manifest.json
    source: pathlib.Path   # which argument it was found under
    manifest: dict

    @property
    def cell(self) -> Cell:
        return Cell.from_dict(self.manifest["cell"])

    @property
    def who(self) -> str:
        return f"{self.manifest['owner']} ({self.source})"


# ----------------------------------------------------------------- collecting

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
            runs.append(Run(path, src, m))
    return runs, problems


# ------------------------------------------------------------------- checking

def check_provenance(runs: list[Run]) -> list[str]:
    problems = []
    for field in PROVENANCE:
        groups: dict[str, list[Run]] = defaultdict(list)
        for r in runs:
            groups[r.manifest[field]].append(r)
        if len(groups) < 2:
            continue
        lines = [f"{field} disagrees across {len(runs)} runs ({len(groups)} distinct values):"]
        for value, members in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            by_who: dict[str, list[Run]] = defaultdict(list)
            for r in members:
                by_who[r.who].append(r)
            lines.append(f"  {value}  {len(members)} run(s)")
            for who, rs in sorted(by_who.items()):
                lines.append(f"      {who}: {len(rs)} run(s), e.g.")
                lines.extend(f"        {r.path}" for r in rs[:EXAMPLES])
        problems.append("\n".join(lines))
    return problems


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


def distinct_git_shas(runs: list[Run]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for r in runs:
        out[str(r.manifest["git_sha"])].add(r.manifest["owner"])
    return out


# -------------------------------------------------------------------- output

def flat_columns() -> list[str]:
    cols = ["topology", "n_agents", "paper_id", "repeat"]
    for f in MANIFEST_FIELDS:
        if f == "cell":
            continue
        if f in SUB_FIELDS:
            cols.extend(f"{f}.{sub}" for sub in SUB_FIELDS[f])
        else:
            cols.append(f)
    return cols + ["manifest_path"]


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
    counts: dict[tuple, int] = defaultdict(int)
    for r in runs:
        counts[(r.manifest["owner"], r.cell.topology, r.cell.n_agents)] += 1
    lines = [f"  {'owner':<10}{'topology':<14}{'n':>5}{'cells':>8}"]
    lines += [f"  {o:<10}{t:<14}{n:>5}{c:>8}" for (o, t, n), c in sorted(counts.items())]
    return "\n".join(lines)


# ---------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sources", nargs="+", type=pathlib.Path,
                    help="result directories, one per person (searched recursively)")
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    runs, problems = collect(args.sources)
    if runs:
        problems += check_provenance(runs)
        problems += check_duplicates(runs)
        problems += check_paths(runs)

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
    print(f"MERGED {len(runs)} cells -> {args.out}")
    for field in PROVENANCE:
        print(f"  {field:<15} {runs[0].manifest[field]}")
    print()
    print(summary(runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
