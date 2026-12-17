#!/usr/bin/env python3
"""Write cells.jsonl: one line per unit of work in a sweep.

    python scripts/build_cell_list.py --runs-root <SCRATCH>/glp1r/runs/scaling_v1

A cell is one (topology, n_agents, paper_id, repeat). run_sweep.py reads this
file, shards it by line number and runs the lines that belong to its array
task.

Two rules from PIPELINE_SPEC.md:

  cheapest first   ordered by ascending n, so a sweep that runs out of
                   wall-clock has finished the small cells rather than
                   half of the expensive ones

  n=1 once         the single-agent row is topology-free, so it appears once
                   in total rather than once per topology. Uzayr runs it for
                   all three of us; pass --with-n1 only if you are him.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.types import Cell  # noqa: E402
from agents.loader import CONTEXT_DIR as DEFAULT_CONTEXT  # noqa: E402

#: The corpus size. A cell list over fewer papers than this, without
#: --papers, means the 36 restricted-licence papers were never rebuilt, and
#: every manifest's dataset_sha256 will disagree with your teammates'.
CORPUS_SIZE = 97


def load_config(path: pathlib.Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


DEV_PAPERS = ROOT / "config" / "dev_papers.txt"


def paper_ids(context_dir: pathlib.Path, limit: int | None = None) -> list[str]:
    """Every paper id in the context directory, sorted for determinism."""
    ids = sorted(p.stem for p in context_dir.glob("*.json"))
    if not ids:
        raise SystemExit(f"no context files in {context_dir}")
    return ids[:limit] if limit else ids


def read_dev_papers(path: pathlib.Path = DEV_PAPERS) -> list[str]:
    """The 10 dev papers: one id per line, `#` comments (the format
    scripts/calibrate_judge.py --papers also reads)."""
    ids = [line.split("#")[0].strip() for line in path.read_text(encoding="utf-8").splitlines()]
    ids = [i for i in ids if i]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"{path} lists a paper twice")
    return ids


def split_papers(split: str, context_dir: pathlib.Path) -> list[str]:
    """The papers a sweep of this split runs, in sorted order.

    dev    exactly config/dev_papers.txt (shared set), so all three of us run
           the same 10. Refuses if any of them has no context file.
    final  all 97. Refuses an incomplete corpus: a final sweep over fewer
           papers would not match the others' dataset_sha256 or cell lists.
    """
    available = set(paper_ids(context_dir))
    if split == "dev":
        dev = read_dev_papers()
        missing = [p for p in dev if p not in available]
        if missing:
            raise SystemExit(f"dev papers with no context file in {context_dir}: {missing}. "
                             f"Rebuild all 97 papers first (4 dev papers are restricted-licence).")
        return sorted(dev)
    if split == "final":
        if len(available) != CORPUS_SIZE:
            raise SystemExit(f"{len(available)} context files in {context_dir}, expected "
                             f"{CORPUS_SIZE}. Rebuild the 36 restricted-licence papers first.")
        return sorted(available)
    raise SystemExit(f"unknown split {split!r}: dev or final")


def main() -> int:
    parser = argparse.ArgumentParser(description="Write a sweep's cell list.")
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--context-dir", default=str(DEFAULT_CONTEXT))
    parser.add_argument("--owner-config", default=str(ROOT / "config" / "owner.yaml"))
    parser.add_argument("--topologies", default=None,
                        help="comma separated; default is your own from owner.yaml")
    parser.add_argument("--split", choices=("dev", "final"), default=None,
                        help="dev = the 10 in config/dev_papers.txt; final = all 97. "
                             "Default: experiment.split in the config")
    parser.add_argument("--limit", type=int, default=None,
                        help="SMOKE TESTS ONLY: keep the first N papers of the split. "
                             "Not a sweep; never merge its results")
    parser.add_argument("--with-n1", action="store_true",
                        help="include the shared n=1 row (Uzayr only)")
    args = parser.parse_args()

    config = load_config(ROOT / args.config)
    sweep = config.get("sweep") or {}
    experiment = config.get("experiment") or {}
    repeats = int(experiment.get("repeats", 1))
    split = args.split or experiment.get("split", "dev")

    if args.topologies:
        topologies = [t.strip() for t in args.topologies.split(",") if t.strip()]
    else:
        owner = load_config(pathlib.Path(args.owner_config))
        topologies = [owner["topology"], *(owner.get("extra_rows") or [])]

    counts = sorted(int(n) for n in sweep.get("agent_counts", [1, 4, 16, 64, 128]))
    papers = split_papers(split, pathlib.Path(args.context_dir))
    if args.limit:
        papers = papers[:args.limit]
        print(f"WARNING: --limit {args.limit}: a smoke test, not a {split} sweep. "
              f"Do not merge these results.", file=sys.stderr)
    available = len(paper_ids(pathlib.Path(args.context_dir)))
    if available != CORPUS_SIZE:
        print(f"WARNING: {available} context files in {args.context_dir}, expected "
              f"{CORPUS_SIZE}. Rebuild the 36 restricted-licence papers first, or "
              f"dataset_sha256 will not match your teammates'.", file=sys.stderr)

    cells: list[Cell] = []
    for n in counts:
        if n == 1:
            if args.with_n1:
                cells += [Cell("independent", 1, p, r)
                          for p in papers for r in range(repeats)]
            continue
        for topology in topologies:
            cells += [Cell(topology, n, p, r)
                      for p in papers for r in range(repeats)]

    out = pathlib.Path(args.runs_root) / "cells.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for c in cells:
            handle.write(json.dumps(c.to_dict()) + "\n")

    print(f"wrote {out}")
    print(f"  {len(cells)} cells   split={split}   topologies={topologies}   "
          f"n={counts}   papers={len(papers)}   repeats={repeats}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
