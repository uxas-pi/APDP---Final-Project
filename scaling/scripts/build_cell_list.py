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


def paper_ids(context_dir: pathlib.Path, limit: int | None) -> list[str]:
    """Paper ids from the context directory, sorted for determinism.

    NOTE: the dev/sealed split is still "unassigned" for every paper in the
    dataset, so --papers takes a deterministic prefix rather than a real dev
    set. Once the split is assigned this should read it instead, or the ten
    dev papers will not be the ten everyone else used.
    """
    ids = sorted(p.stem for p in context_dir.glob("*.json"))
    if not ids:
        raise SystemExit(f"no context files in {context_dir}")
    return ids[:limit] if limit else ids


def main() -> int:
    parser = argparse.ArgumentParser(description="Write a sweep's cell list.")
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--context-dir", default=str(DEFAULT_CONTEXT))
    parser.add_argument("--owner-config", default=str(ROOT / "config" / "owner.yaml"))
    parser.add_argument("--topologies", default=None,
                        help="comma separated; default is your own from owner.yaml")
    parser.add_argument("--papers", type=int, default=None,
                        help="use only the first N papers (dev sweep)")
    parser.add_argument("--with-n1", action="store_true",
                        help="include the shared n=1 row (Uzayr only)")
    args = parser.parse_args()

    config = load_config(ROOT / args.config)
    sweep = config.get("sweep") or {}
    repeats = int((config.get("experiment") or {}).get("repeats", 1))

    if args.topologies:
        topologies = [t.strip() for t in args.topologies.split(",") if t.strip()]
    else:
        owner = load_config(pathlib.Path(args.owner_config))
        topologies = [owner["topology"], *(owner.get("extra_rows") or [])]

    counts = sorted(int(n) for n in sweep.get("agent_counts", [1, 4, 16, 64, 128]))
    papers = paper_ids(pathlib.Path(args.context_dir), args.papers)
    available = len(paper_ids(pathlib.Path(args.context_dir), None))
    if args.papers is None and available != CORPUS_SIZE:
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
    print(f"  {len(cells)} cells   topologies={topologies}   "
          f"n={counts}   papers={len(papers)}   repeats={repeats}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
