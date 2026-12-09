#!/usr/bin/env python3
"""Run this array task's share of a sweep.

    python scripts/run_sweep.py --cells <runs>/cells.jsonl --runs-root <runs> \
        --shard-index $SLURM_ARRAY_TASK_ID --shard-count $SLURM_ARRAY_TASK_COUNT \
        --base-url http://localhost:8000/v1 --skip-complete

Sharding is by line number: this task runs the lines where
`lineno % shard_count == shard_index`. No coordination between tasks, and the
work redistributes automatically if the array size changes.

RESUMING IS FREE. A cell is complete if and only if its manifest.json
exists, so --skip-complete (on by default) skips those outright, and a cell
that died part-way keeps its nodes/*.json and reuses them. Resubmitting the
identical script after a wall-clock timeout costs nothing for work already
done.

Cells where every node fails write nothing, so they are retried on the next
submission rather than being recorded as complete-but-empty - losing cells
silently is worse than repeating them. --max-attempts stops that becoming an
endless loop: the attempt count per cell is kept in attempts.json beside the
cell list.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.types import Cell  # noqa: E402
from orchestration.aggregate import Aggregator  # noqa: E402
from orchestration.cache import CachedClient, LLMCache  # noqa: E402
from orchestration.runner import Runner, RunnerConfig  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run_one import build_agent, build_topology, load_config, load_context  # noqa: E402

DEFAULT_CONTEXT = ROOT.parent / "dataset" / "context"


def read_cells(path: pathlib.Path) -> list[Cell]:
    return [
        Cell.from_dict(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_attempts(path: pathlib.Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def save_attempts(path: pathlib.Path, attempts: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(attempts, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one shard of a sweep.")
    parser.add_argument("--cells", required=True)
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--context-dir", default=str(DEFAULT_CONTEXT))
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--mock-model", action="store_true")
    parser.add_argument("--max-attempts", type=int, default=3,
                        help="give up on a cell that has failed this many times")
    parser.add_argument("--skip-complete", action="store_true", default=True)
    parser.add_argument("--no-skip-complete", dest="skip_complete",
                        action="store_false")
    args = parser.parse_args()

    from metrics.manifest import build_manifest, is_complete, write_manifest

    config = load_config(ROOT / args.config)
    runner_config = RunnerConfig.from_config(config)
    runs_root = pathlib.Path(args.runs_root)
    context_dir = pathlib.Path(args.context_dir)

    cells = read_cells(pathlib.Path(args.cells))
    mine = [c for i, c in enumerate(cells) if i % args.shard_count == args.shard_index]

    attempts_path = runs_root / f"attempts.shard{args.shard_index}.json"
    attempts = load_attempts(attempts_path)

    cache = LLMCache(args.cache_dir, enabled=args.cache_dir is not None)
    agent, client = build_agent(args, config, cache)
    runner = Runner(agent, Aggregator(), runner_config, cache=client)
    aggregator_note = ""

    done = skipped = failed = exhausted = 0
    started = time.perf_counter()
    print(f"shard {args.shard_index}/{args.shard_count}: {len(mine)} of "
          f"{len(cells)} cells{aggregator_note}", flush=True)

    for position, cell in enumerate(mine, 1):
        cell_dir = runs_root / cell.rel_path()
        key = cell.rel_path()

        if args.skip_complete and is_complete(cell_dir):
            skipped += 1
            continue
        if attempts.get(key, 0) >= args.max_attempts:
            exhausted += 1
            continue

        attempts[key] = attempts.get(key, 0) + 1
        save_attempts(attempts_path, attempts)

        cell_dir.mkdir(parents=True, exist_ok=True)
        graph = build_topology(cell.topology).build(
            cell.n_agents, random.Random(runner_config.seed))
        context = load_context(cell.paper_id, context_dir, args.mock_model)

        result = asyncio.run(runner.run_cell(graph, context, cell, cell_dir))

        if result.prediction is None:
            failed += 1
            print(f"  [{position}/{len(mine)}] {key} FAILED "
                  f"(attempt {attempts[key]}/{args.max_attempts})", flush=True)
            continue

        (cell_dir / "prediction.json").write_text(
            json.dumps(result.prediction.to_dict(), indent=2), encoding="utf-8")
        write_manifest(cell_dir, build_manifest(
            cell=result.cell, graph=result.graph,
            node_results=result.node_results,
            aggregation_stats=result.aggregation_stats,
            started_at=result.started_at, ended_at=result.ended_at,
            context_dir=args.context_dir,
            llm_cache_hits=result.llm_cache_hits, timeouts=result.timeouts,
        ))
        done += 1
        if done % 10 == 0:
            print(f"  [{position}/{len(mine)}] {done} done, {skipped} skipped, "
                  f"{failed} failed", flush=True)

    elapsed = time.perf_counter() - started
    print(f"\nshard {args.shard_index} finished in {elapsed/60:.1f} min: "
          f"{done} done, {skipped} already complete, {failed} failed, "
          f"{exhausted} past --max-attempts")
    if cache.enabled:
        print(f"llm cache: {cache.stats}")
    # A shard that failed some cells still exits 0: resubmitting is the
    # documented recovery, and a non-zero exit would make SLURM look broken.
    return 0


if __name__ == "__main__":
    sys.exit(main())
