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

MANY CELLS AT ONCE. A chain cell is sequential by construction (about 890
model calls one after another at n=128), so running one cell at a time leaves
the GPU almost idle. --cell-concurrency cells (default 64) run together in one
event loop and share ONE semaphore of orchestration.concurrency model calls,
so the server is kept busy and its load is still capped.

What that changes in the numbers: cells share the GPU, so a cell's
wall_clock_s and node latencies include time spent queueing behind other
cells. The manifest therefore records gpu_seconds as null (not attributable to
one cell); the task's real GPU time is written to
<runs-root>/shard_summaries/. For latency figures that reflect the topology
alone, run a subset with --cell-concurrency 1.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import random
import sys
import time
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.types import Cell  # noqa: E402
from orchestration.aggregate import Aggregator  # noqa: E402
from orchestration.cache import CachedClient, LLMCache  # noqa: E402
from orchestration.runner import Runner, RunnerConfig  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run_one import (  # noqa: E402
    DEFAULT_CONTEXT, DEFAULT_OWNER, build_agent, build_topology, load_config, load_context,
)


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
    parser.add_argument("--owner-config", default=str(DEFAULT_OWNER),
                        help="config/owner.yaml (who ran it; goes into every manifest)")
    parser.add_argument("--context-dir", default=str(DEFAULT_CONTEXT))
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--mock-model", action="store_true")
    parser.add_argument("--max-attempts", type=int, default=3,
                        help="give up on a cell that has failed this many times")
    parser.add_argument("--cell-concurrency", type=int, default=64,
                        help="cells in flight at once against this task's one model "
                             "server; model calls are still capped by "
                             "orchestration.concurrency across all of them")
    parser.add_argument("--skip-complete", action="store_true", default=True)
    parser.add_argument("--no-skip-complete", dest="skip_complete",
                        action="store_false")
    args = parser.parse_args()

    from metrics.manifest import atomic_write_json, build_manifest, is_complete, write_manifest

    config = load_config(ROOT / args.config)
    runner_config = RunnerConfig.from_config(config)
    runs_root = pathlib.Path(args.runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)   # attempts and summaries live here
    context_dir = pathlib.Path(args.context_dir)
    owner_path = pathlib.Path(args.owner_config)
    if not owner_path.is_file():
        raise SystemExit(f"--owner-config {owner_path} not found (copy config/owner.example.yaml)")
    if not args.mock_model and not any(context_dir.glob("*.json")):
        raise SystemExit(f"no context files in {context_dir}; pass --context-dir")

    cells = read_cells(pathlib.Path(args.cells))
    mine = [c for i, c in enumerate(cells) if i % args.shard_count == args.shard_index]

    attempts_path = runs_root / f"attempts.shard{args.shard_index}.json"
    attempts = load_attempts(attempts_path)

    cache = LLMCache(args.cache_dir, enabled=args.cache_dir is not None)
    agent, client = build_agent(args, config, cache)
    runner = Runner(agent, Aggregator(), runner_config, cache=client)

    cell_concurrency = max(1, args.cell_concurrency)
    # With one cell at a time the cell owns the GPU, so wall_clock * gpus is
    # its GPU time. With several in flight they share it, and a cell's wall
    # clock is no longer its GPU cost: the manifest records gpu_seconds as
    # null and the shard summary below records the task's real GPU time, for
    # the analysis to apportion (by tokens, for example).
    gpu_share = 1.0 if cell_concurrency == 1 else None

    counts = {"done": 0, "skipped": 0, "failed": 0, "exhausted": 0, "errors": 0}
    totals = {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    started_wall = datetime.now(timezone.utc)
    started = time.perf_counter()
    print(f"shard {args.shard_index}/{args.shard_count}: {len(mine)} of "
          f"{len(cells)} cells, {cell_concurrency} in flight, "
          f"{runner_config.concurrency} model calls in flight", flush=True)

    async def process(position: int, cell: Cell, slots: asyncio.Semaphore) -> None:
        cell_dir = runs_root / cell.rel_path()
        key = cell.rel_path()

        if args.skip_complete and is_complete(cell_dir):
            counts["skipped"] += 1
            return
        if attempts.get(key, 0) >= args.max_attempts:
            counts["exhausted"] += 1
            return

        attempts[key] = attempts.get(key, 0) + 1
        save_attempts(attempts_path, attempts)      # synchronous: no interleaving

        cell_dir.mkdir(parents=True, exist_ok=True)
        graph = build_topology(cell.topology).build(
            cell.n_agents, random.Random(runner_config.seed))
        context = load_context(cell.paper_id, context_dir, args.mock_model)

        result = await runner.run_cell(graph, context, cell, cell_dir, slots=slots)

        if result.prediction is None:
            counts["failed"] += 1
            print(f"  [{position}/{len(mine)}] {key} FAILED "
                  f"(attempt {attempts[key]}/{args.max_attempts})", flush=True)
            return

        (cell_dir / "prediction.json").write_text(
            json.dumps(result.prediction.to_dict(), indent=2), encoding="utf-8")
        write_manifest(cell_dir, build_manifest(
            cell=result.cell, graph=result.graph,
            node_results=result.node_results,
            aggregation_stats=result.aggregation_stats,
            started_at=result.started_at, ended_at=result.ended_at,
            context_dir=args.context_dir,
            llm_cache_hits=result.llm_cache_hits, timeouts=result.timeouts,
            failed_calls=result.failed_calls, gpu_share=gpu_share,
            config_path=ROOT / args.config, owner_path=owner_path,
        ))
        counts["done"] += 1
        for k in totals:
            totals[k] += sum(getattr(r, k) for r in result.node_results)
        if counts["done"] % 10 == 0:
            print(f"  [{position}/{len(mine)}] {counts['done']} done, "
                  f"{counts['skipped']} skipped, {counts['failed']} failed", flush=True)

    async def sweep() -> None:
        # ONE model-call semaphore for the whole task: every cell in flight
        # shares the single vLLM server, so the cap must hold for the server.
        slots = asyncio.Semaphore(runner_config.concurrency)
        # A fixed pool of workers pulls cells in file order, so the cheapest
        # cells still start first and at most cell_concurrency are open.
        queue = iter(enumerate(mine, 1))

        async def worker() -> None:
            for position, cell in queue:
                try:
                    await process(position, cell, slots)
                except Exception as exc:  # noqa: BLE001 - one bad cell must not stop the rest
                    counts["errors"] += 1
                    print(f"  [{position}/{len(mine)}] {cell.rel_path()} ERROR "
                          f"{type(exc).__name__}: {exc}", flush=True)

        await asyncio.gather(*(worker() for _ in range(min(cell_concurrency, max(len(mine), 1)))))

    asyncio.run(sweep())

    elapsed = time.perf_counter() - started
    summary = {
        "shard_index": args.shard_index, "shard_count": args.shard_count,
        "started_at": started_wall.isoformat(),
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "wall_clock_s": elapsed, "gpus": 1, "gpu_seconds": elapsed * 1,
        "cell_concurrency": cell_concurrency,
        "model_call_concurrency": runner_config.concurrency,
        "cells_in_shard": len(mine), **counts,
        "totals_for_cells_done_this_run": totals,
        "llm_cache": cache.stats if cache.enabled else None,
    }
    summaries = runs_root / "shard_summaries"
    summaries.mkdir(parents=True, exist_ok=True)
    atomic_write_json(summaries / f"shard{args.shard_index}_{started_wall:%Y%m%dT%H%M%SZ}.json", summary)

    print(f"\nshard {args.shard_index} finished in {elapsed/60:.1f} min: "
          f"{counts['done']} done, {counts['skipped']} already complete, "
          f"{counts['failed']} failed, {counts['exhausted']} past --max-attempts, "
          f"{counts['errors']} errors")
    if cache.enabled:
        print(f"llm cache: {cache.stats}")
    # A shard that failed some cells still exits 0: resubmitting is the
    # documented recovery, and a non-zero exit would make SLURM look broken.
    return 0


if __name__ == "__main__":
    sys.exit(main())
