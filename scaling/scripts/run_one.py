#!/usr/bin/env python3
"""Run a single cell, end to end.

    python scripts/run_one.py --mock-model --dry-run --topology star --n 4

`--mock-model --dry-run` is what scripts/preflight.py uses to exercise the
whole path with no GPU and no network, so this must keep working with no
model server present.

Output goes to <runs-root>/<topology>/n<N>/<paper_id>/r<repeat>/:

    nodes/*.json      per-node checkpoints, written as each node finishes
    prediction.json   the aggregated slot object
    manifest.json     written LAST

WRITE ORDER MATTERS. A cell counts as complete if and only if its manifest
exists, so the manifest is the final action. Writing it first would mark a
half-finished cell as done and it would never be recomputed.

THIS SCRIPT NEVER TOUCHES THE ANSWER KEY. It loads dataset/context/ only;
scoring is a separate program with a separate loader.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.types import Cell  # noqa: E402
from orchestration.aggregate import Aggregator  # noqa: E402
from orchestration.cache import CachedClient, LLMCache  # noqa: E402
from orchestration.runner import Runner, RunnerConfig  # noqa: E402
from agents.loader import CONTEXT_DIR as DEFAULT_CONTEXT  # noqa: E402,F401

# DEFAULT_CONTEXT is the loader's own directory, scaling/dataset/context, so a
# run that passes no --context-dir loads and hashes the same files. It is a
# symlink or junction to the repo's dataset/context on a laptop, and a real
# directory on the cluster (HPC_WORKFLOW.md section 2).
DEFAULT_OWNER = ROOT / "config" / "owner.yaml"


def load_config(path: pathlib.Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def build_topology(name: str):
    """Pick a topology by name. All four expose <Name>Builder and build(n)."""
    import importlib

    try:
        module = importlib.import_module(f"topologies.{name}")
    except ImportError:
        raise SystemExit(f"topologies/{name}.py does not exist")
    builder = getattr(module, f"{name.capitalize()}Builder", None)
    if builder is None:
        raise SystemExit(f"topologies/{name}.py has no {name.capitalize()}Builder")
    return builder()


def build_agent(args, config: dict, cache: LLMCache):
    """Construct the agent, wrapping its client in the cache.

    agents/agent.py: the (model, prompt_hash, temperature, seed) cache
    "belongs to the orchestrator, which wraps the client it hands this
    agent". This is where that happens.
    """
    if args.mock_model:
        from tests.mocks import MockAgent

        return MockAgent(), None

    try:
        from agents.agent import AnchorAgent, OpenAIClient
    except ImportError as exc:
        raise SystemExit(f"cannot import the agent: {exc}\n"
                         "Use --mock-model to run without a model server.")

    model = (config.get("model") or {})
    base_url = args.base_url or model.get("base_url")
    client = CachedClient(
        OpenAIClient(base_url=base_url,
                     timeout_s=float((config.get("orchestration") or {})
                                     .get("request_timeout_s", 120))),
        cache,
    )
    agent = AnchorAgent(
        client,
        model=model.get("name"),
        temperature=float(model.get("temperature", 0.8)),
        top_p=float(model.get("top_p", 0.95)),
        max_tokens=int(model.get("max_tokens", 800)),
        tools_enabled=tuple((config.get("tools") or {}).get("enabled") or ()),
    )
    return agent, client


def load_context(paper_id: str, context_dir: pathlib.Path, mock: bool):
    """Context only. Never the answer key.

    The loader is pointed at `context_dir` first, so the files the agents
    read are exactly the files dataset_sha256 is computed over. (Before, the
    directory was silently ignored and the loader read its own default.)
    """
    if mock:
        from tests.mocks import mock_context

        return mock_context(paper_id)
    from agents import loader

    loader.set_context_dir(context_dir)
    return loader.load_context(paper_id)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a single sweep cell.")
    parser.add_argument("--topology", default="star")
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--paper-id", default="PMC_MOCK")
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--owner-config", default=str(DEFAULT_OWNER))
    parser.add_argument("--context-dir", default=str(DEFAULT_CONTEXT))
    parser.add_argument("--runs-root", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--mock-model", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="run it but write nothing")
    args = parser.parse_args()

    config = load_config(ROOT / args.config)
    runner_config = RunnerConfig.from_config(config)
    cell = Cell(args.topology, args.n, args.paper_id, args.repeat)

    cache = LLMCache(args.cache_dir, enabled=args.cache_dir is not None)
    agent, client = build_agent(args, config, cache)

    graph = build_topology(args.topology).build(args.n, random.Random(runner_config.seed))
    context = load_context(args.paper_id, pathlib.Path(args.context_dir), args.mock_model)
    runner = Runner(agent, Aggregator(), runner_config, cache=client)

    cell_dir = None
    if not args.dry_run:
        if args.runs_root is None:
            raise SystemExit("--runs-root is required unless --dry-run is given")
        cell_dir = pathlib.Path(args.runs_root) / cell.rel_path()
        cell_dir.mkdir(parents=True, exist_ok=True)

    result = asyncio.run(runner.run_cell(graph, context, cell, cell_dir))

    failures = sum(1 for r in result.node_results if not r.ok)
    print(f"cell            {cell.rel_path()}")
    print(f"nodes           {len(result.node_results)}  failures {failures}"
          f"  resumed {result.resumed_from_checkpoint}")
    print(f"llm calls       {sum(r.llm_calls for r in result.node_results)}")
    print(f"wall clock      {(result.ended_at - result.started_at).total_seconds():.2f}s")

    if result.prediction is None:
        # Nothing written on total failure, so the cell is retried rather
        # than recorded as a complete-but-empty result. run_sweep.py bounds
        # how many times that can happen.
        print("\nFAILED: every node failed; no prediction, nothing written")
        return 1

    print(f"direction       {result.prediction.direction_of_effect}")

    if cell_dir is None:
        print("\ndry run: nothing written")
        return 0

    from metrics.manifest import build_manifest, write_manifest

    (cell_dir / "prediction.json").write_text(
        json.dumps(result.prediction.to_dict(), indent=2), encoding="utf-8")

    manifest = build_manifest(
        cell=result.cell,
        graph=result.graph,
        node_results=result.node_results,
        aggregation_stats=result.aggregation_stats,
        started_at=result.started_at,
        ended_at=result.ended_at,
        context_dir=args.context_dir,
        llm_cache_hits=result.llm_cache_hits,
        timeouts=result.timeouts,
        failed_calls=result.failed_calls,
        config_path=ROOT / args.config,
        owner_path=pathlib.Path(args.owner_config),
    )
    write_manifest(cell_dir, manifest)          # last: this marks it complete
    print(f"\nwrote           {cell_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
