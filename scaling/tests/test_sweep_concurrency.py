"""Many cells at once against one model server (fix 5).

The runner keeps no per-cell state on itself, so one Runner can run many cells
in one event loop. They share ONE model-call semaphore, so the cap holds for
the server. run_sweep.py drives this with --cell-concurrency.
"""

from __future__ import annotations

import asyncio
import json
import pathlib
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

import pytest

from core.types import Cell, NodeResult, SlotPrediction
from orchestration.aggregate import Aggregator
from orchestration.runner import Runner, RunnerConfig
from tests.mocks import mock_context
from topologies.chain import BUILDER as CHAIN
from topologies.independent import BUILDER as INDEPENDENT
from topologies.tree import BUILDER as TREE

ROOT = pathlib.Path(__file__).resolve().parent.parent


class CountingAgent:
    """Records peak simultaneous calls; optional delay and failures."""

    def __init__(self, delay_s=0.0, fail=()):
        self.delay_s, self.fail = delay_s, set(fail)
        self.in_flight = self.peak = self.calls = 0

    async def run(self, context, seed, peer_artifacts=()):
        self.calls += 1
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(self.delay_s)
        finally:
            self.in_flight -= 1
        if (context.paper_id, seed) in self.fail:
            return NodeResult(node_id=-1, agent_seed=seed, prediction=None, error="parse_failed")
        return NodeResult(node_id=-1, agent_seed=seed, llm_calls=1,
                          prediction=SlotPrediction(f"{context.paper_id}", "increase", "yes"))


def runner(agent, concurrency=8):
    return Runner(agent, Aggregator(), RunnerConfig(seed=0, concurrency=concurrency,
                                                   retry_backoff_s=0.0))


async def run_many(r, cells, slots, root=None):
    async def one(i, graph):
        cell = Cell("t", graph.number_of_nodes(), f"PMC{i}")
        d = None if root is None else root / cell.rel_path()
        return await r.run_cell(graph, mock_context(f"PMC{i}"), cell, d, slots=slots)
    return await asyncio.gather(*(one(i, g) for i, g in enumerate(cells)))


def test_cells_sharing_one_semaphore_never_exceed_the_server_cap():
    agent = CountingAgent(delay_s=0.005)
    r = runner(agent, concurrency=6)

    async def go():
        slots = asyncio.Semaphore(6)
        return await run_many(r, [INDEPENDENT.build(16)] * 4 + [TREE.build(15)] * 2, slots)

    results = asyncio.run(go())
    assert all(res.prediction is not None for res in results)
    assert agent.peak == 6                       # saturated, and never above the cap


def test_without_a_shared_semaphore_each_cell_has_its_own_cap():
    """Documents why run_sweep must pass one: separate cells would otherwise
    multiply the load on the server."""
    agent = CountingAgent(delay_s=0.005)
    r = runner(agent, concurrency=4)

    async def go():
        cells = [INDEPENDENT.build(8)] * 3
        return await asyncio.gather(*(
            r.run_cell(g, mock_context(f"PMC{i}"), Cell("t", 8, f"PMC{i}")) for i, g in enumerate(cells)))

    asyncio.run(go())
    assert agent.peak > 4


def test_running_chain_cells_together_is_much_faster_than_one_by_one():
    """The point of the fix: chain cells are sequential inside, so only
    running several at once keeps the server busy."""
    n_cells, delay = 8, 0.01

    def timed(concurrent: bool) -> float:
        agent = CountingAgent(delay_s=delay)
        r = runner(agent, concurrency=32)
        graphs = [CHAIN.build(4)] * n_cells

        async def go():
            slots = asyncio.Semaphore(32)
            if concurrent:
                return await run_many(r, graphs, slots)
            return [await run_many(r, [g], slots) for g in graphs]

        t = time.perf_counter()
        asyncio.run(go())
        return time.perf_counter() - t

    sequential, together = timed(False), timed(True)
    assert together < sequential / 4, f"{together:.3f}s together vs {sequential:.3f}s one by one"


def test_concurrent_cells_keep_their_checkpoints_separate(tmp_path):
    """Per-cell state (the trusted-node set) must not leak between cells: a
    failure in one cell must not stop another cell's nodes being saved."""
    agent = CountingAgent(fail={("PMC0", 1)})    # node 1 of cell 0 fails

    async def go():
        return await run_many(runner(agent), [CHAIN.build(3), CHAIN.build(3)],
                              asyncio.Semaphore(8), tmp_path)

    first, second = asyncio.run(go())
    saved = lambda i: sorted(int(p.stem) for p in  # noqa: E731
                             (tmp_path / f"t/n3/PMC{i}/r0/nodes").glob("*.json"))
    assert saved(0) == [0]                        # node 1 failed, node 2 depends on it
    assert saved(1) == [0, 1, 2]                  # the other cell is untouched
    assert second.resumed_from_checkpoint == 0 and second.prediction is not None


def test_a_single_cell_without_slots_still_works():
    res = asyncio.run(runner(CountingAgent()).run_cell(
        CHAIN.build(4), mock_context(), Cell("chain", 4, "PMC_MOCK")))
    assert res.prediction is not None


# ------------------------------------------------------- gpu accounting

def _manifest(tmp_path, **kw):
    from metrics.manifest import build_manifest
    owner = tmp_path / "owner.yaml"
    owner.write_text("owner: uzayr\ntopology: chain\n", encoding="utf-8")
    ctx = tmp_path / "ctx"
    ctx.mkdir(exist_ok=True)
    (ctx / "PMC1.json").write_text("{}", encoding="utf-8")
    t0 = datetime(2026, 12, 9, tzinfo=timezone.utc)
    node = NodeResult(node_id=0, agent_seed=0, prediction=SlotPrediction("x", "increase", "yes"))
    return build_manifest(cell=Cell("independent", 1, "PMC1"), graph=INDEPENDENT.build(1),
                          node_results=[node], aggregation_stats={}, started_at=t0,
                          ended_at=t0 + timedelta(seconds=10), context_dir=ctx,
                          owner_path=owner, **kw)


def test_gpu_seconds_is_wall_clock_when_the_cell_owns_the_gpu(tmp_path):
    assert _manifest(tmp_path)["cost"]["gpu_seconds"] == 10.0


def test_gpu_seconds_is_null_when_cells_share_the_gpu(tmp_path):
    assert _manifest(tmp_path, gpu_share=None)["cost"]["gpu_seconds"] is None


def test_gpu_share_scales_gpu_seconds(tmp_path):
    assert _manifest(tmp_path, gpu_share=0.25)["cost"]["gpu_seconds"] == 2.5


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "half"])
def test_bad_gpu_share_is_refused(tmp_path, bad):
    from metrics.manifest import ManifestError
    with pytest.raises(ManifestError):
        _manifest(tmp_path, gpu_share=bad)


# ------------------------------------------------- run_sweep, end to end

needs_owner = pytest.mark.skipif(not (ROOT / "config" / "owner.yaml").exists(),
                                 reason="config/owner.yaml (gitignored) not present")
needs_context = pytest.mark.skipif(not (ROOT / "dataset" / "context").is_dir(),
                                   reason="dataset/context not present")


def _sweep(runs, cells, *extra):
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "cells.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cells), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_sweep.py"), "--cells", str(runs / "cells.jsonl"),
         "--runs-root", str(runs), "--mock-model", "--context-dir", str(ROOT / "dataset" / "context"),
         *extra], capture_output=True, text=True, cwd=ROOT, timeout=120)


CELLS = [{"topology": t, "n_agents": n, "paper_id": f"PMC_MOCK{i}", "repeat": 0}
         for i, (t, n) in enumerate([("chain", 4), ("tree", 4), ("independent", 4),
                                     ("star", 4), ("chain", 16), ("independent", 1)])]


@needs_owner
@needs_context
@pytest.mark.parametrize("concurrency,gpu_null", [(8, True), (1, False)])
def test_run_sweep_completes_every_cell_and_records_gpu_time_honestly(tmp_path, concurrency, gpu_null):
    r = _sweep(tmp_path / "runs", CELLS, "--cell-concurrency", str(concurrency))
    assert r.returncode == 0, r.stderr[-800:]
    manifests = sorted((tmp_path / "runs").glob("*/n*/*/r0/manifest.json"))
    assert len(manifests) == len(CELLS)
    gpu = [json.loads(m.read_text())["cost"]["gpu_seconds"] for m in manifests]
    assert all((g is None) == gpu_null for g in gpu)
    summaries = list((tmp_path / "runs" / "shard_summaries").glob("shard0_*.json"))
    assert len(summaries) == 1
    s = json.loads(summaries[0].read_text())
    assert s["done"] == len(CELLS) and s["gpu_seconds"] > 0 and s["cell_concurrency"] == concurrency


@needs_owner
@needs_context
def test_run_sweep_resubmission_skips_everything(tmp_path):
    _sweep(tmp_path / "runs", CELLS, "--cell-concurrency", "8")
    r = _sweep(tmp_path / "runs", CELLS, "--cell-concurrency", "8")
    assert r.returncode == 0 and f"{len(CELLS)} already complete" in r.stdout
