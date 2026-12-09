"""Tests for the orchestrator (PIPELINE_SPEC.md Stage 3).

The four that matter most, in the order they would hurt if they failed:

  artifact-only propagation   silent context blow-up at n=128
  the turn cap                silent cost blow-up, budget estimates wrong
  checkpoint and resume       a timed-out job redoes work it already paid for
  concurrency                 n=128 runs serially and the sweep never finishes
"""

from __future__ import annotations

import asyncio
import json
import random

import networkx as nx
import pytest

from core.types import Cell
from orchestration.aggregate import Aggregator
from orchestration.runner import Runner, RunnerConfig, graph_metrics
from tests.mocks import MockAgent, mock_context
from topologies.star import StarTopology


def build(n: int) -> nx.DiGraph:
    return StarTopology().build(n, random.Random(0))


def runner(agent, **overrides) -> Runner:
    settings = dict(seed=100, concurrency=32, max_rounds_per_edge=3,
                    request_timeout_s=5.0, max_retries=2, retry_backoff_s=0.0)
    settings.update(overrides)
    return Runner(agent, Aggregator(), RunnerConfig(**settings))


def run(coro):
    return asyncio.run(coro)


def cell(n: int) -> Cell:
    return Cell(topology="star", n_agents=n, paper_id="PMC0000001", repeat=0)


# ------------------------------------------------- artifact-only propagation

@pytest.mark.parametrize("n", [2, 4, 16])
def test_no_agent_ever_sees_a_peer_reasoning_string(n):
    """The single easiest thing to get subtly wrong. MockAgent returns a
    non-empty reasoning, so if as_artifact() is ever skipped it shows up here."""
    agent = MockAgent()
    run(runner(agent).run_cell(build(n), mock_context(), cell(n)))

    leaked = [c for c in agent.calls if any(r for r in c.peer_reasonings)]
    assert not leaked, f"{len(leaked)} calls received a peer's private reasoning"


def test_aggregated_prediction_carries_no_reasoning():
    agent = MockAgent()
    result = run(runner(agent).run_cell(build(8), mock_context(), cell(8)))
    assert result.prediction.reasoning == ""


# --------------------------------------------------------------- turn cap

@pytest.mark.parametrize("rounds", [1, 2, 3])
def test_calls_match_the_budget_formula(rounds):
    """estimate_budget.py assumes n + edges * 2 * rounds. If the cap is not a
    loop counter, this number drifts and every budget is wrong."""
    n = 6
    agent = MockAgent()
    run(runner(agent, max_rounds_per_edge=rounds).run_cell(build(n), mock_context(), cell(n)))

    edges = build(n).number_of_edges()
    assert agent.call_count == n + edges * 2 * rounds


def test_cap_holds_even_when_agents_keep_changing_their_answer():
    """vary_by_seed keeps the artifact moving, so only the counter can stop it."""
    n = 4
    agent = MockAgent(vary_by_seed=True)
    run(runner(agent, max_rounds_per_edge=3).run_cell(build(n), mock_context(), cell(n)))
    assert agent.call_count == n + (n - 1) * 2 * 3


# ------------------------------------------------------------ concurrency

def test_same_depth_nodes_run_concurrently():
    """A star's spokes are all one layer. Serial execution would make n=128
    take 128x longer than it needs to and the sweep would never finish."""
    n = 16
    agent = MockAgent(delay_s=0.01)
    run(runner(agent, concurrency=32).run_cell(build(n), mock_context(), cell(n)))
    assert agent.max_concurrent > 1


def test_concurrency_limit_is_respected():
    n = 16
    agent = MockAgent(delay_s=0.01)
    run(runner(agent, concurrency=2).run_cell(build(n), mock_context(), cell(n)))
    assert agent.max_concurrent <= 2


def test_topological_order_is_respected():
    """The hub must finish before any spoke starts, or spokes refine nothing."""
    n = 8
    agent = MockAgent()
    run(runner(agent).run_cell(build(n), mock_context(), cell(n)))
    # The hub's baseline is the very first call of the cell.
    assert agent.calls[0].node_seed == 100 + 0


# ------------------------------------------------------ checkpoint / resume

def test_each_node_is_checkpointed_as_it_completes(tmp_path):
    n = 5
    run(runner(MockAgent()).run_cell(build(n), mock_context(), cell(n), tmp_path))
    written = sorted(p.name for p in (tmp_path / "nodes").glob("*.json"))
    assert written == [f"{i}.json" for i in sorted(range(n), key=str)]


def test_resume_skips_completed_nodes_and_costs_nothing(tmp_path):
    n = 5
    first = MockAgent()
    run(runner(first).run_cell(build(n), mock_context(), cell(n), tmp_path))

    second = MockAgent()
    result = run(runner(second).run_cell(build(n), mock_context(), cell(n), tmp_path))

    assert second.call_count == 0, "a fully checkpointed cell must make no calls"
    assert result.resumed_from_checkpoint == n
    assert result.prediction is not None


def test_partial_resume_only_recomputes_missing_nodes(tmp_path):
    n = 5
    run(runner(MockAgent()).run_cell(build(n), mock_context(), cell(n), tmp_path))
    (tmp_path / "nodes" / "3.json").unlink()

    agent = MockAgent()
    run(runner(agent).run_cell(build(n), mock_context(), cell(n), tmp_path))
    assert 0 < agent.call_count < n + (n - 1) * 2 * 3


def test_a_corrupt_checkpoint_is_recomputed_not_trusted(tmp_path):
    n = 4
    run(runner(MockAgent()).run_cell(build(n), mock_context(), cell(n), tmp_path))
    (tmp_path / "nodes" / "2.json").write_text("{ this is not json", encoding="utf-8")

    agent = MockAgent()
    result = run(runner(agent).run_cell(build(n), mock_context(), cell(n), tmp_path))
    assert agent.call_count > 0
    assert result.prediction is not None


def test_checkpoints_round_trip(tmp_path):
    n = 4
    run(runner(MockAgent()).run_cell(build(n), mock_context(), cell(n), tmp_path))
    payload = json.loads((tmp_path / "nodes" / "1.json").read_text(encoding="utf-8"))
    assert payload["node_id"] == 1
    assert payload["prediction"]["direction_of_effect"]


# --------------------------------------------------------------- failures

def test_one_dead_node_does_not_kill_the_cell():
    n = 6
    agent = MockAgent(fail_on_nodes={100 + 3})
    result = run(runner(agent).run_cell(build(n), mock_context(), cell(n)))
    assert result.prediction is not None
    assert sum(1 for r in result.node_results if not r.ok) == 1


def test_a_cell_where_every_node_fails_reports_failure():
    n = 4
    agent = MockAgent(fail_on_nodes={100 + i for i in range(n)})
    result = run(runner(agent).run_cell(build(n), mock_context(), cell(n)))
    assert result.prediction is None
    assert result.ok is False


def test_a_hanging_agent_times_out_rather_than_stalling_the_job():
    n = 2
    agent = MockAgent(delay_s=5.0)
    result = run(runner(agent, request_timeout_s=0.05, max_retries=1)
                 .run_cell(build(n), mock_context(), cell(n)))
    assert result.timeouts > 0


# ---------------------------------------------------------------- metrics

def test_cell_result_hands_over_cleanly_to_the_manifest(tmp_path):
    """The seam between the runner and metrics/manifest.py.

    CellResult carries raw material only; the manifest derives every number
    that reaches manifest.json. This asserts the handover works, rather than
    re-checking figures the manifest owns - duplicating them here is what
    produced two different critical_path_s definitions in the first place.
    """
    n = 8
    result = run(runner(MockAgent()).run_cell(build(n), mock_context(), cell(n)))

    from metrics.manifest import build_manifest, validate_manifest

    context_dir = tmp_path / "context"
    context_dir.mkdir()
    (context_dir / "PMC_MOCK.json").write_text("{}", encoding="utf-8")

    # owner.yaml is gitignored, so a fresh clone has none. Supplying one keeps
    # this test independent of whoever is running it.
    owner_path = tmp_path / "owner.yaml"
    owner_path.write_text("owner: vrishab\ntopology: star\nextra_rows: []\n",
                          encoding="utf-8")

    manifest = build_manifest(
        owner_path=owner_path,
        cell=result.cell,
        graph=result.graph,
        node_results=result.node_results,
        aggregation_stats=result.aggregation_stats,
        started_at=result.started_at,
        ended_at=result.ended_at,
        context_dir=context_dir,
        llm_cache_hits=result.llm_cache_hits,
        timeouts=result.timeouts,
    )
    validate_manifest(manifest)

    assert manifest["graph"]["nodes"] == n
    assert manifest["graph"]["edges"] == n - 1
    assert manifest["cost"]["llm_calls"] > 0
    assert manifest["latency"]["wall_clock_s"] >= 0
    assert manifest["latency"]["critical_path_s"] >= 0


def test_aggregation_stats_reach_the_result():
    n = 8
    result = run(runner(MockAgent()).run_cell(build(n), mock_context(), cell(n)))
    assert result.aggregation_stats["n_agents"] == n
    assert "direction_of_effect" in result.aggregation_stats["categorical"]


def test_n_equals_one_is_a_single_call_and_no_aggregation_effect():
    agent = MockAgent()
    result = run(runner(agent).run_cell(build(1), mock_context(), cell(1)))
    assert agent.call_count == 1
    assert result.prediction is not None
    assert result.graph.number_of_edges() == 0


# ------------------------------------------------------------------- scale

def test_n_128_completes_and_stays_linear():
    """Run the biggest cell against the mock before paying for a GPU. A
    semaphore bug or an accidental O(n^2) context build shows up here and
    costs nothing to find."""
    n = 128
    agent = MockAgent()
    result = run(runner(agent).run_cell(build(n), mock_context(), cell(n)))

    assert result.prediction is not None
    assert agent.call_count == n + (n - 1) * 2 * 3
    # Linear, not quadratic: every call sees at most two peer artifacts (both
    # sides of one edge), however large n gets.
    assert max(c.n_peer_artifacts for c in agent.calls) <= 2


# ------------------------------------------- the agent does not know its id

def test_failed_nodes_are_stamped_with_their_real_node_id(tmp_path):
    """agents/agent.py returns UNSET_NODE_ID (-1) and documents that the
    runner overwrites it. Two failures in one cell would otherwise both
    checkpoint to -1.json and overwrite each other.

    MockAgent sets node_id=seed, so this uses an agent that mimics the real
    one by always returning -1 - the only way to catch the contract.
    """
    from core.types import NodeResult

    class UnsetIdAgent:
        async def run(self, context, seed, peer_artifacts=()):
            return NodeResult(node_id=-1, agent_seed=seed, prediction=None,
                              llm_calls=1, error="parse failed")

    n = 4
    result = run(runner(UnsetIdAgent()).run_cell(build(n), mock_context(), cell(n), tmp_path))

    written = sorted(p.stem for p in (tmp_path / "nodes").glob("*.json"))
    assert "-1" not in written, "a failed node checkpointed under the unset id"
    # Failed nodes are not checkpointed at all (tests/test_resume.py), so the
    # id contract is checked on the in-memory results instead.
    assert written == []
    assert sorted(result.by_node) == list(range(n))
    assert all(r.node_id == i for i, r in result.by_node.items())
    assert sum(1 for r in result.node_results if not r.ok) == n


def test_critical_path_matches_the_manifest_definition():
    """metrics.manifest is the authority for manifest.json; this copy must
    agree with it, or the orchestration-overhead figure depends on which
    code path filled the manifest."""
    from metrics.manifest import critical_path_s as manifest_version
    from orchestration.runner import critical_path_s as runner_version

    graph = build(8)
    seconds = {node: 0.1 * (node + 1) for node in graph.nodes()}
    assert runner_version(graph, seconds) == manifest_version(graph, seconds)
