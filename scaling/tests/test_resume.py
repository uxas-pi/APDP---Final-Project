"""Checkpoints and resume after a failure (fix 4).

A checkpoint is a promise that resuming may skip the node. Only a node that
succeeded with every upstream input present may make that promise. Otherwise
a resubmitted job after a server blip skips the failed node forever, and a
node that ran without its upstream input is kept as if it had one.
"""

from __future__ import annotations

import asyncio
import json
import re

import pytest

from core.types import Cell, NodeResult, SlotPrediction
from orchestration.aggregate import Aggregator
from orchestration.runner import Runner, RunnerConfig, node_to_dict
from tests.mocks import MockAgent, mock_context
from topologies.chain import BUILDER as CHAIN
from topologies.independent import BUILDER as INDEPENDENT
from topologies.tree import BUILDER as TREE

SEED = 1000


class Agent:
    """Tags its finding with every agent it has seen (as in
    test_exchange_propagation); `fail` holds agent indices that fail."""

    def __init__(self, fail=()):
        self.fail, self.calls = set(fail), 0

    async def run(self, context, seed, peer_artifacts=()):
        self.calls += 1
        me = seed - SEED
        if me in self.fail:
            return NodeResult(node_id=-1, agent_seed=seed, prediction=None, error="parse_failed")
        seen = {me} | {int(t) for p in peer_artifacts for t in re.findall(r"A(\d+)", p.primary_finding)}
        finding = " ".join(f"A{i}" for i in sorted(seen))
        return NodeResult(node_id=-1, agent_seed=seed, llm_calls=1,
                          prediction=SlotPrediction(finding, "increase", "yes"))


def run(agent, graph, cell_dir):
    r = Runner(agent, Aggregator(), RunnerConfig(seed=SEED, retry_backoff_s=0.0))
    return asyncio.run(r.run_cell(graph, mock_context(), Cell("t", graph.number_of_nodes(), "PMC1"), cell_dir))


def files(cell_dir):
    return sorted(int(p.stem) for p in (cell_dir / "nodes").glob("*.json"))


def test_a_failed_node_is_not_checkpointed(tmp_path):
    run(Agent(fail={2}), INDEPENDENT.build(4), tmp_path)
    assert files(tmp_path) == [0, 1, 3]


def test_a_resubmitted_job_retries_the_node_that_failed(tmp_path):
    """The exact reproduction from the review: before, resubmitting with a
    healthy server made 0 calls and left the node failed."""
    first = run(Agent(fail={2}), INDEPENDENT.build(4), tmp_path)
    assert not first.by_node[2].ok

    healthy = Agent()
    second = run(healthy, INDEPENDENT.build(4), tmp_path)
    assert second.by_node[2].ok
    assert healthy.calls == 1                     # only node 2 is recomputed
    assert second.resumed_from_checkpoint == 3


def test_nodes_downstream_of_a_failure_are_not_checkpointed(tmp_path):
    """Chain 0->1->2->3 with node 1 failing: nodes 2 and 3 still run (the cell
    survives) but they ran without node 1's input, so they are not kept."""
    run(Agent(fail={1}), CHAIN.build(4), tmp_path)
    assert files(tmp_path) == [0]


def test_on_resume_the_downstream_nodes_are_redone_with_the_missing_input(tmp_path):
    run(Agent(fail={1}), CHAIN.build(4), tmp_path)
    second = run(Agent(), CHAIN.build(4), tmp_path)
    sink = second.by_node[3].prediction.primary_finding
    assert sink == "A0 A1 A2 A3"                  # node 0's work reaches the sink again
    assert second.resumed_from_checkpoint == 1


def test_in_a_tree_only_the_failed_branch_and_its_path_to_the_root_are_redone(tmp_path):
    g = TREE.build(7)                             # leaves 0-3, then 4, 5, root 6
    failed_leaf = 0
    parent = next(iter(g.successors(failed_leaf)))
    run(Agent(fail={failed_leaf}), g, tmp_path)
    kept = set(files(tmp_path))
    assert failed_leaf not in kept and parent not in kept and 6 not in kept
    assert {1, 2, 3} <= kept                      # the other leaves are kept

    second = run(Agent(), g, tmp_path)
    assert all(second.by_node[v].ok for v in g)
    assert second.resumed_from_checkpoint == len(kept)


def test_old_checkpoint_directories_with_failed_nodes_are_not_trusted(tmp_path):
    """Directories written before this fix contain failed-node files. They
    must be recomputed, not skipped."""
    nodes = tmp_path / "nodes"
    nodes.mkdir()
    ok = NodeResult(node_id=0, agent_seed=SEED, prediction=SlotPrediction("A0", "increase", "yes"))
    bad = NodeResult(node_id=1, agent_seed=SEED + 1, prediction=None, error="llm_call_failed: blip")
    downstream = NodeResult(node_id=2, agent_seed=SEED + 2, prediction=SlotPrediction("A2", "increase", "yes"))
    for r in (ok, bad, downstream):
        (nodes / f"{r.node_id}.json").write_text(json.dumps(node_to_dict(r)), encoding="utf-8")

    agent = Agent()
    res = run(agent, CHAIN.build(3), tmp_path)
    assert res.resumed_from_checkpoint == 1       # only node 0 trusted
    assert res.by_node[1].ok and res.by_node[2].ok
    assert res.by_node[2].prediction.primary_finding == "A0 A1 A2"


def test_a_checkpoint_for_a_node_not_in_this_graph_is_ignored(tmp_path):
    nodes = tmp_path / "nodes"
    nodes.mkdir()
    stray = NodeResult(node_id=99, agent_seed=SEED, prediction=SlotPrediction("A99", "increase", "yes"))
    (nodes / "99.json").write_text(json.dumps(node_to_dict(stray)), encoding="utf-8")
    res = run(Agent(), INDEPENDENT.build(2), tmp_path)
    assert sorted(res.by_node) == [0, 1] and res.resumed_from_checkpoint == 0


def test_a_fully_successful_cell_still_resumes_for_free(tmp_path):
    run(Agent(), TREE.build(7), tmp_path)
    again = Agent()
    res = run(again, TREE.build(7), tmp_path)
    assert again.calls == 0 and res.resumed_from_checkpoint == 7


def test_a_permanently_failing_node_is_retried_on_each_resume_but_the_cell_still_completes(tmp_path):
    """The cost of the rule: a node that can never succeed is attempted again
    whenever its cell is resumed. Resume only happens to cells without a
    manifest, and run_sweep's --max-attempts bounds that."""
    for _ in range(2):
        res = run(Agent(fail={1}), INDEPENDENT.build(3), tmp_path)
        assert res.prediction is not None and not res.by_node[1].ok
    assert files(tmp_path) == [0, 2]
