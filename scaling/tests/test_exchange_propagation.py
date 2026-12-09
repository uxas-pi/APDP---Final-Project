"""Does information actually travel along the graph?

A tracing agent writes, into its prediction, the tag of every agent whose
output has reached it, directly or through a peer artifact. If the runner
drops an artifact anywhere on an edge, the tag of everything upstream of that
point disappears from the sink.

This is the test that the one-hop bug would have failed: before the fix,
node 4 of a 5-node chain saw only agents 3 and 4.
"""

from __future__ import annotations

import asyncio
import json
import random
import re

import pytest

from core.types import Cell, NodeResult, SlotPrediction
from orchestration.aggregate import Aggregator
from orchestration.runner import Runner, RunnerConfig
from tests.mocks import mock_context
from topologies.chain import BUILDER as CHAIN
from topologies.independent import BUILDER as INDEPENDENT
from topologies.star import StarBuilder
from topologies.tree import BUILDER as TREE, root

SEED = 1000
TAG = re.compile(r"A(\d+)")


def tags(text: str) -> set[int]:
    return {int(t) for t in TAG.findall(text)}


class TracingAgent:
    """Satisfies core.types.Agent. Its finding lists every agent tag it can see."""

    def __init__(self):
        self.calls: list[tuple[int, tuple[str, ...]]] = []

    async def run(self, context, seed, peer_artifacts=()):
        seen = {seed - SEED}
        for p in peer_artifacts:
            seen |= tags(p.primary_finding)
        self.calls.append((seed - SEED, tuple(p.primary_finding for p in peer_artifacts)))
        finding = " ".join(f"A{i}" for i in sorted(seen))
        pred = SlotPrediction(finding, "increase", "yes", reasoning=f"private {seed}")
        return NodeResult(node_id=-1, agent_seed=seed, prediction=pred, llm_calls=1)


def run_graph(graph, rounds=3):
    agent = TracingAgent()
    r = Runner(agent, Aggregator(), RunnerConfig(seed=SEED, max_rounds_per_edge=rounds))
    cell = Cell("t", graph.number_of_nodes(), "PMC1")
    res = asyncio.run(r.run_cell(graph, mock_context(), cell))
    return res, agent


def final(res, node) -> set[int]:
    return tags(res.node_results[node].prediction.primary_finding)


@pytest.mark.parametrize("n", [2, 3, 5, 16, 64])
@pytest.mark.parametrize("rounds", [1, 3])
def test_chain_sink_has_seen_every_node(n, rounds):
    res, _ = run_graph(CHAIN.build(n), rounds)
    assert final(res, n - 1) == set(range(n))


@pytest.mark.parametrize("n", [5, 16])
def test_every_chain_node_has_seen_all_of_its_ancestors(n):
    res, _ = run_graph(CHAIN.build(n))
    for i in range(n):
        assert set(range(i + 1)) <= final(res, i), f"node {i}"


def reached(agent: TracingAgent, node: int) -> set[int]:
    """Every agent tag shown to any call made AS this node. At a convergent
    node the per-edge results are then merged by the rule-based aggregator,
    which SELECTS a representative free-text value rather than writing a new
    one, so the merged finding keeps one branch's text. That is the
    aggregator's design (votes merge categoricals, lists are unioned); what
    the runner must guarantee is that every branch reaches the node."""
    out = {node}
    for who, peers in agent.calls:
        if who == node:
            for p in peers:
                out |= tags(p)
    return out


@pytest.mark.parametrize("graph", [TREE.build(3), TREE.build(16), TREE.build(64),
                                   StarBuilder(inward=True).build(16), CHAIN.build(16)])
def test_no_artifact_is_dropped_on_any_edge(graph):
    """What the edge fix guarantees, for every topology: each node's calls are
    shown the finished artifact of every direct predecessor."""
    res, agent = run_graph(graph)
    for v in graph:
        for u in graph.predecessors(v):
            u_final = res.node_results[u].prediction.primary_finding
            shown = {p for who, peers in agent.calls if who == u for p in peers}
            assert u_final in shown, f"edge {u}->{v}: upstream artifact never shown"
            assert tags(u_final) <= reached(agent, v), f"edge {u}->{v}"


def test_tree_root_sees_both_children_in_a_three_node_tree():
    _, agent = run_graph(TREE.build(3))
    assert reached(agent, root(3)) == {0, 1, 2}


@pytest.mark.parametrize("n", [7, 15, 64])
def test_deep_tree_root_sees_only_part_of_the_leaves_free_text_by_design(n):
    """KNOWN PROPERTY, NOT A RUNNER FAULT, recorded so it is a decision rather
    than a surprise. Each convergent node keeps one branch's free text (the
    aggregator selects, it does not write), so in a deep tree the root is
    shown free text descended from only part of the leaves. Categorical slots
    still vote and list slots are still unioned at every level. If the team
    changes how convergent nodes merge, this test is expected to change."""
    _, agent = run_graph(TREE.build(n))
    seen = reached(agent, root(n))
    assert root(n) in seen and len(seen) < n


@pytest.mark.parametrize("n", [4, 16])
def test_every_spoke_reaches_the_inward_star_hub(n):
    _, agent = run_graph(StarBuilder(inward=True).build(n))
    assert reached(agent, 0) == set(range(n))


def test_convergent_node_keeps_one_branchs_free_text_by_design():
    """Documents the aggregator's behaviour so a change to it is noticed:
    at the root of a 3-node tree the merged finding carries one child only."""
    res, _ = run_graph(TREE.build(3))
    got = final(res, root(3))
    assert root(3) in got and len(got & {0, 1}) == 1


@pytest.mark.parametrize("n", [4, 16])
def test_outward_star_spokes_have_seen_the_hub(n):
    res, _ = run_graph(StarBuilder().build(n))
    for spoke in range(1, n):
        assert {0, spoke} <= final(res, spoke)


@pytest.mark.parametrize("n", [4, 16])
def test_independent_nodes_see_nobody(n):
    res, agent = run_graph(INDEPENDENT.build(n))
    assert all(final(res, i) == {i} for i in range(n))
    assert all(peers == () for _, peers in agent.calls)


@pytest.mark.parametrize("graph", [CHAIN.build(16), TREE.build(16), StarBuilder(inward=True).build(16)])
def test_every_call_sees_at_most_two_artifacts(graph):
    _, agent = run_graph(graph)
    assert max(len(peers) for _, peers in agent.calls) <= 2


def test_first_critic_call_on_an_edge_sees_the_upstream_nodes_own_artifact():
    """On edge 1->2 of a chain, the critic (agent 1) must be shown node 1's
    finished prediction, which already carries agent 0."""
    res, agent = run_graph(CHAIN.build(3))
    node1_final = res.node_results[1].prediction.primary_finding
    critic_calls = [peers for who, peers in agent.calls if who == 1 and len(peers) == 2]
    assert critic_calls and critic_calls[0][0] == node1_final
    assert 0 in tags(critic_calls[0][0])


@pytest.mark.parametrize("n,rounds", [(4, 1), (4, 3), (16, 3)])
def test_call_count_still_matches_the_budget(n, rounds):
    _, agent = run_graph(CHAIN.build(n), rounds)
    assert len(agent.calls) == n + (n - 1) * 2 * rounds


def test_reasoning_still_never_crosses_an_edge():
    _, agent = run_graph(TREE.build(15))
    assert all("private" not in p for _, peers in agent.calls for p in peers)


# ------------------------------------------- the cell's answer (fix 2)
# Team decision, 2026-12-09: the cell's answer is the rule-based aggregate of
# every successful node, for every topology. Not the sink's prediction.

class RecordingAggregator(Aggregator):
    def __init__(self):
        super().__init__()
        self.inputs: list[tuple] = []

    def combine(self, predictions):
        self.inputs.append(predictions)
        return super().combine(predictions)


@pytest.mark.parametrize("graph", [CHAIN.build(5), TREE.build(7), StarBuilder().build(5),
                                   StarBuilder(inward=True).build(5), INDEPENDENT.build(5)])
def test_cell_answer_aggregates_every_node_not_just_the_sink(graph):
    agent, agg = TracingAgent(), RecordingAggregator()
    r = Runner(agent, agg, RunnerConfig(seed=SEED))
    res = asyncio.run(r.run_cell(graph, mock_context(), Cell("t", graph.number_of_nodes(), "PMC1")))
    final_call = agg.inputs[-1]                                   # the cell-level combine
    n = graph.number_of_nodes()
    assert len(final_call) == n
    assert res.aggregation_stats["n_agents"] == n
    assert {p.primary_finding for p in final_call} == \
        {nr.prediction.primary_finding for nr in res.node_results}
    assert all(p.reasoning == "" for p in final_call)             # artifacts only


def test_failed_nodes_are_left_out_of_the_cell_answer():
    class FailOne(TracingAgent):
        async def run(self, context, seed, peer_artifacts=()):
            if seed - SEED == 2:
                return NodeResult(node_id=-1, agent_seed=seed, prediction=None, error="parse_failed")
            return await super().run(context, seed, peer_artifacts)

    agg = RecordingAggregator()
    r = Runner(FailOne(), agg, RunnerConfig(seed=SEED))
    res = asyncio.run(r.run_cell(INDEPENDENT.build(4), mock_context(), Cell("t", 4, "PMC1")))
    assert len(agg.inputs[-1]) == 3 and res.aggregation_stats["n_agents"] == 3


def test_real_agent_prompt_shows_both_artifacts_on_an_edge():
    """The real AnchorAgent, with a scripted client, inside the runner: every
    exchange call's prompt carries two numbered peer predictions."""
    from agents.agent import AnchorAgent, Completion

    good = json.dumps({"primary_finding": "X", "direction_of_effect": "decrease",
                       "primary_outcome_met": "yes", "mechanism_proposed": None,
                       "null_or_negative_results": [], "authors_stated_limitation": None})

    class Client:
        def __init__(self):
            self.prompts = []

        async def complete(self, messages, **kw):
            self.prompts.append(messages[1]["content"])
            return Completion(good, 1, 1, "stop")

    client = Client()
    agent = AnchorAgent(client, model="m", temperature=0.8, top_p=0.95, max_tokens=800)
    r = Runner(agent, Aggregator(), RunnerConfig(seed=SEED, max_rounds_per_edge=1))
    asyncio.run(r.run_cell(CHAIN.build(2), mock_context(), Cell("chain", 2, "PMC1")))
    exchange = [p for p in client.prompts if "<peer_predictions>" in p]
    assert len(exchange) == 2                                  # critic + actor, one round
    assert all("Prediction 2:" in p and "Prediction 3:" not in p for p in exchange)
