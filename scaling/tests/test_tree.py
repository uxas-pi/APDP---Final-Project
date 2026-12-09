"""Property tests for topologies/tree.py (PIPELINE_SPEC.md, Stage 2):
acyclic, exactly n nodes, weakly connected, deterministic under a fixed seed,
plus the tree-specific shape guarantees."""

import math
import random

import networkx as nx
import pytest

from core.types import TopologyBuilder
from metrics.manifest import graph_stats
from topologies.tree import BUILDER, TreeBuilder, root

SWEEP = [1, 4, 16, 64, 128]
ALL_N = range(1, 130)


def build(n, seed=0):
    return BUILDER.build(n, random.Random(seed))


def edges(g):
    return sorted(g.edges)


def test_satisfies_protocol():
    assert isinstance(TreeBuilder(), TopologyBuilder)


@pytest.mark.parametrize("n", ALL_N)
def test_core_properties(n):
    g = build(n)
    assert sorted(g.nodes) == list(range(n))          # exactly n nodes, 0..n-1
    assert nx.is_directed_acyclic_graph(g)
    assert nx.is_weakly_connected(g)
    assert g.number_of_edges() == n - 1               # same cost as chain and star


@pytest.mark.parametrize("n", ALL_N)
def test_acyclic_by_construction(n):
    # every edge goes from a lower id to a higher id, so no cycle can exist
    assert all(u < v for u, v in build(n).edges)


@pytest.mark.parametrize("n", ALL_N)
def test_single_sink_at_root(n):
    g = build(n)
    sinks = [v for v in g if g.out_degree(v) == 0]
    assert sinks == [root(n)]
    assert all(g.out_degree(v) == 1 for v in g if v != root(n))


@pytest.mark.parametrize("n", ALL_N)
def test_binary(n):
    g = build(n)
    assert max(dict(g.in_degree).values()) <= 2
    # at most one internal node has a single child (the last one in heap order)
    assert sum(1 for v in g if g.in_degree(v) == 1) <= 1


@pytest.mark.parametrize("n", ALL_N)
def test_balanced(n):
    g = build(n)
    depth = nx.shortest_path_length(g.reverse(copy=False), source=root(n))
    leaves = [v for v in g if g.in_degree(v) == 0]
    leaf_depths = {depth[v] for v in leaves}
    assert max(leaf_depths) - min(leaf_depths) <= 1
    assert nx.dag_longest_path_length(g) == int(math.log2(n))


def test_n1_is_a_single_node():
    g = build(1)
    assert list(g.nodes) == [0] and g.number_of_edges() == 0


def test_n4_shape():
    # heap: root(3) <- 2, 1 ; 2 <- 0
    assert edges(build(4)) == [(0, 2), (1, 3), (2, 3)]


@pytest.mark.parametrize("n", SWEEP)
def test_deterministic_under_fixed_seed(n):
    assert edges(build(n, seed=7)) == edges(build(n, seed=7))


@pytest.mark.parametrize("n", SWEEP)
def test_shape_does_not_depend_on_seed(n):
    assert edges(build(n, seed=1)) == edges(build(n, seed=2))
    assert edges(BUILDER.build(n, None)) == edges(build(n))


@pytest.mark.parametrize("n,longest", [(1, 0), (4, 2), (16, 4), (64, 6), (128, 7)])
def test_graph_stats_at_sweep_sizes(n, longest):
    s = graph_stats(build(n))
    assert s["nodes"] == n and s["edges"] == n - 1
    assert s["longest_path"] == longest
    assert s["mean_in_degree"] == pytest.approx((n - 1) / n)


@pytest.mark.parametrize("bad,err", [(0, ValueError), (-3, ValueError),
                                     (4.0, TypeError), ("4", TypeError), (True, TypeError)])
def test_rejects_bad_n(bad, err):
    with pytest.raises(err):
        BUILDER.build(bad, random.Random(0))
