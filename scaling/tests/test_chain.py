"""Property tests for topologies/chain.py and topologies/independent.py
(PIPELINE_SPEC.md, Stage 2): acyclic, exactly n nodes, weakly connected (chain
only), deterministic under a fixed seed, plus each shape's own guarantees."""

import importlib.util
import pathlib
import random

import networkx as nx
import pytest

from core.types import TopologyBuilder
from metrics.manifest import graph_stats
from topologies import chain, independent
from topologies import tree as tree_topology

SWEEP = [1, 4, 16, 64, 128]
ALL_N = range(1, 130)
ROOT = pathlib.Path(__file__).resolve().parent.parent


def edges(g):
    return sorted(g.edges)


def chain_of(n, seed=0):
    return chain.BUILDER.build(n, random.Random(seed))


def indep_of(n, seed=0):
    return independent.BUILDER.build(n, random.Random(seed))


# ------------------------------------------------------------------- chain

def test_chain_satisfies_protocol():
    assert isinstance(chain.ChainBuilder(), TopologyBuilder)


@pytest.mark.parametrize("n", ALL_N)
def test_chain_core_properties(n):
    g = chain_of(n)
    assert sorted(g.nodes) == list(range(n))          # exactly n nodes, 0..n-1
    assert nx.is_directed_acyclic_graph(g)
    assert nx.is_weakly_connected(g)
    assert g.number_of_edges() == n - 1               # same cost as star and tree


@pytest.mark.parametrize("n", ALL_N)
def test_chain_is_exactly_the_path(n):
    assert edges(chain_of(n)) == [(i, i + 1) for i in range(n - 1)]


@pytest.mark.parametrize("n", ALL_N)
def test_chain_acyclic_by_construction(n):
    assert all(u < v for u, v in chain_of(n).edges)


@pytest.mark.parametrize("n", ALL_N)
def test_chain_has_one_source_and_one_sink(n):
    g = chain_of(n)
    assert [v for v in g if g.in_degree(v) == 0] == [chain.source(n)]
    assert [v for v in g if g.out_degree(v) == 0] == [chain.sink(n)]
    assert max(dict(g.in_degree).values()) <= 1
    assert max(dict(g.out_degree).values()) <= 1


def test_chain_n1_is_a_single_node():
    g = chain_of(1)
    assert list(g.nodes) == [0] and g.number_of_edges() == 0
    assert chain.source(1) == chain.sink(1) == 0


def test_chain_n4_shape():
    assert edges(chain_of(4)) == [(0, 1), (1, 2), (2, 3)]


@pytest.mark.parametrize("n", SWEEP)
def test_chain_deterministic_under_fixed_seed(n):
    assert edges(chain_of(n, seed=7)) == edges(chain_of(n, seed=7))


@pytest.mark.parametrize("n", SWEEP)
def test_chain_shape_does_not_depend_on_seed(n):
    assert edges(chain_of(n, seed=1)) == edges(chain_of(n, seed=2))
    assert edges(chain.BUILDER.build(n, None)) == edges(chain_of(n))


@pytest.mark.parametrize("n,longest", [(1, 0), (4, 3), (16, 15), (64, 63), (128, 127)])
def test_chain_graph_stats_at_sweep_sizes(n, longest):
    s = graph_stats(chain_of(n))
    assert s["nodes"] == n and s["edges"] == n - 1
    assert s["longest_path"] == longest                # the deepest topology
    assert s["mean_in_degree"] == pytest.approx((n - 1) / n)


@pytest.mark.parametrize("n", SWEEP)
def test_chain_costs_the_same_as_tree(n):
    assert chain_of(n).number_of_edges() == tree_topology.BUILDER.build(n).number_of_edges()


@pytest.mark.parametrize("n", SWEEP)
def test_chain_is_deeper_than_tree_for_n_over_two(n):
    if n > 2:
        assert (nx.dag_longest_path_length(chain_of(n))
                > nx.dag_longest_path_length(tree_topology.BUILDER.build(n)))


@pytest.mark.parametrize("n", SWEEP)
def test_edge_count_matches_the_budget_estimate(n):
    spec = importlib.util.spec_from_file_location("estimate_budget", ROOT / "scripts" / "estimate_budget.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.edges("chain", n) == chain_of(n).number_of_edges()
    assert mod.edges("independent", n) == indep_of(n).number_of_edges()


# ------------------------------------------------------------- independent

def test_independent_satisfies_protocol():
    assert isinstance(independent.IndependentBuilder(), TopologyBuilder)


@pytest.mark.parametrize("n", ALL_N)
def test_independent_core_properties(n):
    g = indep_of(n)
    assert sorted(g.nodes) == list(range(n))
    assert nx.is_directed_acyclic_graph(g)
    assert g.number_of_edges() == 0


@pytest.mark.parametrize("n", [2, 4, 16, 64, 128])
def test_independent_is_deliberately_not_connected(n):
    g = indep_of(n)
    assert not nx.is_weakly_connected(g)
    assert nx.number_weakly_connected_components(g) == n
    assert all(g.in_degree(v) == 0 and g.out_degree(v) == 0 for v in g)


def test_independent_n1_is_a_single_node_and_matches_chain_n1():
    g = indep_of(1)
    assert list(g.nodes) == [0] and g.number_of_edges() == 0
    assert edges(g) == edges(chain_of(1))      # the shared n=1 row is the same graph


@pytest.mark.parametrize("n", SWEEP)
def test_independent_deterministic_and_seed_free(n):
    assert edges(indep_of(n, seed=1)) == edges(indep_of(n, seed=2)) == []
    assert edges(independent.BUILDER.build(n, None)) == []
    assert independent.sinks(n) == list(range(n))


@pytest.mark.parametrize("n", SWEEP)
def test_independent_graph_stats(n):
    s = graph_stats(indep_of(n))
    assert s["nodes"] == n and s["edges"] == 0
    assert s["longest_path"] == 0 and s["mean_in_degree"] == 0 and s["density"] == 0


# ----------------------------------------------------------------- shared

@pytest.mark.parametrize("builder", [chain.BUILDER, independent.BUILDER])
@pytest.mark.parametrize("bad,err", [(0, ValueError), (-3, ValueError),
                                     (4.0, TypeError), ("4", TypeError), (True, TypeError)])
def test_rejects_bad_n(builder, bad, err):
    with pytest.raises(err):
        builder.build(bad, random.Random(0))


@pytest.mark.parametrize("builder", [chain.BUILDER, independent.BUILDER])
def test_graphs_carry_their_topology_name(builder):
    assert builder.build(4).graph["topology"] == builder.name
