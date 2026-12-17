"""Property tests for the star topology (PIPELINE_SPEC.md Stage 2)."""

from __future__ import annotations

import random

import networkx as nx
import pytest

from topologies.star import StarTopology

SIZES = [1, 2, 3, 4, 16, 64, 128]


@pytest.fixture
def builder() -> StarTopology:
    return StarTopology()


@pytest.mark.parametrize("n", SIZES)
def test_exactly_n_nodes_numbered_from_zero(builder, n):
    graph = builder.build(n, random.Random(0))
    assert graph.number_of_nodes() == n
    assert sorted(graph.nodes()) == list(range(n))


@pytest.mark.parametrize("n", SIZES)
def test_acyclic(builder, n):
    assert nx.is_directed_acyclic_graph(builder.build(n, random.Random(0)))


@pytest.mark.parametrize("n", SIZES)
def test_weakly_connected(builder, n):
    assert nx.is_weakly_connected(builder.build(n, random.Random(0)))


@pytest.mark.parametrize("n", SIZES)
def test_deterministic_under_a_fixed_seed(builder, n):
    a = builder.build(n, random.Random(1234))
    b = builder.build(n, random.Random(1234))
    assert sorted(a.edges()) == sorted(b.edges())


@pytest.mark.parametrize("n", SIZES)
def test_edge_count_is_n_minus_one(builder, n):
    """Chain, star and tree must all have n-1 edges or the sweeps cost
    different amounts and stop being comparable (TEAM.md)."""
    assert builder.build(n, random.Random(0)).number_of_edges() == max(n - 1, 0)


def test_n_equals_one_is_a_lone_node():
    """n=1 is the shared anchor row; it must have no edges."""
    graph = StarTopology().build(1, random.Random(0))
    assert graph.number_of_nodes() == 1
    assert graph.number_of_edges() == 0


@pytest.mark.parametrize("n", [2, 16, 128])
def test_outward_star_has_depth_one_and_no_convergent_nodes(n):
    graph = StarTopology().build(n, random.Random(0))
    assert nx.dag_longest_path_length(graph) == 1
    assert max(d for _, d in graph.in_degree()) == 1


@pytest.mark.parametrize("n", [2, 16, 128])
def test_inward_star_makes_the_hub_convergent(n):
    graph = StarTopology(inward=True).build(n, random.Random(0))
    assert graph.in_degree(0) == n - 1
    assert nx.dag_longest_path_length(graph) == 1


def test_graph_is_independent_of_the_rng():
    """A star is fully determined by n, so two different seeds must agree."""
    a = StarTopology().build(32, random.Random(1))
    b = StarTopology().build(32, random.Random(99999))
    assert sorted(a.edges()) == sorted(b.edges())


def test_rejects_nonsense_sizes():
    with pytest.raises(ValueError):
        StarTopology().build(0, random.Random(0))
    with pytest.raises(ValueError):
        StarTopology(hub=5).build(3, random.Random(0))
