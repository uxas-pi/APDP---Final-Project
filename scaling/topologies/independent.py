"""
Independent topology (Uzayr): n nodes, no edges. The control row.

Every agent reads the paper alone, with no peer input, and the cell's answer
is the aggregate of all n predictions, the same rule as every other topology. Comparing this against chain, star and
tree separates "more samples" (independent) from "more collaboration" (the
others), which is what the topology axis is for.

n == 1 is this same graph, a single node with no edges. The shared n=1 row is
therefore built by this module and appears once, not once per topology.

Unlike the other three, this graph is NOT weakly connected for n > 1. That is
by design, not a defect: connectivity would mean communication.
"""

from __future__ import annotations

import networkx as nx

NAME = "independent"


class IndependentBuilder:
    """Satisfies core.types.TopologyBuilder."""

    name = NAME

    def build(self, n: int, rng=None) -> nx.DiGraph:
        """Return n isolated nodes, numbered 0..n-1. `rng` is unused: there is
        nothing to randomise, so every seed gives the same graph."""
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError(f"n must be an int, got {type(n).__name__}")
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")

        g = nx.DiGraph(topology=NAME, n=n)
        g.add_nodes_from(range(n))
        return g


def sinks(n: int) -> list[int]:
    """Every node is a sink: the answer aggregates all of them."""
    return list(range(n))


BUILDER = IndependentBuilder()
