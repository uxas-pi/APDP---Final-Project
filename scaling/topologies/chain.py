"""
Chain topology (Uzayr): 0 -> 1 -> 2 -> ... -> n-1.

Information flows along one path. Node 0 is the only source: it reads the
paper with no peer input. Every later node receives exactly one artifact, its
predecessor's, and refines it. Node n-1 is the single sink.

The cell's answer is NOT the sink's prediction: it is the rule-based aggregate
of every successful node's prediction, the same rule for every topology (team
decision, 2026-12-09; done in orchestration/runner.py run_cell).

This is the deepest regular topology: longest path n-1 edges, so its
critical-path latency grows linearly with n while star's and tree's grow
slowly. That is the point of having it in the study.

Every edge goes from a lower id to a higher id, so the graph is acyclic by
construction rather than by check. n-1 edges, exactly like star and tree, so
the three sweeps cost the same.
"""

from __future__ import annotations

import networkx as nx

NAME = "chain"


class ChainBuilder:
    """Satisfies core.types.TopologyBuilder."""

    name = NAME

    def build(self, n: int, rng=None) -> nx.DiGraph:
        """Return the path graph on n nodes, numbered 0..n-1.

        `rng` is accepted for the TopologyBuilder protocol and deliberately
        unused: a chain's shape is fully determined by n, so every seed gives
        the same graph and topology is never a hidden source of variance.
        """
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError(f"n must be an int, got {type(n).__name__}")
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")

        g = nx.DiGraph(topology=NAME, n=n)
        g.add_nodes_from(range(n))
        g.add_edges_from((i, i + 1) for i in range(n - 1))
        return g


def source(n: int) -> int:
    """The only node with no incoming edge."""
    return 0


def sink(n: int) -> int:
    """The only node with no outgoing edge. (Its prediction is one input to
    the cell's aggregate, not the answer on its own.)"""
    return n - 1


BUILDER = ChainBuilder()
