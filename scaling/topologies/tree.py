"""
Tree topology (Banu): a balanced binary in-tree.

Information flows UP. Leaves are source agents that read the paper with no
peer input; every internal agent receives its two children's artifacts; the
root is the single sink. Each internal node has in-degree 2 (one may have 1),
so this topology exercises convergent aggregation at every level, with log2(n)
levels.

The cell's answer is NOT the root's prediction: it is the rule-based aggregate
of every successful node's prediction, the same rule for every topology (team
decision, 2026-12-09; done in orchestration/runner.py run_cell). Accepted with
it: at each convergent node the aggregator keeps one branch's free text, so
the root's own free text descends from only part of the leaves.

Shape: the complete binary tree on n nodes, i.e. heap order. In heap order the
root is position 0 and the children of position h are 2h+1 and 2h+2, which
fills each level left to right and keeps leaf depths within one of each other
for every n, not only for n = 2^k - 1.

Numbering: node id = n - 1 - heap position. So the root is node n-1, the
leaves get the lowest ids, and EVERY EDGE GOES FROM A LOWER ID TO A HIGHER ID.
That is what makes the graph acyclic by construction rather than by check: a
cycle would need some edge to go downward in id. It also matches chain's
0 -> 1 -> ... -> n-1 convention.

n-1 edges, longest path floor(log2 n) edges, one sink.
"""

from __future__ import annotations

import networkx as nx

NAME = "tree"
BRANCHING = 2


class TreeBuilder:
    """Satisfies core.types.TopologyBuilder."""

    name = NAME

    def build(self, n: int, rng=None) -> nx.DiGraph:
        """Return the balanced binary in-tree on n nodes, numbered 0..n-1.

        `rng` is accepted for the TopologyBuilder protocol and deliberately
        unused: the tree's shape is fully determined by n, so every seed gives
        the same graph and topology is never a hidden source of variance.
        """
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError(f"n must be an int, got {type(n).__name__}")
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")

        g = nx.DiGraph(topology=NAME, n=n)
        g.add_nodes_from(range(n))
        for child_pos in range(1, n):
            parent_pos = (child_pos - 1) // BRANCHING
            g.add_edge(_node(child_pos, n), _node(parent_pos, n))
        return g


def _node(heap_pos: int, n: int) -> int:
    return n - 1 - heap_pos


def root(n: int) -> int:
    """The sink: the only node with no outgoing edge. (Its prediction is one
    input to the cell's aggregate, not the answer on its own.)"""
    return n - 1


BUILDER = TreeBuilder()
