"""The star topology. Vrishab owns this file.

One hub, n-1 spokes, n-1 edges - the same edge count as chain and tree, so the
three sweeps cost the same and are directly comparable (TEAM.md).

    n = 1        0                     no edges
    n = 5        0 -> 1, 2, 3, 4       hub broadcasts to every spoke

DIRECTION OF THE EDGES - worth agreeing as a team
-------------------------------------------------
A star can point two ways and they are different experiments:

  outward (default)  hub -> spokes.  The hub forms an opinion first, every
                     spoke then refines it in parallel. Depth 2. Every spoke
                     has in-degree 1, so no node needs input aggregation.

  inward             spokes -> hub.  n-1 agents work independently, then one
                     hub synthesises all of them. Depth 2, but the hub is a
                     convergent node with in-degree n-1, which exercises the
                     "aggregate inputs before the node runs" path.

Both have n-1 edges and both cost the same. Outward is the default here
because it keeps every node's in-degree at 1, which isolates the topology
variable from the aggregation variable - if the hub also aggregated, a
difference between star and chain could be caused by the aggregator rather
than by the graph. Flip it with StarTopology(inward=True) if the team prefers
the synthesising reading.

Whichever is chosen must be fixed before core-v1 and used by all three of us.
"""

from __future__ import annotations

import networkx as nx

NAME = "star"


class StarBuilder:
    """Builds a star DAG. Satisfies core.types.TopologyBuilder."""

    name = NAME

    def __init__(self, *, inward: bool = False, hub: int = 0) -> None:
        self.inward = inward
        self.hub = hub

    def build(self, n: int, rng=None) -> nx.DiGraph:
        """Return a star DAG with exactly n nodes numbered 0..n-1.

        `rng` is accepted for the TopologyBuilder protocol and deliberately
        unused: a star is fully determined by n, so there is nothing to
        randomise. It defaults to None so that build(n) works, matching
        ChainBuilder, TreeBuilder and IndependentBuilder - a sweep driver
        that dispatches by name must be able to call all four the same way.

        The hub is node 0 rather than a random node so that the hub always
        carries the same agent seed (experiment.seed + 0) across runs.
        """
        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}")
        if not 0 <= self.hub < n:
            raise ValueError(f"hub {self.hub} is not a node of a graph with n={n}")

        graph = nx.DiGraph()
        graph.add_nodes_from(range(n))

        # n == 1 is the shared anchor row: a single node and no edges.
        if n > 1:
            spokes = (i for i in range(n) if i != self.hub)
            if self.inward:
                graph.add_edges_from((spoke, self.hub) for spoke in spokes)
            else:
                graph.add_edges_from((self.hub, spoke) for spoke in spokes)

        # Acyclic by construction: every edge joins the hub to a non-hub node
        # in one fixed direction, so no cycle can be formed. The assertion is
        # a guard against a future edit, not a runtime check we rely on.
        assert nx.is_directed_acyclic_graph(graph), "star must be acyclic"
        return graph


#: The three other topologies are named <Name>Builder; this alias keeps any
#: earlier import of StarTopology working.
StarTopology = StarBuilder
