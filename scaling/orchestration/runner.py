"""Executes one topology over one paper. Vrishab owns this file.

One call to `Runner.run_cell` is one cell of the sweep: a (topology, n, paper,
repeat) tuple, as defined in core.types.Cell.

WHAT THE SPEC REQUIRES, AND WHERE IT IS DONE
--------------------------------------------
  nodes in topological order, same depth concurrently    _run_layer
  every edge a critic/actor exchange, capped at 3        _exchange
  as_artifact() at every edge                            _exchange, _peer_inputs
  aggregate inputs at convergent nodes                   _run_node
  checkpoint each NodeResult as it completes             _save_node
  LLM cache on (model, prompt_hash, temperature, seed)   orchestration/cache.py

THE TURN CAP IS A LOOP COUNTER
------------------------------
`while rounds < max_rounds` in _exchange, not an instruction in a prompt. A
prompt-level cap is a request; a loop counter is a guarantee. The cost model in
scripts/estimate_budget.py assumes exactly `n + edges * 2 * rounds` calls, and
that only holds if the cap is enforced here.

ARTIFACT-ONLY PROPAGATION
-------------------------
Nothing reaches another agent except through `.as_artifact()`, which strips
`reasoning`. This is what keeps context growth linear in n rather than
quadratic: a concatenated transcript works fine at n=4 and blows the context
window at n=128. tests/test_runner.py asserts no agent ever sees a non-empty
peer reasoning string.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import pathlib
import tempfile
import time
from datetime import datetime, timezone

import networkx as nx

from core.types import Cell, NodeResult, PaperContext, SlotPrediction, ToolCall


# --------------------------------------------------------------------- config

@dataclasses.dataclass(frozen=True)
class RunnerConfig:
    """The orchestration knobs, read from config/experiment.yaml."""

    seed: int = 0
    concurrency: int = 32
    max_rounds_per_edge: int = 3
    request_timeout_s: float = 120.0
    max_retries: int = 3
    checkpoint_every_node: bool = True
    seed_per_agent: bool = True

    @classmethod
    def from_config(cls, config: dict) -> RunnerConfig:
        experiment = config.get("experiment") or {}
        orchestration = config.get("orchestration") or {}
        model = config.get("model") or {}
        return cls(
            seed=int(experiment.get("seed", 0)),
            concurrency=int(orchestration.get("concurrency", 32)),
            max_rounds_per_edge=int(orchestration.get("max_rounds_per_edge", 3)),
            request_timeout_s=float(orchestration.get("request_timeout_s", 120.0)),
            max_retries=int(orchestration.get("max_retries", 3)),
            checkpoint_every_node=bool(orchestration.get("checkpoint_every_node", True)),
            seed_per_agent=bool(model.get("seed_per_agent", True)),
        )


@dataclasses.dataclass
class CellResult:
    """Everything one cell produced: raw material only.

    Deliberately carries no cost / latency / reliability / graph dictionaries.
    metrics.manifest computes all of those from node_results and the graph,
    and it is the authority for what lands in manifest.json. A second copy
    here would mean two implementations of one published number - which is
    exactly what happened with critical_path_s, where this module summed
    per-layer wall times while the manifest summed the slowest dependent
    chain. One source, no divergence.

    Everything build_manifest needs, and nothing it derives itself:

        build_manifest(cell=r.cell, graph=r.graph,
                       node_results=r.node_results,
                       aggregation_stats=r.aggregation_stats,
                       started_at=r.started_at, ended_at=r.ended_at,
                       context_dir=..., llm_cache_hits=r.llm_cache_hits,
                       timeouts=r.timeouts)
    """

    cell: Cell
    prediction: SlotPrediction | None
    aggregation_stats: dict
    #: Sorted by node id. A list, because build_manifest takes a list, and
    #: because the order must be deterministic for the aggregator tie-break.
    node_results: list[NodeResult]
    #: The graph object itself, not a metrics dict: build_manifest walks it.
    graph: nx.DiGraph
    #: Timezone-aware, taken around the run. build_manifest rejects naive
    #: datetimes, and taking them here stops a caller passing local time.
    started_at: datetime
    ended_at: datetime
    #: Counts only the orchestrator can know.
    timeouts: int = 0
    #: None means NOT MEASURED - no cache was wired - which metrics.manifest
    #: records as null. Reporting 0 instead would read as a measured
    #: zero-hit rate, which is a different and wrong claim.
    llm_cache_hits: int | None = None
    resumed_from_checkpoint: int = 0

    @property
    def ok(self) -> bool:
        return self.prediction is not None

    @property
    def by_node(self) -> dict[int, NodeResult]:
        """Lookup view, for callers that want a node by id."""
        return {r.node_id: r for r in self.node_results}


# ---------------------------------------------------------------- graph stats

def critical_path_s(graph: nx.DiGraph, node_seconds: dict[int, float]) -> float:
    """The floor the DAG implies: the slowest chain of dependent nodes.

    Deliberately the same definition as metrics.manifest.critical_path_s.
    Banu's manifest writer is the authority for what lands in manifest.json;
    this copy exists so that a CellResult is self-describing for logging.

    The two MUST agree. An earlier version of this summed measured per-layer
    wall times, which is a different quantity - and because
    wall_clock_s / critical_path_s is the headline orchestration-overhead
    figure, the reported overhead would have depended on which code path
    filled the manifest.
    """
    finish: dict[int, float] = {}
    for node in nx.topological_sort(graph):
        start = max((finish[u] for u in graph.predecessors(node)), default=0.0)
        finish[node] = start + node_seconds.get(node, 0.0)
    return max(finish.values(), default=0.0)


def graph_metrics(graph: nx.DiGraph) -> dict:
    """The GRAPH_FIELDS of core.types, for the manifest.

    `longest_path` is the DAG depth, which sets the floor on wall-clock time:
    no amount of concurrency makes a cell finish faster than its critical path.
    Comparing that floor with what was actually paid is how orchestration
    overhead against n is shown.
    """
    n = graph.number_of_nodes()
    in_degrees = [d for _, d in graph.in_degree()]
    return {
        "nodes": n,
        "edges": graph.number_of_edges(),
        "density": nx.density(graph) if n > 1 else 0.0,
        "longest_path": nx.dag_longest_path_length(graph) if n else 0,
        "mean_in_degree": (sum(in_degrees) / n) if n else 0.0,
    }


# --------------------------------------------------------- (de)serialisation

def node_to_dict(result: NodeResult) -> dict:
    return {
        "node_id": result.node_id,
        "agent_seed": result.agent_seed,
        "prediction": result.prediction.to_dict() if result.prediction else None,
        "llm_calls": result.llm_calls,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "latency_ms": result.latency_ms,
        "parse_retries": result.parse_retries,
        "tool_calls": [dataclasses.asdict(t) for t in result.tool_calls],
        "error": result.error,
    }


def node_from_dict(payload: dict) -> NodeResult:
    prediction = payload.get("prediction")
    return NodeResult(
        node_id=payload["node_id"],
        agent_seed=payload["agent_seed"],
        prediction=SlotPrediction.from_dict(prediction) if prediction else None,
        llm_calls=payload.get("llm_calls", 0),
        prompt_tokens=payload.get("prompt_tokens", 0),
        completion_tokens=payload.get("completion_tokens", 0),
        latency_ms=payload.get("latency_ms", 0.0),
        parse_retries=payload.get("parse_retries", 0),
        tool_calls=[ToolCall(**t) for t in payload.get("tool_calls", [])],
        error=payload.get("error"),
    )


def _write_atomic(path: pathlib.Path, payload: dict) -> None:
    """Write JSON so that a crash cannot leave a half-file a later run trusts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except BaseException:
        pathlib.Path(tmp).unlink(missing_ok=True)
        raise


# -------------------------------------------------------------------- runner

class Runner:
    """Executes a topology over one paper.

    Parameters
    ----------
    agent:
        Anything satisfying core.types.Agent. Built against tests.mocks.MockAgent;
        Uzayr's real agent drops in unchanged.
    aggregator:
        Anything satisfying core.types.Aggregator. Used both at convergent nodes
        and for the final combination of all node predictions.
    stop_on_convergence:
        Off by default. When on, an edge exchange stops early if the actor's
        artifact stops changing. It saves calls but makes the realised cost
        differ from estimate_budget.py, so leave it off for sweeps whose cost
        is being compared.
    """

    def __init__(
        self,
        agent,
        aggregator,
        config: RunnerConfig,
        *,
        stop_on_convergence: bool = False,
        cache=None,
    ) -> None:
        self.agent = agent
        self.aggregator = aggregator
        self.config = config
        self.stop_on_convergence = stop_on_convergence
        #: An orchestration.cache.CachedClient (or anything with .hits), so
        #: the cell can report llm_cache_hits. The wrapping happens where the
        #: agent is constructed; the runner only reads the counter.
        self.cache = cache
        #: Bounds concurrent MODEL CALLS, not nodes. A convergent node runs
        #: its incoming exchanges in parallel, so a per-node permit would let
        #: one hub fire hundreds of simultaneous requests while holding a
        #: single slot - an out-of-memory on a 24 GB card, not a slowdown.
        self._slots: asyncio.Semaphore | None = None

    # -- seeds ---------------------------------------------------------------

    def seed_for(self, node_id: int) -> int:
        """Agent i gets experiment.seed + i, per config/experiment.yaml."""
        return self.config.seed + node_id if self.config.seed_per_agent else self.config.seed

    # -- one agent call ------------------------------------------------------

    async def _call(
        self,
        node_id: int,
        context: PaperContext,
        peer_artifacts: tuple[SlotPrediction, ...],
    ) -> NodeResult:
        """One agent invocation, with timeout and bounded retry.

        A timeout or exception is recorded as a failed NodeResult rather than
        raised: one dead node must not take down a cell, and a job array must
        never stall on a hung request.

        The agent does not know its node id - agents/agent.py returns
        UNSET_NODE_ID (-1) and documents that the runner overwrites it. So
        every result is stamped here, including failures. Without this, two
        failed nodes in one cell would both checkpoint to -1.json and
        overwrite each other.
        """
        seed = self.seed_for(node_id)
        last_error: str | None = "no attempt was made (max_retries < 1)"
        elapsed_ms = 0.0

        for attempt in range(1, max(self.config.max_retries, 1) + 1):
            started = time.perf_counter()
            try:
                # One permit per call. This is the only place requests are
                # made, so holding the semaphore here is what actually caps
                # load on the model server.
                async with self._slots:
                    result = await asyncio.wait_for(
                        self.agent.run(context, seed, peer_artifacts),
                        timeout=self.config.request_timeout_s,
                    )
                return dataclasses.replace(result, node_id=node_id)
            except asyncio.TimeoutError:
                last_error = f"timeout after {self.config.request_timeout_s}s (attempt {attempt})"
            except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
                last_error = f"{type(exc).__name__}: {exc} (attempt {attempt})"
            finally:
                elapsed_ms = (time.perf_counter() - started) * 1000

        return NodeResult(
            node_id=node_id,
            agent_seed=seed,
            prediction=None,
            latency_ms=elapsed_ms,
            error=last_error,
        )

    # -- the critic/actor exchange on one edge -------------------------------

    async def _exchange(
        self,
        upstream: int,
        downstream: int,
        upstream_pred: SlotPrediction,
        downstream_pred: SlotPrediction,
        context: PaperContext,
    ) -> tuple[SlotPrediction, list[NodeResult]]:
        """Run up to max_rounds_per_edge critic/actor rounds on one edge.

        Each round is two calls: the upstream node critiques the downstream
        node's artifact, then the downstream node revises given the critique.
        Two calls per round is what estimate_budget.py assumes.
        """
        calls: list[NodeResult] = []
        rounds = 0

        while rounds < self.config.max_rounds_per_edge:
            rounds += 1

            critic = await self._call(upstream, context, (downstream_pred.as_artifact(),))
            calls.append(critic)
            if critic.prediction is not None:
                upstream_pred = critic.prediction

            actor = await self._call(downstream, context, (upstream_pred.as_artifact(),))
            calls.append(actor)
            if actor.prediction is None:
                break

            if self.stop_on_convergence and (
                actor.prediction.as_artifact() == downstream_pred.as_artifact()
            ):
                downstream_pred = actor.prediction
                break
            downstream_pred = actor.prediction

        return downstream_pred, calls

    # -- one node ------------------------------------------------------------

    @staticmethod
    def _peer_inputs(
        node: int, graph: nx.DiGraph, done: dict[int, NodeResult]
    ) -> list[tuple[int, SlotPrediction]]:
        """Upstream artifacts, reasoning already stripped, in deterministic order.

        Sorted by in-degree descending then node id ascending, which is the
        order orchestration/aggregate.py relies on to break ties: most
        connected first, then lowest seed.
        """
        peers = []
        for upstream in graph.predecessors(node):
            result = done.get(upstream)
            if result is not None and result.prediction is not None:
                peers.append((upstream, result.prediction.as_artifact()))
        peers.sort(key=lambda item: (-graph.in_degree(item[0]), item[0]))
        return peers

    async def _run_node(
        self,
        node: int,
        graph: nx.DiGraph,
        context: PaperContext,
        done: dict[int, NodeResult],
    ) -> NodeResult:
        """Baseline call, then one exchange per incoming edge, in parallel.

        The exchanges are independent: each starts from this node's own
        baseline prediction and they are only combined at the end. Running
        them serially made a convergent node the bottleneck of the whole
        cell - an inward star at n=64 took 14.7s against 0.62s for an
        outward one, for the identical 442 calls, because the hub made ~378
        calls back to back while 63 spokes idled. Concurrency is bounded by
        the per-call semaphore, not by this gather.
        """
        node_started = time.perf_counter()
        baseline = await self._call(node, context, ())
        if baseline.prediction is None:
            return dataclasses.replace(
                baseline, latency_ms=(time.perf_counter() - node_started) * 1000
            )

        calls: list[NodeResult] = [baseline]
        current = baseline.prediction
        per_edge: list[SlotPrediction] = []

        peers = self._peer_inputs(node, graph, done)
        if peers:
            # gather preserves input order, so per_edge keeps the in-degree
            # then node-id ordering the aggregator's tie-break assumes.
            exchanges = await asyncio.gather(*(
                self._exchange(upstream, node, artifact, current, context)
                for upstream, artifact in peers
            ))
            for refined, exchange_calls in exchanges:
                calls.extend(exchange_calls)
                per_edge.append(refined)

        if len(per_edge) == 1:
            final = per_edge[0]
        elif per_edge:
            # Convergent node: inputs are aggregated before the node settles.
            final, _ = self.aggregator.combine(tuple(per_edge))
        else:
            final = current

        return NodeResult(
            node_id=node,
            agent_seed=self.seed_for(node),
            prediction=final,
            llm_calls=sum(c.llm_calls for c in calls),
            prompt_tokens=sum(c.prompt_tokens for c in calls),
            completion_tokens=sum(c.completion_tokens for c in calls),
            # The node's own elapsed time, NOT the sum of its calls. Once the
            # exchanges run concurrently the sum overstates how long the node
            # really took, and metrics.manifest.critical_path_s adds these up
            # along the slowest chain - so a sum here would inflate the
            # published orchestration-overhead ratio.
            #
            # Note the two readings of this field: for a single agent call it
            # is that call's duration; for a composite node it is wall time
            # across all of them.
            latency_ms=(time.perf_counter() - node_started) * 1000,
            parse_retries=sum(c.parse_retries for c in calls),
            tool_calls=[t for c in calls for t in c.tool_calls],
            error=None,
        )

    # -- one layer -----------------------------------------------------------

    async def _run_layer(
        self,
        layer: list[int],
        graph: nx.DiGraph,
        context: PaperContext,
        done: dict[int, NodeResult],
        nodes_dir: pathlib.Path | None,
    ) -> None:
        """Run one topological generation concurrently.

        Nodes at the same depth have no dependency on each other, so they all
        start together. Load is capped in _call, one permit per model call,
        not here: a node may itself issue many concurrent calls, so a
        per-node permit would not bound anything.
        """

        async def one(node: int) -> NodeResult:
            result = await self._run_node(node, graph, context, done)
            if nodes_dir is not None and self.config.checkpoint_every_node:
                self._save_node(nodes_dir, result)
            return result

        pending = [node for node in layer if node not in done]
        if pending:
            for node, result in zip(
                pending, await asyncio.gather(*(one(n) for n in pending))
            ):
                done[node] = result

    # -- checkpoints ---------------------------------------------------------

    @staticmethod
    def _save_node(nodes_dir: pathlib.Path, result: NodeResult) -> None:
        _write_atomic(nodes_dir / f"{result.node_id}.json", node_to_dict(result))

    @staticmethod
    def load_checkpoints(nodes_dir: pathlib.Path) -> dict[int, NodeResult]:
        """Reload completed nodes so an interrupted cell resumes."""
        done: dict[int, NodeResult] = {}
        if not nodes_dir.is_dir():
            return done
        for path in sorted(nodes_dir.glob("*.json")):
            try:
                result = node_from_dict(json.loads(path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, KeyError, OSError):
                continue  # unreadable checkpoint: recompute that node
            done[result.node_id] = result
        return done

    # -- the cell ------------------------------------------------------------

    async def run_cell(
        self,
        graph: nx.DiGraph,
        context: PaperContext,
        cell: Cell,
        cell_dir: pathlib.Path | str | None = None,
    ) -> CellResult:
        """Execute `graph` over `context` and aggregate into one prediction."""
        if not nx.is_directed_acyclic_graph(graph):
            raise ValueError("topology must be a DAG")

        nodes_dir = pathlib.Path(cell_dir) / "nodes" if cell_dir is not None else None
        done = self.load_checkpoints(nodes_dir) if nodes_dir is not None else {}
        resumed = len(done)

        # One permit per model call, created here so it is bound to this
        # event loop rather than shared across asyncio.run() calls.
        self._slots = asyncio.Semaphore(self.config.concurrency)

        started_at = datetime.now(timezone.utc)
        for layer in nx.topological_generations(graph):
            await self._run_layer(sorted(layer), graph, context, done, nodes_dir)
        ended_at = datetime.now(timezone.utc)

        ordered = [done[node] for node in sorted(done)]
        succeeded = [r for r in ordered if r.ok]

        if succeeded:
            # Same ordering rule the aggregator's tie-break assumes.
            ranked = sorted(succeeded, key=lambda r: (-graph.in_degree(r.node_id), r.node_id))
            prediction, aggregation_stats = self.aggregator.combine(
                tuple(r.prediction.as_artifact() for r in ranked)
            )
        else:
            prediction, aggregation_stats = None, {"n_agents": 0, "reason": "all nodes failed"}

        return CellResult(
            cell=cell,
            prediction=prediction,
            aggregation_stats=aggregation_stats,
            node_results=ordered,
            graph=graph,
            started_at=started_at,
            ended_at=ended_at,
            timeouts=sum(1 for r in ordered if r.error and "timeout" in r.error),
            llm_cache_hits=getattr(self.cache, "hits", None) if self.cache else None,
            resumed_from_checkpoint=resumed,
        )
