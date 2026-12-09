"""Executes one topology over one paper. Vrishab owns this file.

SHARED SET (since 2026-12-09). All three of us must hold a byte-identical copy;
it is hashed into every manifest as part of core_sha256. Changing it means a
team decision, a re-tag and everyone re-running (TEAM.md).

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

INFORMATION REACHES THE SINK
----------------------------
Every call on an edge is shown both the upstream and the downstream artifact,
so what a node has accumulated is carried across each edge it sends on. In a
chain the last node's prediction depends on node 0's; in a tree the root's
depends on every leaf. tests/test_exchange_propagation.py traces this.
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
from orchestration.cache import count_cell_hits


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
    #: Pause before retry k is retry_backoff_s * 2**(k-1), capped at 30 s, so
    #: three attempts span a few seconds instead of hitting a restarting
    #: server three times in a millisecond. Not in experiment.yaml (shared
    #: set); read from it if the team ever adds orchestration.retry_backoff_s.
    retry_backoff_s: float = 2.0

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
            retry_backoff_s=float(orchestration.get("retry_backoff_s", 2.0)),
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
                       timeouts=r.timeouts, failed_calls=r.failed_calls)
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
    #: Counts only the orchestrator can know, PER CALL, anywhere in the cell
    #: (a node's baseline and every critic/actor call on its edges):
    #:   timeouts      attempts that timed out, including ones later retried
    #:   failed_calls  agent calls that still failed after all retries. A
    #:                 node can succeed while some of its exchange calls fail;
    #:                 those are counted here and nowhere else.
    #: Both include the counts saved with resumed checkpoints.
    timeouts: int = 0
    failed_calls: int = 0
    #: This cell's own LLM cache hits (orchestration.cache.count_cell_hits),
    #: correct with many cells in flight. None means NOT MEASURED - no cache
    #: was wired, or it is switched off - which metrics.manifest records as
    #: null. Reporting 0 instead would read as a measured zero-hit rate.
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

@dataclasses.dataclass
class _CellState:
    """Everything that belongs to ONE run_cell call.

    Kept off the Runner so that one Runner can run many cells concurrently in
    one event loop (scripts/run_sweep.py does), without the cells sharing a
    trusted-node set or each getting its own model-call budget.
    """

    #: Bounds concurrent MODEL CALLS, not nodes. A convergent node runs its
    #: incoming exchanges in parallel, so a per-node permit would let one hub
    #: fire hundreds of simultaneous requests while holding a single slot.
    #: When several cells share one model server they share this semaphore,
    #: so it caps load on the server, not per cell.
    slots: asyncio.Semaphore
    #: Nodes whose results resuming may skip (see Runner._checkpointable).
    trusted: set[int]
    #: Per node: timed-out attempts and calls that failed for good, charged to
    #: the node whose work the call was part of (a critic call on edge u->v
    #: is v's work). Saved with that node's checkpoint.
    timeouts: dict[int, int] = dataclasses.field(default_factory=dict)
    failed_calls: dict[int, int] = dataclasses.field(default_factory=dict)

    def count(self, kind: dict[int, int], owner: int) -> None:
        kind[owner] = kind.get(owner, 0) + 1


def _is_timeout(exc: BaseException) -> bool:
    """A timed-out attempt: the runner's own wait_for, or the HTTP client's
    timeout (openai.APITimeoutError, which the agent re-raises wrapped). The
    old check looked for a lowercase "timeout" in the final error text, which
    the client's "APITimeoutError: Request timed out." does not contain."""
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return True
    text = f"{type(exc).__name__} {exc}".lower()
    return "timeout" in text or "timed out" in text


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
        # No per-cell state lives on the Runner: see _CellState. One Runner
        # can therefore run many cells at once in one event loop.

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
        state: _CellState,
        owner: int | None = None,
    ) -> NodeResult:
        """One agent invocation, with timeout and bounded retry.

        `owner` is the node whose work this call is part of, for the failure
        and timeout counts (a critic call on edge u->v runs as agent u but is
        v's work). Defaults to node_id.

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
        owner = node_id if owner is None else owner
        last_error: str | None = "no attempt was made (max_retries < 1)"
        elapsed_ms = 0.0

        for attempt in range(1, max(self.config.max_retries, 1) + 1):
            started = time.perf_counter()
            try:
                # One permit per call. This is the only place requests are
                # made, so holding the semaphore here is what actually caps
                # load on the model server.
                async with state.slots:
                    result = await asyncio.wait_for(
                        self.agent.run(context, seed, peer_artifacts),
                        timeout=self.config.request_timeout_s,
                    )
                if not result.ok:          # parse failure or permanent rejection
                    state.count(state.failed_calls, owner)
                return dataclasses.replace(result, node_id=node_id)
            except asyncio.TimeoutError:
                state.count(state.timeouts, owner)
                last_error = f"timeout after {self.config.request_timeout_s}s (attempt {attempt})"
            except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
                if _is_timeout(exc):
                    state.count(state.timeouts, owner)
                last_error = f"{type(exc).__name__}: {exc} (attempt {attempt})"
            finally:
                elapsed_ms = (time.perf_counter() - started) * 1000
            # Only failures reach here. Back off before the next attempt,
            # outside the semaphore so a waiting node does not hold a permit.
            if attempt < max(self.config.max_retries, 1) and self.config.retry_backoff_s > 0:
                await asyncio.sleep(min(self.config.retry_backoff_s * 2 ** (attempt - 1), 30.0))

        state.count(state.failed_calls, owner)     # failed for good, after every retry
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
        state: _CellState,
    ) -> tuple[SlotPrediction, list[NodeResult]]:
        """Run up to max_rounds_per_edge critic/actor rounds on one edge.

        Each round is two calls: the upstream node (critic) revises its
        artifact in light of the downstream node's, then the downstream node
        (actor) revises its own in light of the critic's. Two calls per round
        is what estimate_budget.py assumes.

        BOTH CALLS SEE BOTH CURRENT ARTIFACTS, upstream first. The agent is
        stateless, so an artifact it is not shown is an artifact it does not
        have. If the critic saw only the downstream artifact, the upstream
        node's own accumulated prediction would be replaced by a fresh call
        before the actor ever saw it, and information would travel one hop:
        in a chain, node 2 would never receive anything from node 0. Peer
        count per call is a constant 2, so context growth stays linear in n.
        """
        calls: list[NodeResult] = []
        rounds = 0

        while rounds < self.config.max_rounds_per_edge:
            rounds += 1

            critic = await self._call(upstream, context, (
                upstream_pred.as_artifact(), downstream_pred.as_artifact()), state,
                owner=downstream)
            calls.append(critic)
            if critic.prediction is not None:
                upstream_pred = critic.prediction

            actor = await self._call(downstream, context, (
                upstream_pred.as_artifact(), downstream_pred.as_artifact()), state,
                owner=downstream)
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
        state: _CellState,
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
        baseline = await self._call(node, context, (), state)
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
                self._exchange(upstream, node, artifact, current, context, state)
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
        state: _CellState,
    ) -> None:
        """Run one topological generation concurrently.

        Nodes at the same depth have no dependency on each other, so they all
        start together. Load is capped in _call, one permit per model call,
        not here: a node may itself issue many concurrent calls, so a
        per-node permit would not bound anything.
        """

        async def one(node: int) -> NodeResult:
            result = await self._run_node(node, graph, context, done, state)
            if self._checkpointable(node, result, graph, state.trusted):
                state.trusted.add(node)
                if nodes_dir is not None and self.config.checkpoint_every_node:
                    self._save_node(nodes_dir, result, counts={
                        "timeouts": state.timeouts.get(node, 0),
                        "failed_calls": state.failed_calls.get(node, 0)})
            return result

        pending = [node for node in layer if node not in done]
        if pending:
            for node, result in zip(
                pending, await asyncio.gather(*(one(n) for n in pending))
            ):
                done[node] = result

    # -- checkpoints ---------------------------------------------------------

    @staticmethod
    def _checkpointable(node: int, result: NodeResult, graph: nx.DiGraph,
                        trusted: set[int]) -> bool:
        """A node is checkpointed only if it succeeded AND every upstream node
        it depends on is itself trusted (succeeded, with all of ITS inputs),
        so the rule holds transitively down a chain.

        A checkpoint is a promise that resuming may skip the node. A failed
        node must not make it, or a resubmitted job treats it as done and
        never retries it: one server blip would damage the cell for good. A
        node that succeeded while an upstream node had failed ran without
        that input, so it must not be kept either: once the upstream node is
        recomputed on resume, this one has to be recomputed with it.
        """
        if not result.ok:
            return False
        return all(p in trusted for p in graph.predecessors(node))

    @staticmethod
    def trusted_checkpoints(loaded: dict[int, NodeResult], graph: nx.DiGraph) -> dict[int, NodeResult]:
        """The checkpoints that may be skipped on resume, in the same sense as
        _checkpointable: successful, a node of this graph, and every upstream
        node also trusted. Applied on load as well as on save, so checkpoint
        directories written before this rule existed are handled too. Files
        that are not trusted are left on disk and overwritten when their node
        is recomputed."""
        trusted: dict[int, NodeResult] = {}
        for node in nx.topological_sort(graph):
            r = loaded.get(node)
            if r is None or not r.ok:
                continue
            if all(p in trusted for p in graph.predecessors(node)):
                trusted[node] = r
        return trusted

    @staticmethod
    def _save_node(nodes_dir: pathlib.Path, result: NodeResult, counts: dict | None = None) -> None:
        """`counts` (timeouts, failed_calls) are stored beside the NodeResult,
        so a resumed cell still reports the failures its skipped nodes had.
        node_from_dict ignores them; load_checkpoint_counts reads them."""
        payload = node_to_dict(result)
        if counts:
            payload["counts"] = dict(counts)
        _write_atomic(nodes_dir / f"{result.node_id}.json", payload)

    @staticmethod
    def load_checkpoint_counts(nodes_dir: pathlib.Path) -> dict[int, dict]:
        """Per-node {timeouts, failed_calls} saved with checkpoints. Files
        written before these were saved simply report nothing."""
        out: dict[int, dict] = {}
        if not nodes_dir.is_dir():
            return out
        for path in nodes_dir.glob("*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                out[int(payload["node_id"])] = dict(payload.get("counts") or {})
            except (json.JSONDecodeError, KeyError, OSError, TypeError, ValueError):
                continue
        return out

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
        *,
        slots: asyncio.Semaphore | None = None,
    ) -> CellResult:
        """Execute `graph` over `context` and aggregate into one prediction.

        `slots` caps concurrent model calls. Leave it None for a cell run on
        its own (a fresh semaphore of config.concurrency is made, bound to the
        current event loop). When several cells run at once against ONE model
        server, pass the same semaphore to all of them, so the cap holds for
        the server rather than per cell (scripts/run_sweep.py does this).
        """
        if not nx.is_directed_acyclic_graph(graph):
            raise ValueError("topology must be a DAG")

        nodes_dir = pathlib.Path(cell_dir) / "nodes" if cell_dir is not None else None
        loaded = self.load_checkpoints(nodes_dir) if nodes_dir is not None else {}
        done = self.trusted_checkpoints(loaded, graph)
        resumed = len(done)

        state = _CellState(
            slots=slots if slots is not None else asyncio.Semaphore(self.config.concurrency),
            trusted=set(done),
        )
        # Resumed nodes bring the failure counts they had when they ran.
        if nodes_dir is not None and done:
            for node, counts in self.load_checkpoint_counts(nodes_dir).items():
                if node in done:
                    state.timeouts[node] = int(counts.get("timeouts", 0))
                    state.failed_calls[node] = int(counts.get("failed_calls", 0))

        started_at = datetime.now(timezone.utc)
        with count_cell_hits() as cell_hits:
            for layer in nx.topological_generations(graph):
                await self._run_layer(sorted(layer), graph, context, done, nodes_dir, state)
        ended_at = datetime.now(timezone.utc)
        cache_measured = self.cache is not None and getattr(self.cache, "enabled", True)

        ordered = [done[node] for node in sorted(done)]
        succeeded = [r for r in ordered if r.ok]

        if succeeded:
            # THE CELL'S ANSWER is the aggregate of EVERY successful node, not
            # the sink's prediction, for every topology alike (team decision,
            # 2026-12-09). tests/test_exchange_propagation.py locks this in.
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
            timeouts=sum(state.timeouts.get(n, 0) for n in graph),
            failed_calls=sum(state.failed_calls.get(n, 0) for n in graph),
            llm_cache_hits=cell_hits[0] if cache_measured else None,
            resumed_from_checkpoint=resumed,
        )
