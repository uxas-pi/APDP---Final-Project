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
    """Everything one cell produced. Banu's manifest writer consumes this."""

    cell: Cell
    prediction: SlotPrediction | None
    aggregation_stats: dict
    node_results: dict[int, NodeResult]
    graph: dict
    cost: dict
    latency: dict
    reliability: dict

    @property
    def ok(self) -> bool:
        return self.prediction is not None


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
    ) -> None:
        self.agent = agent
        self.aggregator = aggregator
        self.config = config
        self.stop_on_convergence = stop_on_convergence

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
        """Baseline call, then one exchange per incoming edge."""
        baseline = await self._call(node, context, ())
        if baseline.prediction is None:
            return baseline

        calls: list[NodeResult] = [baseline]
        current = baseline.prediction
        per_edge: list[SlotPrediction] = []

        for upstream, artifact in self._peer_inputs(node, graph, done):
            refined, exchange_calls = await self._exchange(
                upstream, node, artifact, current, context
            )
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
            latency_ms=sum(c.latency_ms for c in calls),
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
        semaphore: asyncio.Semaphore,
    ) -> None:
        """Run one topological generation concurrently.

        Nodes at the same depth have no dependency on each other, so they all
        start together, bounded only by the concurrency semaphore. This is
        what keeps n=128 from taking 128 times as long as n=1.
        """

        async def guarded(node: int) -> NodeResult:
            async with semaphore:
                result = await self._run_node(node, graph, context, done)
                if nodes_dir is not None and self.config.checkpoint_every_node:
                    self._save_node(nodes_dir, result)
                return result

        pending = [node for node in layer if node not in done]
        if pending:
            for node, result in zip(
                pending, await asyncio.gather(*(guarded(n) for n in pending))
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

        semaphore = asyncio.Semaphore(self.config.concurrency)
        started = time.perf_counter()

        for layer in nx.topological_generations(graph):
            await self._run_layer(
                sorted(layer), graph, context, done, nodes_dir, semaphore
            )

        wall_clock_s = time.perf_counter() - started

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

        node_seconds = [r.latency_ms / 1000 for r in ordered] or [0.0]
        node_seconds.sort()

        return CellResult(
            cell=cell,
            prediction=prediction,
            aggregation_stats=aggregation_stats,
            node_results=done,
            graph=graph_metrics(graph),
            cost={
                "llm_calls": sum(r.llm_calls for r in ordered),
                "prompt_tokens": sum(r.prompt_tokens for r in ordered),
                "completion_tokens": sum(r.completion_tokens for r in ordered),
                "tool_calls": sum(len(r.tool_calls) for r in ordered),
                "cache_hits": sum(1 for r in ordered for t in r.tool_calls if t.cached),
                "gpu_seconds": None,  # filled by the sbatch wrapper, not here
            },
            latency={
                "wall_clock_s": wall_clock_s,
                "critical_path_s": critical_path_s(
                    graph, {r.node_id: r.latency_ms / 1000 for r in ordered}
                ),
                "mean_node_s": sum(node_seconds) / len(node_seconds),
                "p95_node_s": node_seconds[min(int(0.95 * len(node_seconds)), len(node_seconds) - 1)],
            },
            reliability={
                "node_failures": sum(1 for r in ordered if not r.ok),
                "parse_retries": sum(r.parse_retries for r in ordered),
                "timeouts": sum(1 for r in ordered if r.error and "timeout" in r.error),
                "tool_failures": sum(1 for r in ordered for t in r.tool_calls if not t.ok),
                "resumed_from_checkpoint": resumed,
            },
        )
