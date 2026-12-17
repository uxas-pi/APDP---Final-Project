"""
The run manifest: the study's evidence for one cell.

A cell is complete IF AND ONLY IF its manifest.json exists. So the manifest is
written atomically (to a .tmp beside it, fsynced, then os.replace'd) and it
must be the LAST thing a successful cell writes. A crash at any point before
that leaves no manifest, and the sweep recomputes the cell; a crash can never
leave a half-written manifest that makes an unfinished cell look done.

Keys are exactly core.types.MANIFEST_FIELDS, and the cost / latency /
reliability / graph sub-objects are exactly their *_FIELDS tuples.
merge_results.py and the analysis read these keys, so validate_manifest()
refuses anything else before it reaches disk.

Typical use, at the very end of a successful cell (the orchestrator's job):

    m = build_manifest(cell=cell, graph=g, node_results=results,
                       aggregation_stats=stats, started_at=t0, ended_at=t1,
                       context_dir=ctx_dir)   # llm_cache_hits=hits once measured
    write_manifest(cell_dir, m)          # nothing may be written after this
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import subprocess
import uuid
from datetime import datetime
from typing import Any

import networkx as nx
import yaml

from core.types import (
    COST_FIELDS,
    GRAPH_FIELDS,
    LATENCY_FIELDS,
    MANIFEST_FIELDS,
    RELIABILITY_FIELDS,
    Cell,
    NodeResult,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPERIMENT_CONFIG = ROOT / "config" / "experiment.yaml"
OWNER_CONFIG = ROOT / "config" / "owner.yaml"

MANIFEST_NAME = "manifest.json"

SUB_FIELDS = {
    "cost": COST_FIELDS,
    "latency": LATENCY_FIELDS,
    "reliability": RELIABILITY_FIELDS,
    "graph": GRAPH_FIELDS,
}


class ManifestError(ValueError):
    """A manifest that does not match the contract in core/types.py."""


# ----------------------------------------------------------------- provenance

def normalised_digest(path: pathlib.Path) -> str:
    # Same convention as scripts/core_hash.py: a Windows checkout must not
    # read as drift.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


@functools.lru_cache(maxsize=None)
def _load_core_hash_module():
    # scripts/ is not a package; load core_hash.py by path so there is exactly
    # one implementation of the shared-set hash.
    spec = importlib.util.spec_from_file_location(
        "_core_hash", ROOT / "scripts" / "core_hash.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def core_sha256() -> str:
    digest, _missing = _load_core_hash_module().core_hash()
    return digest


def config_sha256(path: pathlib.Path = EXPERIMENT_CONFIG) -> str:
    return normalised_digest(path)


@functools.lru_cache(maxsize=None)
def _dataset_sha256_cached(context_dir: str) -> str:
    d = pathlib.Path(context_dir)
    files = sorted(d.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no context files in {d}")
    h = hashlib.sha256()
    for f in files:
        h.update(f"{f.name}:{normalised_digest(f)}\n".encode())
    return h.hexdigest()


def dataset_sha256(context_dir: str | os.PathLike) -> str:
    """One digest over every agent-visible context file, in sorted name order.

    Covers ALL files in the directory, not just the papers this cell used, so
    anyone missing some of the 97 (for example the 36 restricted-licence
    papers that must be downloaded separately) gets a different digest and
    the merge refuses their runs. Cached per directory: it is the same for
    every cell of a sweep.
    """
    return _dataset_sha256_cached(str(pathlib.Path(context_dir).resolve()))


def git_sha() -> str | None:
    """The code revision. The cluster copy is rsynced without .git, so the
    job can pass it in through GLP1R_GIT_SHA; otherwise ask git; else None."""
    env = os.environ.get("GLP1R_GIT_SHA")
    if env:
        return env.strip()
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


# -------------------------------------------------------------- the sub-objects

def _nearest_rank(sorted_values: list[float], q: float) -> float:
    """Nearest-rank percentile: always an observed value, defined for one."""
    k = max(1, math.ceil(q * len(sorted_values)))
    return sorted_values[k - 1]


def graph_stats(graph: nx.DiGraph) -> dict:
    n, m = graph.number_of_nodes(), graph.number_of_edges()
    return {
        "nodes": n,
        "edges": m,
        "density": nx.density(graph) if n > 1 else 0.0,
        "longest_path": nx.dag_longest_path_length(graph),  # in edges
        "mean_in_degree": m / n if n else 0.0,
    }


def critical_path_s(graph: nx.DiGraph, node_seconds: dict[int, float]) -> float:
    """The floor implied by the DAG: the slowest chain of dependent nodes,
    summing each node's own latency. No amount of concurrency beats this, so
    wall_clock_s / critical_path_s is the orchestration overhead."""
    finish: dict[int, float] = {}
    for v in nx.topological_sort(graph):
        start = max((finish[u] for u in graph.predecessors(v)), default=0.0)
        finish[v] = start + node_seconds[v]
    return max(finish.values())


def cost_stats(results: list[NodeResult], llm_cache_hits: int | None,
               gpu_seconds: float | None) -> dict:
    tool_calls = [t for r in results for t in r.tool_calls]
    if llm_cache_hits is not None and (
            isinstance(llm_cache_hits, bool) or not isinstance(llm_cache_hits, int)
            or llm_cache_hits < 0):
        raise ManifestError(f"llm_cache_hits must be a count or None, got {llm_cache_hits!r}")
    return {
        "llm_calls": sum(r.llm_calls for r in results),
        "prompt_tokens": sum(r.prompt_tokens for r in results),
        "completion_tokens": sum(r.completion_tokens for r in results),
        "tool_calls": len(tool_calls),
        # LLM-cache hits (reported by the orchestrator, which owns that cache)
        # plus tool calls served from the tool cache. Both cost nothing.
        # None means the LLM cache was not measured: the total is then unknown
        # and recorded as null, never as a tool-only count or a 0 that would
        # read as a measured miss rate.
        "cache_hits": (None if llm_cache_hits is None
                       else llm_cache_hits + sum(t.cached for t in tool_calls)),
        "gpu_seconds": gpu_seconds,
    }


def latency_stats(graph: nx.DiGraph, results: list[NodeResult], wall_clock: float) -> dict:
    secs = {r.node_id: r.latency_ms / 1000.0 for r in results}
    ordered = sorted(secs.values())
    return {
        "wall_clock_s": wall_clock,
        "critical_path_s": critical_path_s(graph, secs),
        "mean_node_s": sum(ordered) / len(ordered),
        "p95_node_s": _nearest_rank(ordered, 0.95),
    }


def reliability_stats(results: list[NodeResult], timeouts: int,
                      failed_calls: int | None = None) -> dict:
    return {
        "node_failures": sum(not r.ok for r in results),
        "parse_retries": sum(r.parse_retries for r in results),
        # NodeResult carries no timeout flag, so the orchestrator counts these.
        "timeouts": timeouts,
        "tool_failures": sum(not t.ok for r in results for t in r.tool_calls),
        # Per CALL, so it sees failures inside nodes that still ended ok.
        # Only the orchestrator knows it; None (null) means not measured.
        "failed_calls": failed_calls,
    }


# --------------------------------------------------------------- the manifest

def build_manifest(
    *,
    cell: Cell,
    graph: nx.DiGraph,
    node_results: list[NodeResult],
    aggregation_stats: dict,
    started_at: datetime,
    ended_at: datetime,
    context_dir: str | os.PathLike,
    llm_cache_hits: int | None = None,
    timeouts: int = 0,
    failed_calls: int | None = None,
    gpus: int = 1,
    gpu_share: float | None = 1.0,
    run_id: str | None = None,
    config_path: pathlib.Path = EXPERIMENT_CONFIG,
    owner_path: pathlib.Path = OWNER_CONFIG,
) -> dict:
    """Assemble and validate one cell's manifest. Writes nothing.

    started_at / ended_at must be timezone-aware; wall_clock_s is their
    difference. llm_cache_hits is None until the orchestrator's LLM cache
    reports a count; cost.cache_hits is then null (unknown). gpu_seconds is
    wall_clock_s * gpus * gpu_share. gpu_share is 1.0 when the cell had the
    GPU to itself (one cell at a time). When several cells share one GPU
    (scripts/run_sweep.py --cell-concurrency > 1) a cell's wall clock is not
    its GPU cost: pass gpu_share=None and gpu_seconds is recorded as null
    (unknown, never a misleading number); the task's real GPU time is in
    runs/<id>/shard_summaries/.
    """
    if gpu_share is not None and (isinstance(gpu_share, bool)
                                  or not isinstance(gpu_share, (int, float))
                                  or not 0 < gpu_share <= 1):
        raise ManifestError(f"gpu_share must be in (0, 1] or None, got {gpu_share!r}")
    if started_at.tzinfo is None or ended_at.tzinfo is None:
        raise ManifestError("started_at and ended_at must be timezone-aware")
    wall_clock = (ended_at - started_at).total_seconds()
    if wall_clock < 0:
        raise ManifestError("ended_at is before started_at")
    if not node_results:
        raise ManifestError("no node results")
    ids = [r.node_id for r in node_results]
    if len(set(ids)) != len(ids) or set(ids) != set(graph.nodes):
        raise ManifestError(
            f"node results {sorted(ids)} do not match graph nodes {sorted(graph.nodes)}")
    if graph.number_of_nodes() != cell.n_agents:
        raise ManifestError(
            f"graph has {graph.number_of_nodes()} nodes, cell says n={cell.n_agents}")

    cfg = yaml.safe_load(pathlib.Path(config_path).read_text(encoding="utf-8"))
    own = yaml.safe_load(pathlib.Path(owner_path).read_text(encoding="utf-8"))
    results = sorted(node_results, key=lambda r: r.node_id)

    manifest = {
        "run_id": run_id or uuid.uuid4().hex,
        "experiment_id": cfg["experiment"]["id"],
        "owner": own["owner"],
        "cell": cell.to_dict(),
        "split": cfg["experiment"]["split"],
        "core_sha256": core_sha256(),
        "config_sha256": config_sha256(pathlib.Path(config_path)),
        "dataset_sha256": dataset_sha256(context_dir),
        "git_sha": git_sha(),
        "seed": cfg["experiment"]["seed"],
        "model": cfg["model"]["name"],
        "graph": graph_stats(graph),
        "cost": cost_stats(results, llm_cache_hits,
                           None if gpu_share is None else wall_clock * gpus * gpu_share),
        "latency": latency_stats(graph, results, wall_clock),
        "reliability": reliability_stats(results, timeouts, failed_calls),
        "aggregation_stats": aggregation_stats,
        "started_at": started_at.isoformat(),
        "ended_at": ended_at.isoformat(),
    }
    validate_manifest(manifest)
    return manifest


def validate_manifest(m: Any) -> None:
    """Raise ManifestError unless m has exactly the contracted keys and
    serialises as strict JSON (no NaN or infinity)."""
    if not isinstance(m, dict):
        raise ManifestError(f"manifest must be a dict, got {type(m).__name__}")
    _exact_keys("manifest", m, MANIFEST_FIELDS)
    for name, wanted in SUB_FIELDS.items():
        if not isinstance(m[name], dict):
            raise ManifestError(f"{name} must be a dict")
        _exact_keys(name, m[name], wanted)
    try:
        json.dumps(m, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise ManifestError(f"not strict JSON: {e}") from e


def _exact_keys(label: str, d: dict, wanted: tuple[str, ...]) -> None:
    missing = [k for k in wanted if k not in d]
    extra = [k for k in d if k not in wanted]
    if missing or extra:
        raise ManifestError(f"{label}: missing {missing}, unexpected {extra}")


# ------------------------------------------------------------- atomic writing

def atomic_write_json(path: str | os.PathLike, obj: Any) -> pathlib.Path:
    """Write obj as strict JSON, atomically (see atomic_write_text)."""
    return atomic_write_text(path, json.dumps(obj, indent=2, allow_nan=False) + "\n")


def atomic_write_text(path: str | os.PathLike, data: str) -> pathlib.Path:
    """Write text so that `path` either does not change or appears complete:
    write a .tmp in the same directory, fsync it, os.replace it. Same
    directory matters: os.replace is only atomic within one filesystem."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _fsync_dir(path.parent)
    return path


def _fsync_dir(d: pathlib.Path) -> None:
    # Makes the rename itself durable on POSIX (the cluster). Windows cannot
    # open a directory this way, and does not need to.
    if os.name != "posix":
        return
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_manifest(cell_dir: str | os.PathLike, manifest: dict,
                   *, overwrite: bool = False) -> pathlib.Path:
    """Validate, then atomically write <cell_dir>/manifest.json. This marks the
    cell complete, so call it last. Refuses to replace an existing manifest
    unless overwrite=True: a completed cell is never silently recomputed."""
    validate_manifest(manifest)
    path = pathlib.Path(cell_dir) / MANIFEST_NAME
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists: this cell is already complete")
    return atomic_write_json(path, manifest)


def is_complete(cell_dir: str | os.PathLike) -> bool:
    """The resumability contract: complete iff manifest.json exists. A stray
    manifest.json.tmp from a crash does not count."""
    return (pathlib.Path(cell_dir) / MANIFEST_NAME).is_file()


def read_manifest(cell_dir: str | os.PathLike) -> dict:
    m = json.loads((pathlib.Path(cell_dir) / MANIFEST_NAME).read_text(encoding="utf-8"))
    validate_manifest(m)
    return m
