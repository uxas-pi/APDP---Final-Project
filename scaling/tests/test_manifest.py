"""Tests for metrics/manifest.py. The atomicity tests are the important ones:
a crash must never leave a manifest that makes an unfinished cell look done."""

import json
import os
from datetime import datetime, timedelta, timezone

import networkx as nx
import pytest

from core.types import (
    COST_FIELDS, GRAPH_FIELDS, LATENCY_FIELDS, MANIFEST_FIELDS,
    RELIABILITY_FIELDS, Cell, NodeResult, ToolCall,
)
from metrics import manifest as mf
from tests.mocks import mock_predictions

T0 = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)


# ------------------------------------------------------------------- fixtures

@pytest.fixture
def configs(tmp_path):
    exp = tmp_path / "experiment.yaml"
    exp.write_text(
        "experiment: {id: test_exp, seed: 42, split: dev}\n"
        "model: {name: /models/agent}\n", encoding="utf-8")
    own = tmp_path / "owner.yaml"
    own.write_text("owner: banu\ntopology: tree\n", encoding="utf-8")
    return {"config_path": exp, "owner_path": own}


@pytest.fixture
def context_dir(tmp_path):
    d = tmp_path / "context"
    d.mkdir()
    for pid in ("PMC1", "PMC2", "PMC3"):
        (d / f"{pid}.json").write_text(json.dumps({"paper_id": pid}), encoding="utf-8")
    mf._dataset_sha256_cached.cache_clear()
    return d


def results_for(graph, latencies_s, **overrides):
    preds = mock_predictions(graph.number_of_nodes(), 1.0)
    return [NodeResult(node_id=v, agent_seed=42 + v, prediction=preds[v],
                       llm_calls=2, prompt_tokens=100, completion_tokens=50,
                       latency_ms=latencies_s[v] * 1000, **overrides)
            for v in sorted(graph.nodes)]


def build(graph, results, configs, context_dir, seconds=10.0, **kw):
    cell = Cell("tree", graph.number_of_nodes(), "PMC1")
    return mf.build_manifest(
        cell=cell, graph=graph, node_results=results,
        aggregation_stats={"votes": {"increase": graph.number_of_nodes()}},
        started_at=T0, ended_at=T0 + timedelta(seconds=seconds),
        context_dir=context_dir, **configs, **kw)


def tree4():
    # 0 -> 1, 0 -> 2, 1 -> 3
    g = nx.DiGraph()
    g.add_nodes_from(range(4))
    g.add_edges_from([(0, 1), (0, 2), (1, 3)])
    return g


# ------------------------------------------------------------- shape of it

def test_keys_are_exactly_the_contract(configs, context_dir):
    g = tree4()
    m = build(g, results_for(g, [1, 2, 3, 4]), configs, context_dir)
    assert tuple(m) == MANIFEST_FIELDS
    assert tuple(m["cost"]) == COST_FIELDS
    assert tuple(m["latency"]) == LATENCY_FIELDS
    assert tuple(m["reliability"]) == RELIABILITY_FIELDS
    assert tuple(m["graph"]) == GRAPH_FIELDS
    json.dumps(m, allow_nan=False)


def test_identity_and_provenance(configs, context_dir):
    g = tree4()
    m = build(g, results_for(g, [1, 1, 1, 1]), configs, context_dir, run_id="r1")
    assert m["run_id"] == "r1"
    assert (m["experiment_id"], m["owner"], m["split"], m["seed"], m["model"]) == \
        ("test_exp", "banu", "dev", 42, "/models/agent")
    assert m["cell"] == {"topology": "tree", "n_agents": 4, "paper_id": "PMC1", "repeat": 0}
    assert m["core_sha256"] == mf.core_sha256()
    assert m["config_sha256"] == mf.config_sha256(configs["config_path"])
    assert m["dataset_sha256"] == mf.dataset_sha256(context_dir)
    assert m["started_at"] == "2026-12-08T12:00:00+00:00"


# ------------------------------------------------------------------- numbers

def test_cost_sums_over_nodes(configs, context_dir):
    g = tree4()
    tools = [ToolCall("rdkit", 5.0, ok=True, cached=True),
             ToolCall("chembl", 9.0, ok=False, cached=False, error="503")]
    m = build(g, results_for(g, [1, 1, 1, 1], tool_calls=tools), configs,
              context_dir, seconds=8.0, llm_cache_hits=3, gpus=2)
    assert m["cost"] == {"llm_calls": 8, "prompt_tokens": 400, "completion_tokens": 200,
                         "tool_calls": 8, "cache_hits": 3 + 4, "gpu_seconds": 16.0}


def test_unmeasured_llm_cache_is_null_not_zero(configs, context_dir):
    # No LLM cache count: the total is unknown. Neither 0 nor the tool-only
    # count may stand in for it.
    g = tree4()
    tools = [ToolCall("rdkit", 5.0, ok=True, cached=True)]
    m = build(g, results_for(g, [1, 1, 1, 1], tool_calls=tools), configs, context_dir)
    assert m["cost"]["cache_hits"] is None
    assert '"cache_hits": null' in json.dumps(m, allow_nan=False)


def test_measured_zero_llm_cache_hits_stays_zero(configs, context_dir):
    g = tree4()
    m = build(g, results_for(g, [1, 1, 1, 1]), configs, context_dir, llm_cache_hits=0)
    assert m["cost"]["cache_hits"] == 0


@pytest.mark.parametrize("bad", [-1, 1.5, True, "3"])
def test_llm_cache_hits_must_be_a_count(configs, context_dir, bad):
    g = tree4()
    with pytest.raises(mf.ManifestError, match="llm_cache_hits"):
        build(g, results_for(g, [1, 1, 1, 1]), configs, context_dir, llm_cache_hits=bad)


def test_critical_path_is_slowest_dependent_chain(configs, context_dir):
    g = tree4()
    # chains: 0-1-3 = 1+2+4 = 7 ; 0-2 = 1+3 = 4
    m = build(g, results_for(g, [1, 2, 3, 4]), configs, context_dir, seconds=12.0)
    lat = m["latency"]
    assert lat["critical_path_s"] == pytest.approx(7.0)
    assert lat["wall_clock_s"] == 12.0
    assert lat["mean_node_s"] == pytest.approx(2.5)
    assert lat["p95_node_s"] == pytest.approx(4.0)


def test_critical_path_without_edges_is_slowest_node():
    g = nx.DiGraph()
    g.add_nodes_from(range(3))
    assert mf.critical_path_s(g, {0: 1.0, 1: 5.0, 2: 2.0}) == 5.0


def test_critical_path_of_chain_is_sum():
    g = nx.path_graph(4, create_using=nx.DiGraph)
    assert mf.critical_path_s(g, {0: 1.0, 1: 2.0, 2: 3.0, 3: 4.0}) == 10.0


def test_p95_nearest_rank():
    vals = [float(i) for i in range(1, 21)]  # 1..20
    assert mf._nearest_rank(vals, 0.95) == 19.0
    assert mf._nearest_rank([3.0], 0.95) == 3.0


def test_graph_stats():
    assert mf.graph_stats(tree4()) == {"nodes": 4, "edges": 3, "density": 0.25,
                                       "longest_path": 2, "mean_in_degree": 0.75}
    single = nx.DiGraph()
    single.add_node(0)
    assert mf.graph_stats(single) == {"nodes": 1, "edges": 0, "density": 0.0,
                                      "longest_path": 0, "mean_in_degree": 0.0}


def test_reliability(configs, context_dir):
    g = tree4()
    results = results_for(g, [1, 1, 1, 1])
    results[1] = NodeResult(node_id=1, agent_seed=43, prediction=None,
                            parse_retries=3, latency_ms=500, error="unparseable",
                            tool_calls=[ToolCall("x", 1.0, ok=False, cached=False)])
    results[2].parse_retries = 1
    m = build(g, results, configs, context_dir, timeouts=2, failed_calls=5)
    assert m["reliability"] == {"node_failures": 1, "parse_retries": 4,
                                "timeouts": 2, "tool_failures": 1, "failed_calls": 5}


def test_unmeasured_failed_calls_is_null(configs, context_dir):
    g = tree4()
    m = build(g, results_for(g, [1, 1, 1, 1]), configs, context_dir)
    assert m["reliability"]["failed_calls"] is None


def test_n1(configs, context_dir):
    g = nx.DiGraph()
    g.add_node(0)
    m = build(g, results_for(g, [3]), configs, context_dir)
    assert m["latency"]["critical_path_s"] == 3.0
    assert m["graph"]["edges"] == 0


# ------------------------------------------------------- refusing bad input

def test_rejects_naive_timestamps(configs, context_dir):
    g = tree4()
    with pytest.raises(mf.ManifestError, match="timezone"):
        mf.build_manifest(cell=Cell("tree", 4, "PMC1"), graph=g,
                          node_results=results_for(g, [1] * 4), aggregation_stats={},
                          started_at=datetime(2026, 1, 1), ended_at=datetime(2026, 1, 2),
                          context_dir=context_dir, **configs)


def test_rejects_results_that_do_not_match_graph(configs, context_dir):
    g = tree4()
    with pytest.raises(mf.ManifestError, match="do not match"):
        build(g, results_for(g, [1] * 4)[:3], configs, context_dir)


def test_rejects_graph_size_not_matching_cell(configs, context_dir):
    g = nx.path_graph(3, create_using=nx.DiGraph)
    with pytest.raises(mf.ManifestError, match="cell says"):
        mf.build_manifest(cell=Cell("tree", 4, "PMC1"), graph=g,
                          node_results=results_for(g, [1] * 3), aggregation_stats={},
                          started_at=T0, ended_at=T0, context_dir=context_dir, **configs)


def test_validate_rejects_extra_missing_and_nan(configs, context_dir):
    g = tree4()
    good = build(g, results_for(g, [1] * 4), configs, context_dir)
    with pytest.raises(mf.ManifestError, match="unexpected"):
        mf.validate_manifest({**good, "bonus": 1})
    with pytest.raises(mf.ManifestError, match="missing"):
        mf.validate_manifest({k: v for k, v in good.items() if k != "cost"})
    with pytest.raises(mf.ManifestError, match="latency"):
        mf.validate_manifest({**good, "latency": {"wall_clock_s": 1.0}})
    with pytest.raises(mf.ManifestError, match="strict JSON"):
        mf.validate_manifest({**good, "aggregation_stats": {"silhouette": float("nan")}})


# ----------------------------------------------------------- dataset digest

def test_dataset_hash_stable_and_sensitive(context_dir):
    first = mf.dataset_sha256(context_dir)
    assert mf.dataset_sha256(context_dir) == first

    (context_dir / "PMC2.json").write_text('{"paper_id": "PMC2", "x": 1}', encoding="utf-8")
    mf._dataset_sha256_cached.cache_clear()
    assert mf.dataset_sha256(context_dir) != first


def test_dataset_hash_detects_missing_paper(context_dir):
    full = mf.dataset_sha256(context_dir)
    (context_dir / "PMC3.json").unlink()
    mf._dataset_sha256_cached.cache_clear()
    assert mf.dataset_sha256(context_dir) != full


def test_dataset_hash_ignores_line_endings(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    (a / "P.json").write_bytes(b'{\n "k": 1\n}\n')
    (b / "P.json").write_bytes(b'{\r\n "k": 1\r\n}\r\n')
    assert mf.dataset_sha256(a) == mf.dataset_sha256(b)


def test_dataset_hash_refuses_empty_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        mf.dataset_sha256(tmp_path)


# ------------------------------------------------------------- atomicity

@pytest.fixture
def manifest(configs, context_dir):
    g = tree4()
    return build(g, results_for(g, [1] * 4), configs, context_dir)


def test_write_then_read(tmp_path, manifest):
    cell_dir = tmp_path / "cell"
    assert not mf.is_complete(cell_dir)
    mf.write_manifest(cell_dir, manifest)
    assert mf.is_complete(cell_dir)
    assert mf.read_manifest(cell_dir) == manifest
    assert not (cell_dir / "manifest.json.tmp").exists()


def test_crash_during_write_leaves_cell_incomplete(tmp_path, manifest, monkeypatch):
    cell_dir = tmp_path / "cell"

    def boom(fd):
        raise OSError("disk died")
    monkeypatch.setattr(mf.os, "fsync", boom)

    with pytest.raises(OSError):
        mf.write_manifest(cell_dir, manifest)
    assert not mf.is_complete(cell_dir)
    assert not (cell_dir / "manifest.json.tmp").exists()


def test_crash_before_rename_leaves_cell_incomplete(tmp_path, manifest, monkeypatch):
    cell_dir = tmp_path / "cell"

    def killed(src, dst):
        raise KeyboardInterrupt  # e.g. SLURM time limit, mid-write
    monkeypatch.setattr(mf.os, "replace", killed)

    with pytest.raises(KeyboardInterrupt):
        mf.write_manifest(cell_dir, manifest)
    assert not mf.is_complete(cell_dir)


def test_stray_tmp_does_not_count_as_complete(tmp_path):
    (tmp_path / "manifest.json.tmp").write_text("{", encoding="utf-8")
    assert not mf.is_complete(tmp_path)


def test_invalid_manifest_never_reaches_disk(tmp_path, manifest):
    with pytest.raises(mf.ManifestError):
        mf.write_manifest(tmp_path, {**manifest, "bonus": 1})
    assert not mf.is_complete(tmp_path)


def test_refuses_to_overwrite_complete_cell(tmp_path, manifest):
    mf.write_manifest(tmp_path, manifest)
    with pytest.raises(FileExistsError):
        mf.write_manifest(tmp_path, manifest)
    mf.write_manifest(tmp_path, {**manifest, "run_id": "again"}, overwrite=True)
    assert mf.read_manifest(tmp_path)["run_id"] == "again"


def test_git_sha_prefers_env(monkeypatch):
    monkeypatch.setenv("GLP1R_GIT_SHA", "abc123\n")
    assert mf.git_sha() == "abc123"
