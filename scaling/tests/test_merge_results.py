"""Tests for scripts/merge_results.py. The refusals are the point: a merge of
runs from different code, config or data must never produce a table."""

import copy
import csv
import importlib.util
import json
import pathlib
import sys

import pytest

from core.types import Cell
from metrics.manifest import write_manifest

ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("merge_results", ROOT / "scripts" / "merge_results.py")
merge = importlib.util.module_from_spec(_spec)
sys.modules["merge_results"] = merge  # dataclasses look the module up here
_spec.loader.exec_module(merge)

BASE = {
    "run_id": "r", "experiment_id": "scaling_v1", "owner": "banu",
    "cell": None, "split": "dev",
    "core_sha256": "core-A", "config_sha256": "cfg-A", "dataset_sha256": "data-A",
    "git_sha": "g1", "seed": 20261208, "model": "/models/agent",
    "graph": {"nodes": 4, "edges": 3, "density": 0.25, "longest_path": 2, "mean_in_degree": 0.75},
    "cost": {"llm_calls": 8, "prompt_tokens": 400, "completion_tokens": 200,
             "tool_calls": 0, "cache_hits": 0, "gpu_seconds": 10.0},
    "latency": {"wall_clock_s": 10.0, "critical_path_s": 7.0, "mean_node_s": 2.5, "p95_node_s": 4.0},
    "reliability": {"node_failures": 0, "parse_retries": 0, "timeouts": 0, "tool_failures": 0},
    "aggregation_stats": {"votes": {"increase": 4}},
    "started_at": "2026-12-08T12:00:00+00:00", "ended_at": "2026-12-08T12:00:10+00:00",
}


def put(root, owner, topology, n, paper, **override):
    cell = Cell(topology, n, paper)
    m = copy.deepcopy(BASE)
    m.update(owner=owner, cell=cell.to_dict(), run_id=f"{owner}-{paper}-{n}", **override)
    return write_manifest(root / "scaling_v1" / cell.rel_path(), m)


@pytest.fixture
def three(tmp_path):
    roots = {p: tmp_path / p for p in ("uzayr", "vrishab", "banu")}
    topo = {"uzayr": "chain", "vrishab": "star", "banu": "tree"}
    for owner, root in roots.items():
        for n in (4, 16):
            for paper in ("PMC1", "PMC2"):
                put(root, owner, topo[owner], n, paper)
    return roots


def run(roots, tmp_path, capsys):
    out = tmp_path / "merged.csv"
    code = merge.main([*map(str, roots), "--out", str(out)])
    return code, out, capsys.readouterr().out


def test_clean_merge(three, tmp_path, capsys):
    code, out, text = run(three.values(), tmp_path, capsys)
    assert code == 0, text
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(rows) == 12
    assert [(r["topology"], r["n_agents"], r["paper_id"]) for r in rows[:3]] == \
        [("chain", "4", "PMC1"), ("chain", "4", "PMC2"), ("chain", "16", "PMC1")]
    assert rows[0]["cost.llm_calls"] == "8"
    assert rows[0]["latency.critical_path_s"] == "7.0"
    assert json.loads(rows[0]["aggregation_stats"]) == {"votes": {"increase": 4}}
    assert list(rows[0]) == merge.flat_columns()
    assert not out.with_name(out.name + ".tmp").exists()
    assert "MERGED 12 cells" in text


@pytest.mark.parametrize("field", ["core_sha256", "config_sha256", "dataset_sha256"])
def test_refuses_provenance_mismatch_and_names_the_culprit(three, tmp_path, capsys, field):
    put(three["vrishab"], "vrishab", "star", 64, "PMC1", **{field: "DRIFTED"})
    code, out, text = run(three.values(), tmp_path, capsys)
    assert code == 1
    assert not out.exists()
    assert "MERGE REFUSED" in text
    assert f"{field} disagrees" in text
    assert "DRIFTED" in text and "vrishab" in text
    assert "star" in text and "n64" in text  # the example path points at the run


def test_dev_and_final_never_mix(three, tmp_path, capsys):
    # split lives in experiment.yaml, so a final-split run has its own config hash
    put(three["banu"], "banu", "tree", 4, "PMC9", split="final", config_sha256="cfg-final")
    code, _, text = run(three.values(), tmp_path, capsys)
    assert code == 1 and "config_sha256 disagrees" in text


def test_refuses_duplicate_cell(three, tmp_path, capsys):
    put(three["banu"], "banu", "star", 4, "PMC1")  # star is Vrishab's, and he ran it
    code, _, text = run(three.values(), tmp_path, capsys)
    assert code == 1
    assert "star/n4/PMC1/r0 appears 2 times" in text


def test_refuses_manifest_at_wrong_path(three, tmp_path, capsys):
    m = copy.deepcopy(BASE)
    m.update(cell=Cell("tree", 64, "PMC7").to_dict())
    write_manifest(three["banu"] / "scaling_v1" / "tree" / "n128" / "PMC7" / "r0", m)
    code, _, text = run(three.values(), tmp_path, capsys)
    assert code == 1 and "describes tree/n64/PMC7/r0 but sits at" in text


def test_refuses_contract_violation(three, tmp_path, capsys):
    p = put(three["banu"], "banu", "tree", 64, "PMC1")
    m = json.loads(p.read_text(encoding="utf-8"))
    m["bonus"] = 1
    p.write_text(json.dumps(m), encoding="utf-8")
    code, _, text = run(three.values(), tmp_path, capsys)
    assert code == 1 and "breaks the contract" in text and "bonus" in text


def test_refuses_unreadable_manifest(three, tmp_path, capsys):
    d = three["banu"] / "scaling_v1" / "tree" / "n64" / "PMC1" / "r0"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text("{ half writ", encoding="utf-8")
    code, _, text = run(three.values(), tmp_path, capsys)
    assert code == 1 and "unreadable manifest" in text


def test_refuses_missing_source(three, tmp_path, capsys):
    code, _, text = run([*three.values(), tmp_path / "nobody"], tmp_path, capsys)
    assert code == 1 and "not a directory" in text


def test_incomplete_cells_are_skipped(three, tmp_path, capsys):
    d = three["banu"] / "scaling_v1" / "tree" / "n64" / "PMC1" / "r0"
    (d / "nodes").mkdir(parents=True)
    (d / "manifest.json.tmp").write_text("{", encoding="utf-8")
    (d / "prediction.json").write_text("{}", encoding="utf-8")
    code, out, _ = run(three.values(), tmp_path, capsys)
    assert code == 0
    assert len(list(csv.DictReader(out.open(encoding="utf-8")))) == 12


def test_nothing_found(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    code, out, text = run([empty], tmp_path, capsys)
    assert code == 2 and not out.exists()


def test_different_git_commits_allowed_but_reported(three, tmp_path, capsys):
    put(three["banu"], "banu", "tree", 64, "PMC1", git_sha="g2")
    code, _, text = run(three.values(), tmp_path, capsys)
    assert code == 0
    assert "different git commits" in text and "g2" in text


def test_reports_every_problem_at_once(three, tmp_path, capsys):
    put(three["banu"], "banu", "tree", 64, "PMC1", core_sha256="X")
    put(three["banu"], "banu", "star", 4, "PMC2")
    code, _, text = run(three.values(), tmp_path, capsys)
    assert code == 1
    assert "core_sha256 disagrees" in text and "appears 2 times" in text
