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
    "reliability": {"node_failures": 0, "parse_retries": 0, "timeouts": 0, "tool_failures": 0,
                    "failed_calls": 0},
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


# ================================================================== scores

from core.types import ALL_SLOTS  # noqa: E402
from metrics.manifest import atomic_write_json, normalised_digest  # noqa: E402
from scoring.score import validate_score  # noqa: E402
from tests.mocks import mock_predictions  # noqa: E402


def score(manifest_path, *, overall=0.5, judge_sha="J1", model="judge-x", repeats=3,
          key_sha=None, verified=False, run_id=None):
    """Write prediction.json + a valid score.json beside a manifest."""
    d = manifest_path.parent
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    pred = d / "prediction.json"
    pred.write_text(json.dumps(mock_predictions(1)[0].to_dict()), encoding="utf-8")
    s = {
        "cell": m["cell"], "run_id": run_id or m["run_id"],
        "prediction_sha256": normalised_digest(pred),
        "key_sha256": key_sha or f"key-{m['cell']['paper_id']}",
        "key_annotator": "draft" if not verified else "two humans",
        "key_human_verified": verified,
        "judge_model": model, "judge_sha256": judge_sha, "judge_temperature": 0.0,
        "repeats": repeats, "seed": 5,
        "result": {"slots": {x: {"method": "exact", "scores": [overall], "score": overall}
                             for x in ALL_SLOTS},
                   "overall": overall,
                   "judge": {"name": model, "calls": 9, "failures": 1, "prompt_tokens": 0,
                             "completion_tokens": 0, "latency_ms": 0.0}},
        "started_at": "2026-12-09T00:00:00+00:00", "ended_at": "2026-12-09T00:00:01+00:00",
    }
    validate_score(s)
    atomic_write_json(d / "score.json", s)
    return d


def score_all(roots, **kw):
    for root in roots:
        for p in root.rglob("manifest.json"):
            score(p, **kw)


def rows_of(out):
    return list(csv.DictReader(out.open(encoding="utf-8")))


def test_scores_become_columns(three, tmp_path, capsys):
    score_all(three.values(), overall=0.75)
    code, out, text = run(three.values(), tmp_path, capsys)
    assert code == 0, text
    row = rows_of(out)[0]
    assert row["score.overall"] == "0.75"
    assert all(row[f"score.{s}"] == "0.75" for s in ALL_SLOTS)
    assert row["score.judge_failures"] == "1" and row["judge_repeats"] == "3"
    assert row["judge_sha256"] == "J1" and row["key_human_verified"] == "False"
    assert "MERGED 12 cells (12 scored)" in text
    assert "0.750" in text                       # mean score in the summary
    assert "NOT human-verified" in text          # draft keys are announced


def test_unscored_cells_have_empty_columns(three, tmp_path, capsys):
    score_all([three["banu"]])
    code, out, text = run(three.values(), tmp_path, capsys)
    assert code == 0
    by_topo = {r["topology"]: r for r in rows_of(out)}
    assert by_topo["tree"]["score.overall"] == "0.5"
    assert by_topo["star"]["score.overall"] == "" and by_topo["star"]["judge_sha256"] == ""
    assert "8 cell(s) are not scored yet" in text


def test_require_scores_refuses_unscored(three, tmp_path, capsys):
    score_all([three["banu"]])
    out = tmp_path / "m.csv"
    code = merge.main([*map(str, three.values()), "--out", str(out), "--require-scores"])
    text = capsys.readouterr().out
    assert code == 1 and not out.exists()
    assert "8 of 12 runs have no score.json" in text and "vrishab" in text and "uzayr" in text


def test_require_scores_passes_when_all_scored(three, tmp_path, capsys):
    score_all(three.values())
    code = merge.main([*map(str, three.values()), "--out", str(tmp_path / "m.csv"), "--require-scores"])
    assert code == 0


@pytest.mark.parametrize("field,kw", [
    ("judge_sha256", {"judge_sha": "J2"}),
    ("judge_model", {"model": "another-judge"}),
    ("repeats", {"repeats": 1}),
])
def test_refuses_scores_from_different_judges(three, tmp_path, capsys, field, kw):
    score_all([three["uzayr"], three["banu"]])
    score_all([three["vrishab"]], **kw)
    code, out, text = run(three.values(), tmp_path, capsys)
    assert code == 1 and not out.exists()
    assert f"{field} disagrees across 12 scored runs" in text and "vrishab" in text


def test_refuses_one_paper_scored_against_two_keys(three, tmp_path, capsys):
    score_all([three["uzayr"], three["banu"]])
    for p in three["vrishab"].rglob("manifest.json"):
        cell = json.loads(p.read_text(encoding="utf-8"))["cell"]
        score(p, key_sha="corrected-key" if cell["paper_id"] == "PMC1" else None)
    code, _, text = run(three.values(), tmp_path, capsys)
    assert code == 1
    assert "key_sha256 for PMC1 disagrees" in text and "corrected-key" in text
    assert "key_sha256 for PMC2" not in text


def test_refuses_stale_score(three, tmp_path, capsys):
    d = score(next(three["banu"].rglob("manifest.json")))
    (d / "prediction.json").write_text('{"changed": true}', encoding="utf-8")
    code, _, text = run(three.values(), tmp_path, capsys)
    assert code == 1 and "stale score" in text


def test_refuses_score_from_another_run(three, tmp_path, capsys):
    score(next(three["banu"].rglob("manifest.json")), run_id="an-earlier-attempt")
    code, _, text = run(three.values(), tmp_path, capsys)
    assert code == 1 and "belongs to another run" in text


def test_refuses_invalid_score(three, tmp_path, capsys):
    d = next(three["banu"].rglob("manifest.json")).parent
    (d / "score.json").write_text('{"result": {}}', encoding="utf-8")
    code, _, text = run(three.values(), tmp_path, capsys)
    assert code == 1 and "invalid score" in text


def test_refuses_score_without_prediction(three, tmp_path, capsys):
    d = score(next(three["banu"].rglob("manifest.json")))
    (d / "prediction.json").unlink()
    code, _, text = run(three.values(), tmp_path, capsys)
    assert code == 1 and "prediction.json is missing" in text


def test_verified_keys_raise_no_warning(three, tmp_path, capsys):
    score_all(three.values(), verified=True)
    code, _, text = run(three.values(), tmp_path, capsys)
    assert code == 0 and "NOT human-verified" not in text


# ------------------------------------------------------------ null cache hits

def test_unmeasured_cache_hits_merge_as_empty(three, tmp_path, capsys):
    cost = dict(BASE["cost"], cache_hits=None)
    put(three["banu"], "banu", "tree", 64, "PMC1", cost=cost)
    code, out, text = run(three.values(), tmp_path, capsys)
    assert code == 0, text
    row = next(r for r in rows_of(out) if r["n_agents"] == "64")
    assert row["cost.cache_hits"] == ""          # unknown, not 0
    assert any(r["cost.cache_hits"] == "0" for r in rows_of(out))


# ------------------------------------------------------------- expected cells

def the_twelve():
    topo = {"uzayr": "chain", "vrishab": "star", "banu": "tree"}
    return [Cell(t, n, p) for t in topo.values() for n in (4, 16) for p in ("PMC1", "PMC2")]


def cell_list(path, cells, extra_lines=()):
    lines = [json.dumps(c.to_dict()) for c in cells] + list(extra_lines)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_expect(roots, tmp_path, capsys, *lists):
    out = tmp_path / "merged.csv"
    code = merge.main([*map(str, roots), "--out", str(out), "--expect", *map(str, lists)])
    return code, out, capsys.readouterr().out


def test_expect_passes_when_every_cell_is_present(three, tmp_path, capsys):
    cells = cell_list(tmp_path / "cells.jsonl", the_twelve(), extra_lines=[""])
    code, out, text = run_expect(three.values(), tmp_path, capsys, cells)
    assert code == 0, text
    assert "all 12 expected cells present" in text


def test_expect_accepts_one_list_per_person(three, tmp_path, capsys):
    twelve = the_twelve()
    lists = [cell_list(tmp_path / f"{t}.jsonl", [c for c in twelve if c.topology == t])
             for t in ("chain", "star", "tree")]
    code, _, text = run_expect(three.values(), tmp_path, capsys, *lists)
    assert code == 0, text


def test_expect_refuses_and_names_missing_cells(three, tmp_path, capsys):
    # a cell whose every node failed writes no manifest: it must not vanish
    cells = cell_list(tmp_path / "cells.jsonl", the_twelve() + [Cell("tree", 64, "PMC3")])
    code, out, text = run_expect(three.values(), tmp_path, capsys, cells)
    assert code == 1 and not out.exists()
    assert "1 of 13 expected cells have no manifest" in text
    assert "tree n=64: 1, e.g. tree/n64/PMC3/r0" in text


def test_expect_refuses_cells_not_in_the_list(three, tmp_path, capsys):
    cells = cell_list(tmp_path / "cells.jsonl",
                      [c for c in the_twelve() if c != Cell("star", 16, "PMC2")])
    code, _, text = run_expect(three.values(), tmp_path, capsys, cells)
    assert code == 1
    assert "1 cell(s) have a manifest but are not in the cell list" in text
    assert "star/n16/PMC2/r0" in text


def test_expect_with_no_runs_refuses_rather_than_nothing_found(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    cells = cell_list(tmp_path / "cells.jsonl", [Cell("tree", 4, "PMC1")])
    code, _, text = run_expect([empty], tmp_path, capsys, cells)
    assert code == 1 and "1 of 1 expected cells have no manifest" in text


@pytest.mark.parametrize("line,why", [
    ("{not json", "not JSON"),
    ('["tree", 4, "PMC1", 0]', "expected an object"),
    ('{"topology": "tree", "n_agents": 4, "paper_id": "PMC1"}', "missing ['repeat']"),
    ('{"topology": "tree", "n_agents": 4, "paper_id": "PMC1", "repeat": 0, "owner": "banu"}',
     "unexpected ['owner']"),
    ('{"topology": "tree", "n_agents": "4", "paper_id": "PMC1", "repeat": 0}', "n_agents must be"),
    ('{"topology": "tree", "n_agents": 0, "paper_id": "PMC1", "repeat": 0}', "n_agents must be"),
    ('{"topology": "tree", "n_agents": true, "paper_id": "PMC1", "repeat": 0}', "n_agents must be"),
    ('{"topology": "", "n_agents": 4, "paper_id": "PMC1", "repeat": 0}', "topology must be"),
    ('{"topology": "tree", "n_agents": 4, "paper_id": "PMC1", "repeat": -1}', "repeat must be"),
])
def test_expect_refuses_a_malformed_cell_list_with_its_line(three, tmp_path, capsys, line, why):
    cells = cell_list(tmp_path / "cells.jsonl", the_twelve(), extra_lines=[line])
    code, _, text = run_expect(three.values(), tmp_path, capsys, cells)
    assert code == 1
    assert "cells.jsonl:13" in text and why in text
    assert "expected cells have no manifest" not in text   # list errors come first


def test_expect_refuses_a_cell_listed_twice(three, tmp_path, capsys):
    twelve = the_twelve()
    a = cell_list(tmp_path / "a.jsonl", twelve)
    b = cell_list(tmp_path / "b.jsonl", twelve[:1])
    code, _, text = run_expect(three.values(), tmp_path, capsys, a, b)
    assert code == 1 and "already listed at" in text and "a.jsonl:1" in text


def test_expect_refuses_an_empty_or_missing_list(three, tmp_path, capsys):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    code, _, text = run_expect(three.values(), tmp_path, capsys, empty)
    assert code == 1 and "contain no cells" in text
    code, _, text = run_expect(three.values(), tmp_path, capsys, tmp_path / "nope.jsonl")
    assert code == 1 and "cannot read cell list" in text


def test_expect_reads_a_list_saved_with_a_bom(three, tmp_path, capsys):
    p = tmp_path / "cells.jsonl"
    p.write_text("\n".join(json.dumps(c.to_dict()) for c in the_twelve()), encoding="utf-8-sig")
    code, _, text = run_expect(three.values(), tmp_path, capsys, p)
    assert code == 0, text
