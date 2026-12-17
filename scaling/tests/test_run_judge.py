"""End-to-end tests for scripts/run_judge.py with the mock judge, plus the
static rule that scoring code never imports agent code."""

import ast
import importlib.util
import json
import pathlib
import sys

import pytest

from core.types import Cell
from metrics.manifest import write_manifest
from tests.mocks import mock_key_record, mock_predictions
from tests.test_merge_results import BASE

ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("run_judge", ROOT / "scripts" / "run_judge.py")
rj = importlib.util.module_from_spec(_spec)
sys.modules["run_judge"] = rj
_spec.loader.exec_module(rj)


@pytest.fixture
def setup(tmp_path):
    runs, keys = tmp_path / "runs", tmp_path / "keys"
    keys.mkdir()
    cfg = tmp_path / "experiment.yaml"
    cfg.write_text("experiment: {id: t, seed: 5, split: dev}\n"
                   "scoring: {judge: {model: null, temperature: 0.0, repeats: 3}}\n",
                   encoding="utf-8")
    preds = {"PMC1": mock_predictions(1, 1.0)[0], "PMC2": mock_predictions(1, 0.0)[0]}
    for pid, pred in preds.items():
        (keys / f"{pid}.json").write_text(json.dumps(mock_key_record(pid)), encoding="utf-8")
        cell = Cell("tree", 4, pid)
        d = runs / cell.rel_path()
        d.mkdir(parents=True)
        (d / "prediction.json").write_text(json.dumps(pred.to_dict()), encoding="utf-8")
        write_manifest(d, {**BASE, "cell": cell.to_dict(), "run_id": pid})
    return {"runs": runs, "keys": keys, "cfg": cfg}


def judge(setup, *extra):
    return rj.main(["--config", str(setup["cfg"]), "--runs-root", str(setup["runs"]),
                    "--keys", str(setup["keys"]), *extra])


def score_of(setup, pid):
    return json.loads((setup["runs"] / "tree" / "n4" / pid / "r0" / "score.json")
                      .read_text(encoding="utf-8"))


def test_scores_every_complete_cell(setup, capsys):
    assert judge(setup, "--mock-judge") == 0
    good, bad = score_of(setup, "PMC1"), score_of(setup, "PMC2")
    assert good["result"]["overall"] == 1.0
    assert bad["result"]["overall"] == 0.0
    assert good["repeats"] == 3 and good["seed"] == 5 and good["judge_model"] == "mock"
    assert good["run_id"] == "PMC1"
    assert len(good["judge_sha256"]) == 64 and len(good["key_sha256"]) == 64


def test_score_records_draft_key_and_warns(setup, capsys):
    assert judge(setup, "--mock-judge") == 0
    s = score_of(setup, "PMC1")
    assert s["key_human_verified"] is False
    assert s["key_annotator"] == "mock (MODEL DRAFT)"
    out = capsys.readouterr().out
    assert "WARNING: 2 cell(s)" in out and "NOT human-verified" in out


def test_no_warning_when_keys_are_human_verified(setup, capsys):
    for pid in ("PMC1", "PMC2"):
        (setup["keys"] / f"{pid}.json").write_text(json.dumps(
            mock_key_record(pid, annotator="A and B", agreement_checked=True)), encoding="utf-8")
    assert judge(setup, "--mock-judge") == 0
    assert score_of(setup, "PMC1")["key_human_verified"] is True
    assert "WARNING" not in capsys.readouterr().out


def test_second_run_skips_scored_cells(setup, capsys):
    judge(setup, "--mock-judge")
    first = score_of(setup, "PMC1")["started_at"]
    capsys.readouterr()
    assert judge(setup, "--mock-judge") == 0
    assert "2 already scored, 0 to score" in capsys.readouterr().out
    assert score_of(setup, "PMC1")["started_at"] == first


def test_no_skip_complete_rescores(setup, capsys):
    judge(setup, "--mock-judge")
    capsys.readouterr()
    judge(setup, "--mock-judge", "--no-skip-complete")
    assert "0 already scored, 2 to score" in capsys.readouterr().out


def test_dry_run_writes_nothing(setup, capsys):
    assert judge(setup, "--dry-run") == 0
    out = capsys.readouterr().out
    assert "would score" in out
    assert not list(setup["runs"].rglob("score.json"))


def test_incomplete_cells_are_not_judged(setup, capsys):
    d = setup["runs"] / "tree" / "n16" / "PMC1" / "r0"
    d.mkdir(parents=True)
    (d / "prediction.json").write_text(json.dumps(mock_predictions(1)[0].to_dict()),
                                       encoding="utf-8")  # no manifest: inference unfinished
    judge(setup, "--mock-judge")
    assert not (d / "score.json").exists()


def test_missing_key_fails_that_cell_only(setup, capsys):
    (setup["keys"] / "PMC2.json").unlink()
    assert judge(setup, "--mock-judge") == 1
    out = capsys.readouterr().out
    assert "FAILED" in out and "PMC2" in out and "no key" in out
    assert score_of(setup, "PMC1")["result"]["overall"] == 1.0


def test_real_judge_needs_a_model(setup):
    with pytest.raises(SystemExit, match="scoring.judge.model"):
        judge(setup)


def test_bad_paths_are_setup_errors(setup, tmp_path):
    assert rj.main(["--config", str(setup["cfg"]), "--runs-root", str(tmp_path / "no"),
                    "--keys", str(setup["keys"]), "--mock-judge"]) == 2


# -------------------------------------------------------- the import boundary

def imported_modules(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


@pytest.mark.parametrize("path", sorted((ROOT / "scoring").glob("*.py"))
                         + [ROOT / "scripts" / "run_judge.py", ROOT / "scripts" / "calibrate_judge.py"],
                         ids=lambda p: p.name)
def test_judging_never_imports_agent_code(path):
    bad = {m for m in imported_modules(path) if m == "agents" or m.startswith("agents.")}
    assert not bad, f"{path.name} imports {bad}"
