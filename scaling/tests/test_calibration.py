"""Tests for scoring/calibration.py and scripts/calibrate_judge.py."""

import asyncio
import csv
import importlib.util
import json
import math
import pathlib
import sys
from dataclasses import replace

import pytest

from core.types import ALL_SLOTS, FREE_TEXT_SLOTS, LIST_SLOTS, Cell
from metrics.manifest import write_manifest
from scoring import calibration as cal
from scoring.judge import MockJudge, Verdict
from scoring.loader import load_key
from scoring.score import score_prediction
from tests.mocks import mock_key, mock_key_record, mock_predictions
from tests.test_merge_results import BASE

ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("calibrate_judge", ROOT / "scripts" / "calibrate_judge.py")
cj = importlib.util.module_from_spec(_spec)
sys.modules["calibrate_judge"] = cj
_spec.loader.exec_module(cj)


def run(c):
    return asyncio.run(c)


def distinct_key(pid: str, tag: str):
    """A key whose every text differs from other papers' (tag in each)."""
    k = mock_key()
    texts = {s: f"{tag} {s}" for s in FREE_TEXT_SLOTS}
    lists = {s: (f"{tag} {s} item 1", f"{tag} {s} item 2") for s in LIST_SLOTS}
    return replace(k, **texts, **lists)


@pytest.fixture
def keys_dir(tmp_path):
    d = tmp_path / "keys"
    d.mkdir()
    for pid, tag in (("PMC1", "alpha"), ("PMC2", "beta"), ("PMC3", "gamma")):
        (d / f"{pid}.json").write_text(json.dumps(mock_key_record(pid, distinct_key(pid, tag))),
                                       encoding="utf-8")
    return d


def keys(keys_dir):
    return [load_key(p, keys_dir) for p in ("PMC1", "PMC2", "PMC3")]


# ------------------------------------------------------------------- probes

def test_honest_judge_passes_probes(keys_dir):
    r = run(cal.run_probes(keys(keys_dir), MockJudge()))
    assert r["passed"] is True
    assert set(r["by_probe"]) == set(cal.PROBES)
    for p in cal.PROBES:
        assert r["by_probe"][p]["mean"] == 0.0
    # every judged slot, every probe, every paper
    per_paper = len(FREE_TEXT_SLOTS + LIST_SLOTS) * len(cal.PROBES)
    assert len(r["items"]) == 3 * per_paper
    assert r["nonzero_items"] == []


def test_judge_that_rewards_anything_fails(keys_dir):
    class Gullible:
        name = "gullible"

        async def grade(self, *a):
            return Verdict(score=1.0, raw="SCORE: 2")

        async def match(self, slot, p, r, e, seed):
            return Verdict(pairs=[(0, 0)], raw="MATCHES: P1=R1")

    r = run(cal.run_probes(keys(keys_dir), Gullible()))
    assert r["passed"] is False
    assert r["checks"]["empty"]["pass"] is False and r["checks"]["generic"]["pass"] is False
    assert r["checks"]["other_paper"]["warn"] is True
    assert len(r["nonzero_items"]) == len(r["items"])


def test_probes_use_the_next_paper_and_skip_absent_references(keys_dir):
    ks = keys(keys_dir)
    absent = replace(ks[0], slots=replace(ks[0].slots, **{FREE_TEXT_SLOTS[1]: None}))
    r = run(cal.run_probes([absent, ks[1]], MockJudge()))
    other = {it["other_paper"] for it in r["items"] if it["probe"] == "other_paper"}
    assert other == {"PMC1", "PMC2"}
    assert not [it for it in r["items"] if it["paper_id"] == "PMC1" and it["slot"] == FREE_TEXT_SLOTS[1]]


def test_single_key_has_no_other_paper_probe(keys_dir):
    r = run(cal.run_probes(keys(keys_dir)[:1], MockJudge()))
    assert "other_paper" not in r["by_probe"]


def test_failed_probe_calls_are_counted(keys_dir):
    class Broken(MockJudge):
        async def grade(self, *a):
            return Verdict(score=None, error="unparseable judge reply")

    r = run(cal.run_probes(keys(keys_dir), Broken()))
    assert r["by_probe"]["empty"]["failures"] > 0


# -------------------------------------------------------------- consistency

def score_json(pred, key, judge, run_id, repeats=3):
    result = run(score_prediction(pred, key, judge, repeats=repeats))
    return {"run_id": run_id, "repeats": repeats, "prediction_sha256": f"sha-{run_id}",
            "cell": Cell("tree", 4, key.paper_id).to_dict(), "result": result}


class Wobbly(MockJudge):
    """Repeat 0 says 1.0, repeats 1 and 2 say 0.5."""
    name = "wobbly"

    async def grade(self, slot, p, r, e, seed):
        return Verdict(score=1.0 if seed % 3 == 0 else 0.5)


def test_steady_judge_is_fully_consistent(keys_dir):
    k = keys(keys_dir)[0]
    scores = [score_json(mock_predictions(1, 0.5, seed=i)[0], k, MockJudge(), f"r{i}") for i in range(5)]
    rep = cal.consistency(scores, min_gap=0.05)
    assert rep["cell_overall_sd"] == 0.0
    assert all(g == 0.0 for g in rep["resolvable_gap"].values())
    for name, s in rep["per_slot"].items():
        assert s["unanimous_rate"] == 1.0 and s["mean_sd"] == 0.0


def test_noisy_judge_gap_matches_formula(keys_dir):
    k = keys(keys_dir)[0]
    scores = [score_json(k.slots, k, Wobbly(), f"r{i}") for i in range(4)]
    rep = cal.consistency(scores, min_gap=0.05, papers_per_condition=(10, 97))

    # Every free-text slot reaches the judge and varies 1.0, 0.5, 0.5 across
    # repeats; categoricals and the (identical) list are fixed at 1.0.
    judged = len(FREE_TEXT_SLOTS)
    fixed = len(ALL_SLOTS) - judged
    per_repeat = [(fixed + judged * x) / len(ALL_SLOTS) for x in (1.0, 0.5, 0.5)]
    m = sum(per_repeat) / 3
    var = sum((x - m) ** 2 for x in per_repeat) / 2
    assert rep["cell_overall_sd"] == pytest.approx(math.sqrt(var))
    assert rep["resolvable_gap"]["10"] == pytest.approx(1.96 * math.sqrt(2 * var / (3 * 10)))
    assert rep["per_slot"]["primary_finding"]["unanimous_rate"] == 0.0


def test_consistency_needs_repeats(keys_dir):
    k = keys(keys_dir)[0]
    rep = cal.consistency([score_json(k.slots, k, MockJudge(), "r", repeats=1)], min_gap=0.05)
    assert "repeats >= 2" in rep["error"]


# ------------------------------------------------------------ kappa, pearson

def test_weighted_kappa():
    assert cal.weighted_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == pytest.approx(1.0)
    assert cal.weighted_kappa([1, 1], [1, 1]) is None                  # undefined
    assert cal.weighted_kappa([0, 2, 0, 2], [2, 0, 2, 0]) < 0          # systematic opposite
    near = cal.weighted_kappa([0, 1, 2, 2, 1], [0, 1, 2, 1, 1])
    far = cal.weighted_kappa([0, 1, 2, 2, 1], [0, 1, 2, 0, 1])
    assert near > far                                                    # quadratic weighting


def test_pearson():
    assert cal.pearson([0, 0.5, 1], [0, 0.5, 1]) == pytest.approx(1.0)
    assert cal.pearson([0, 1], [0, 1]) is None
    assert cal.pearson([1, 1, 1], [0, 0.5, 1]) is None


# --------------------------------------------------- labels and agreement

@pytest.fixture
def judged(keys_dir):
    """Score.json contents plus predictions for two papers; every judged slot
    has a prediction that differs in wording, so the judge decides each."""
    out = []
    for pid in ("PMC1", "PMC2"):
        k = load_key(pid, keys_dir)
        pred = replace(k.slots, **{s: f"paraphrase of {getattr(k.slots, s)}" for s in FREE_TEXT_SLOTS},
                       **{s: tuple(f"reworded {x}" for x in getattr(k.slots, s)) for s in LIST_SLOTS})
        out.append((score_json(pred, k, MockJudge(), f"run-{pid}"), pred.to_dict(), k))
    return out


def fill(path, out, rule):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        rule(row)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cal.LABEL_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return out


def test_label_sheet_is_blind_and_complete(judged, tmp_path):
    rows = cal.export_label_rows(judged)
    assert len(rows) == 2 * len(FREE_TEXT_SLOTS + LIST_SLOTS)
    assert "score" not in " ".join(cal.LABEL_COLUMNS).replace("human_score", "")
    for r in rows:
        assert r["human_score"] == "" and r["human_matches"] == ""
        if r["kind"] == "match":
            assert r["predicted"].startswith("P1. ") and r["reference"].startswith("R1. ")
    p = tmp_path / "s.csv"
    cal.write_label_sheet(p, rows)
    assert p.read_bytes().startswith(b"\xef\xbb\xbf")   # BOM, for Excel


def test_sample_is_deterministic(judged):
    a = cal.export_label_rows(judged, sample=3, seed=1)
    assert len(a) == 3 and a == cal.export_label_rows(judged, sample=3, seed=1)


def test_agreement_with_a_human_who_matches_the_judge(judged, tmp_path):
    sheet = tmp_path / "sheet.csv"
    cal.write_label_sheet(sheet, cal.export_label_rows(judged))

    def same_as_mock(row):  # MockJudge scored every paraphrase 0
        row["human_score" if row["kind"] == "grade" else "human_matches"] = "0"

    def generous(row):
        if row["kind"] == "grade":
            row["human_score"] = "2"
        else:
            row["human_matches"] = row["n_pred"]

    a = cal.read_labels(fill(sheet, tmp_path / "a.csv", same_as_mock))
    b = cal.read_labels(fill(sheet, tmp_path / "b.csv", generous))
    rep = cal.agreement([s for s, _, _ in judged], {"a": a, "b": b})
    ja, jb = rep["judge_vs_human"]["a"], rep["judge_vs_human"]["b"]
    assert ja["grade"]["exact_agreement"] == 1.0 and ja["grade"]["mae"] == 0.0
    assert jb["grade"]["exact_agreement"] == 0.0 and jb["grade"]["mae"] == 1.0
    assert ja["match"]["f1_mae"] == 0.0 and jb["match"]["f1_mae"] == 1.0
    assert rep["human_vs_human"]["a~b"]["overlap"] == ja["overlap"]
    assert rep["unlabelled_judged_items"] == 0


def test_blank_labels_are_skipped(judged, tmp_path):
    sheet = tmp_path / "sheet.csv"
    cal.write_label_sheet(sheet, cal.export_label_rows(judged))
    assert cal.read_labels(sheet) == {}


@pytest.mark.parametrize("value,kind,msg", [
    ("3", "grade", "not 0, 1 or 2"),
    ("1.5", "grade", "whole number"),
    ("yes", "grade", "whole number"),
    ("9", "match", "not in 0..2"),
])
def test_bad_labels_name_the_line(judged, tmp_path, value, kind, msg):
    sheet = tmp_path / "sheet.csv"
    cal.write_label_sheet(sheet, cal.export_label_rows(judged))
    done = {"x": False}

    def one_bad(row):
        if row["kind"] == kind and not done["x"]:
            row["human_score" if kind == "grade" else "human_matches"] = value
            done["x"] = True

    with pytest.raises(cal.LabelError, match=r"line \d+: .*" + msg.replace(".", r"\.")):
        cal.read_labels(fill(sheet, tmp_path / "bad.csv", one_bad))


def test_stale_labels_are_refused(judged, tmp_path):
    sheet = tmp_path / "sheet.csv"
    cal.write_label_sheet(sheet, cal.export_label_rows(judged))
    labels = cal.read_labels(fill(sheet, tmp_path / "a.csv",
                                  lambda r: r.update({"human_score": "0", "human_matches": "0"})))
    changed = [dict(s, prediction_sha256="new") for s, _, _ in judged]
    with pytest.raises(cal.LabelError, match="different prediction"):
        cal.agreement(changed, {"a": labels})


# ------------------------------------------------------------------ the CLI

@pytest.fixture
def scored_runs(tmp_path, keys_dir):
    """Two complete, judged cells on disk, scored with repeats=3."""
    from tests.test_run_judge import rj
    runs = tmp_path / "runs"
    cfg = tmp_path / "experiment.yaml"
    cfg.write_text("experiment: {id: t, seed: 5, split: dev}\n"
                   "scoring: {judge: {model: null, temperature: 0.0, repeats: 3}}\n", encoding="utf-8")
    for pid in ("PMC1", "PMC2"):
        k = load_key(pid, keys_dir)
        pred = replace(k.slots, primary_finding="paraphrased finding")
        cell = Cell("tree", 4, pid)
        d = runs / cell.rel_path()
        d.mkdir(parents=True)
        (d / "prediction.json").write_text(json.dumps(pred.to_dict()), encoding="utf-8")
        write_manifest(d, {**BASE, "cell": cell.to_dict(), "run_id": pid})
    assert rj.main(["--config", str(cfg), "--runs-root", str(runs), "--keys", str(keys_dir),
                    "--mock-judge"]) == 0
    return {"runs": runs, "cfg": cfg, "keys": keys_dir}


def cli(*args):
    return cj.main([str(a) for a in args])


def test_cli_probe(keys_dir, tmp_path, capsys):
    out = tmp_path / "probe.json"
    assert cli("probe", "--keys", keys_dir, "--mock-judge", "--papers", "PMC1,PMC2", "--out", out) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["passed"] and rep["papers"] == ["PMC1", "PMC2"]
    assert "PASS" in capsys.readouterr().out


def test_cli_probe_reads_a_paper_file(keys_dir, tmp_path):
    f = tmp_path / "dev.txt"
    f.write_text("# dev papers\nPMC3\nPMC1  # first\n", encoding="utf-8")
    out = tmp_path / "p.json"
    assert cli("probe", "--keys", keys_dir, "--mock-judge", "--papers", f, "--out", out) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["papers"] == ["PMC3", "PMC1"]


def test_cli_probe_needs_a_judge(keys_dir, tmp_path, capsys):
    assert cli("probe", "--keys", keys_dir, "--out", tmp_path / "p.json") == 2


def test_cli_consistency(scored_runs, tmp_path, capsys):
    out = tmp_path / "c.json"
    assert cli("--config", scored_runs["cfg"], "consistency", "--runs-root", scored_runs["runs"],
               "--out", out) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["cells"] == 2 and rep["repeats"] == 3
    assert "OK" in capsys.readouterr().out


def test_cli_export_then_agreement(scored_runs, tmp_path, capsys):
    sheet = tmp_path / "labels.csv"
    assert cli("--config", scored_runs["cfg"], "export-labels", "--runs-root", scored_runs["runs"],
               "--keys", scored_runs["keys"], "--out", sheet) == 0
    def like_the_mock(r):  # 2 when the prediction is the reference verbatim, else 0
        if r["kind"] == "grade":
            r["human_score"] = "2" if r["predicted"] == r["reference"] else "0"

    filled = fill(sheet, tmp_path / "banu.csv", like_the_mock)
    out = tmp_path / "agree.json"
    assert cli("agreement", "--runs-root", scored_runs["runs"], "--labels", filled, "--out", out) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["judge_vs_human"]["banu"]["grade"]["exact_agreement"] == 1.0


def test_cli_refuses_mixed_judges(scored_runs, tmp_path):
    p = next(scored_runs["runs"].rglob("score.json"))
    s = json.loads(p.read_text(encoding="utf-8"))
    s["judge_sha256"] = "another-judge"
    p.write_text(json.dumps(s), encoding="utf-8")
    with pytest.raises(SystemExit, match="different judges"):
        cli("consistency", "--runs-root", scored_runs["runs"])
