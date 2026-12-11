"""The 10 dev papers (config/dev_papers.txt) and how the cell list uses them.

All three of us must run the same 10 dev papers, so the list is a committed,
hashed file, not "the first 10 alphabetically" (what --papers 10 used to do).
"""

from __future__ import annotations

import collections
import importlib.util
import json
import pathlib
import random
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
REAL_CONTEXT = ROOT / "dataset" / "context"


def bcl():
    spec = importlib.util.spec_from_file_location("bcl_under_test", ROOT / "scripts" / "build_cell_list.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXPECTED = ["PMC10107991", "PMC12863000", "PMC13453602", "PMC4266362", "PMC5916221",
            "PMC6158035", "PMC8160450", "PMC8213797", "PMC9723222", "PMC9917294"]


def test_the_dev_list_is_the_ten_papers_drawn_on_2026_12_09():
    assert sorted(bcl().read_dev_papers()) == EXPECTED


def test_the_dev_list_is_hashed_into_core_sha256():
    spec = importlib.util.spec_from_file_location("ch", ROOT / "scripts" / "core_hash.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "config/dev_papers.txt" in mod.SHARED_FILES


def test_the_calibration_script_reads_the_same_file_the_same_way():
    """Banu's calibrate_judge.py --papers config/dev_papers.txt must see the same 10."""
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("cj", ROOT / "scripts" / "calibrate_judge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert sorted(mod.read_papers(str(ROOT / "config" / "dev_papers.txt"))) == EXPECTED


@pytest.mark.skipif(len(list(REAL_CONTEXT.glob("*.json"))) != 97, reason="needs the 97 context files")
def test_the_draw_is_reproducible_from_the_documented_rule():
    """Re-run the rule written in config/dev_papers.txt and get the same list."""
    cats = collections.defaultdict(list)
    for f in REAL_CONTEXT.glob("*.json"):
        cats[json.loads(f.read_text(encoding="utf-8"))["category"]].append(f.stem)
    drawn = []
    for cat, k in {"in_vivo": 3, "cell_mech": 3, "clinical": 3, "structural": 1}.items():
        ids = sorted(cats[cat])
        random.Random(f"glp1r-dev-split-20261208-{cat}").shuffle(ids)
        drawn += ids[:k]
    assert sorted(drawn) == EXPECTED


def _run(tmp_path, ctx, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "build_cell_list.py"),
                           "--runs-root", str(tmp_path / "runs"), "--context-dir", str(ctx),
                           "--topologies", "star", *args],
                          capture_output=True, text=True, cwd=ROOT, timeout=60)


def _fake_corpus(tmp_path, ids):
    ctx = tmp_path / "context"
    ctx.mkdir(exist_ok=True)
    for i in ids:
        (ctx / f"{i}.json").write_text("{}")
    return ctx


def _cells(tmp_path):
    return [json.loads(l) for l in (tmp_path / "runs" / "cells.jsonl").read_text().splitlines()]


def test_a_dev_sweep_runs_exactly_the_ten_dev_papers(tmp_path):
    others = [f"PMC{9_000_000 + i}" for i in range(87)]
    ctx = _fake_corpus(tmp_path, EXPECTED + others)
    r = _run(tmp_path, ctx, "--split", "dev")
    assert r.returncode == 0, r.stderr
    cells = _cells(tmp_path)
    assert sorted({c["paper_id"] for c in cells}) == EXPECTED
    assert len(cells) == 10 * 4                     # n = 4, 16, 64, 128 for one topology


def test_dev_is_the_default_split_from_the_shared_config(tmp_path):
    ctx = _fake_corpus(tmp_path, EXPECTED + [f"PMC{9_000_000 + i}" for i in range(87)])
    r = _run(tmp_path, ctx)
    assert r.returncode == 0 and "split=dev" in r.stdout


def test_a_dev_sweep_refuses_when_a_dev_paper_is_missing(tmp_path):
    ctx = _fake_corpus(tmp_path, EXPECTED[1:] + [f"PMC{9_000_000 + i}" for i in range(88)])
    r = _run(tmp_path, ctx, "--split", "dev")
    assert r.returncode != 0 and EXPECTED[0] in (r.stdout + r.stderr)


def test_a_final_sweep_runs_all_97(tmp_path):
    ctx = _fake_corpus(tmp_path, EXPECTED + [f"PMC{9_000_000 + i}" for i in range(87)])
    r = _run(tmp_path, ctx, "--split", "final")
    assert r.returncode == 0, r.stderr
    assert len({c["paper_id"] for c in _cells(tmp_path)}) == 97


def test_limit_is_labelled_as_a_smoke_test(tmp_path):
    ctx = _fake_corpus(tmp_path, EXPECTED + [f"PMC{9_000_000 + i}" for i in range(87)])
    r = _run(tmp_path, ctx, "--split", "dev", "--limit", "1")
    assert r.returncode == 0 and "smoke test" in r.stderr
    assert len({c["paper_id"] for c in _cells(tmp_path)}) == 1


def test_n1_row_appears_once_for_the_dev_papers(tmp_path):
    ctx = _fake_corpus(tmp_path, EXPECTED + [f"PMC{9_000_000 + i}" for i in range(87)])
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_cell_list.py"),
                        "--runs-root", str(tmp_path / "runs"), "--context-dir", str(ctx),
                        "--topologies", "chain,independent", "--with-n1", "--split", "dev"],
                       capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert r.returncode == 0, r.stderr
    cells = _cells(tmp_path)
    n1 = [c for c in cells if c["n_agents"] == 1]
    assert len(n1) == 10 and all(c["topology"] == "independent" for c in n1)
    assert len(cells) == 10 + 10 * 4 * 2            # n=1 once, then chain and independent
