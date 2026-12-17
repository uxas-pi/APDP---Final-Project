"""The sweep actually starts (fix 6).

Before: sweep.sbatch passed --owner-config, which run_sweep.py rejected, so
every array task exited on its first real line. It passed no --cache-dir (the
LLM cache was off) and no --context-dir, whose default pointed at the wrong
folder for the cluster layout and failed only at manifest time, after the
cell's inference had been paid for. And --context-dir did not change which
files the agents read, so the hash and the data could disagree.

These tests run the command line exactly as sweep.sbatch writes it.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

from agents import loader
from agents.loader import ContextLoadError, set_context_dir
from tests.mocks import mock_context_record

ROOT = pathlib.Path(__file__).resolve().parent.parent
SBATCH = (ROOT / "scripts" / "slurm" / "sweep.sbatch").read_text(encoding="utf-8")
REAL_CONTEXT = ROOT / "dataset" / "context"


def script_module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "scripts"))
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def restore_loader(monkeypatch):
    monkeypatch.setattr(loader, "CONTEXT_DIR", loader.CONTEXT_DIR)


def _bash_can_see_this_filesystem() -> tuple[bool, str]:
    """The sbatch tests run real bash against real temp folders. On Windows a
    bare `bash` is usually the WSL launcher: with no distro it fails, and with
    one it cannot see C:\\ paths. Either way those tests would fail and, since
    preflight runs the whole suite, so would preflight. Git Bash, Mac, Linux
    and the cluster all pass this probe."""
    import tempfile
    bash = shutil.which("bash")
    if bash is None:
        return False, "no bash on PATH"
    with tempfile.TemporaryDirectory() as d:
        try:
            r = subprocess.run([bash, "-c", 'test -d "$1" && echo ok', "_", d],
                               capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired) as e:
            return False, f"bash did not run: {e}"
    if r.stdout.strip() != "ok":
        return False, (f"{bash} cannot see local temp folders (on Windows this is "
                       f"usually the WSL launcher; run the tests from Git Bash)")
    return True, ""


_BASH_OK, _BASH_WHY = _bash_can_see_this_filesystem()
needs_bash = pytest.mark.skipif(not _BASH_OK, reason=_BASH_WHY or "bash unavailable")


# ------------------------------------------------ the sbatch command line

def sbatch_run_sweep_command() -> str:
    lines = SBATCH.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("python scripts/run_sweep.py"))
    cmd = []
    for line in lines[start:]:
        cmd.append(line.rstrip().rstrip("\\"))
        if not line.rstrip().endswith("\\"):
            break
    return " ".join(cmd)


def test_sbatch_passes_the_flags_the_sweep_needs():
    cmd = sbatch_run_sweep_command()
    for flag in ("--owner-config", "--context-dir", "--cache-dir", "--cells", "--runs-root",
                 "--shard-index", "--shard-count", "--base-url", "--cell-concurrency"):
        assert flag in cmd, flag


def test_every_flag_in_the_sbatch_command_is_accepted_by_run_sweep():
    help_text = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_sweep.py"), "--help"],
                               capture_output=True, text=True, cwd=ROOT).stdout
    for flag in re.findall(r"(--[a-z-]+)", sbatch_run_sweep_command()):
        assert flag in help_text, f"sweep.sbatch passes {flag}, which run_sweep.py rejects"


needs_real = pytest.mark.skipif(
    not (ROOT / "config" / "owner.yaml").exists() or len(list(REAL_CONTEXT.glob("*.json"))) != 97,
    reason="needs config/owner.yaml and the 97 context files")


@needs_real
@needs_bash
def test_the_sbatch_command_runs_end_to_end_with_the_mock_model(tmp_path):
    scratch, home = tmp_path / "scratch", tmp_path / "home"
    runs = scratch / "runs" / "scaling_v1"
    runs.mkdir(parents=True)
    (home / "dataset").mkdir(parents=True)
    shutil.copytree(REAL_CONTEXT, home / "dataset" / "context")
    cells = [{"topology": "chain", "n_agents": 4, "paper_id": "PMC_MOCK1", "repeat": 0},
             {"topology": "independent", "n_agents": 1, "paper_id": "PMC_MOCK2", "repeat": 0}]
    (runs / "cells.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cells), encoding="utf-8")

    cmd = sbatch_run_sweep_command().replace("python ", f'"{sys.executable}" ', 1) + " --mock-model"
    env = dict(os.environ, SCRATCH_ROOT=str(scratch), HOME_ROOT=str(home),
               EXPERIMENT_ID="scaling_v1", SLURM_ARRAY_TASK_ID="0", SLURM_ARRAY_TASK_COUNT="1",
               PORT="8000", CONTEXT_DIR=str(home / "dataset" / "context"),
               CELLS=str(runs / "cells.jsonl"), LLM_CACHE=str(scratch / "llm_cache"))
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, cwd=ROOT, env=env, timeout=120)
    assert r.returncode == 0, r.stdout[-500:] + r.stderr[-800:]
    manifests = list(runs.glob("*/n*/*/r0/manifest.json"))
    assert len(manifests) == 2

    from metrics.manifest import dataset_sha256
    m = json.loads(manifests[0].read_text())
    assert m["dataset_sha256"] == dataset_sha256(home / "dataset" / "context")


# ------------------------------------------- the sbatch pre-flight checks

def sbatch_input_checks() -> str:
    a = SBATCH.index("# Inputs, checked BEFORE")
    b = SBATCH.index('mkdir -p "$LLM_CACHE"')
    return SBATCH[a:b]


def run_checks(tmp_path, n_context, cells=True, owner=True, weights=True):
    home, scratch = tmp_path / "home", tmp_path / "scratch"
    ctx = home / "dataset" / "context"
    ctx.mkdir(parents=True)
    for i in range(n_context):
        (ctx / f"PMC{i}.json").write_text("{}")
    runs = scratch / "runs" / "x"
    runs.mkdir(parents=True)
    if cells:
        (runs / "cells.jsonl").write_text('{"a": 1}\n')
    if owner:
        (home / "config").mkdir()
        (home / "config" / "owner.yaml").write_text("owner: uzayr\n")
    model_dir = scratch / "models" / "agent"
    model_dir.mkdir(parents=True)
    if weights:
        (model_dir / "consolidated.safetensors").write_text("x")
    script = "set -euo pipefail\n" + sbatch_input_checks() + "\necho CHECKS_OK\n"
    env = dict(os.environ, HOME_ROOT=str(home), SCRATCH_ROOT=str(scratch), EXPERIMENT_ID="x",
               AGENT_MODEL_DIR=str(model_dir))
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, cwd=home, env=env)


@needs_bash
def test_sbatch_checks_pass_with_97_papers_a_cell_list_and_an_owner(tmp_path):
    r = run_checks(tmp_path, 97)
    assert r.returncode == 0 and "CHECKS_OK" in r.stdout, r.stdout + r.stderr


@needs_bash
@pytest.mark.parametrize("n", [0, 61, 96])
def test_sbatch_refuses_the_wrong_number_of_papers_with_a_message(tmp_path, n):
    r = run_checks(tmp_path, n)
    assert r.returncode != 0 and f"has {n} context files" in r.stdout


@needs_bash
def test_sbatch_refuses_a_missing_cell_list(tmp_path):
    r = run_checks(tmp_path, 97, cells=False)
    assert r.returncode != 0 and "build_cell_list.py" in r.stdout


@needs_bash
def test_sbatch_refuses_missing_model_weights_before_starting_vllm(tmp_path):
    r = run_checks(tmp_path, 97, weights=False)
    assert r.returncode != 0 and "agent weights not found" in r.stdout


@needs_bash
def test_sbatch_refuses_a_missing_owner_file(tmp_path):
    r = run_checks(tmp_path, 97, owner=False)
    assert r.returncode != 0 and "owner.yaml" in r.stdout


# ------------------------------------------------ one context directory

def test_every_script_defaults_to_the_loaders_own_directory():
    for name in ("run_one", "run_sweep", "build_cell_list"):
        assert pathlib.Path(script_module(name).DEFAULT_CONTEXT) == loader.CONTEXT_DIR, name


def test_context_dir_now_changes_which_files_are_loaded(tmp_path, restore_loader):
    other = tmp_path / "elsewhere" / "context"
    other.mkdir(parents=True)
    rec = mock_context_record("PMC77")
    rec["stated_objective"] = "only in the other directory"
    (other / "PMC77.json").write_text(json.dumps(rec), encoding="utf-8")
    ctx = script_module("run_one").load_context("PMC77", other, mock=False)
    assert ctx.stated_objective == "only in the other directory"
    assert loader.CONTEXT_DIR == other.resolve()


@pytest.mark.parametrize("name", ["answers", "keys"])
def test_the_loader_refuses_directories_named_like_the_answer_side(tmp_path, restore_loader, name):
    d = tmp_path / "dataset" / name
    d.mkdir(parents=True)
    with pytest.raises(ContextLoadError):
        set_context_dir(d)


def test_the_loader_refuses_a_missing_directory(tmp_path, restore_loader):
    with pytest.raises(ContextLoadError):
        set_context_dir(tmp_path / "nope")


def test_answer_files_are_refused_even_under_another_name(tmp_path, restore_loader):
    """Pointed at a renamed copy of the answer side, the allowlist's file-shape
    check still refuses every file."""
    d = tmp_path / "renamed"
    d.mkdir()
    (d / "PMC1.json").write_text(json.dumps({"paper_id": "PMC1", "slots": {}, "source_sections": {}}))
    set_context_dir(d)
    with pytest.raises(ContextLoadError):
        loader.load_context("PMC1")


# ---------------------------------------------- run_sweep and the cell list

@needs_real
def test_run_sweep_creates_a_missing_runs_folder(tmp_path):
    cells = tmp_path / "cells.jsonl"
    cells.write_text(json.dumps({"topology": "independent", "n_agents": 1,
                                 "paper_id": "PMC_MOCK", "repeat": 0}) + "\n")
    runs = tmp_path / "does" / "not" / "exist"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_sweep.py"), "--cells", str(cells),
                        "--runs-root", str(runs), "--mock-model", "--context-dir", str(REAL_CONTEXT)],
                       capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert r.returncode == 0, r.stderr[-800:]
    assert len(list(runs.glob("*/n1/*/r0/manifest.json"))) == 1


def test_run_sweep_refuses_a_missing_owner_file_before_any_work(tmp_path):
    cells = tmp_path / "cells.jsonl"
    cells.write_text("")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_sweep.py"), "--cells", str(cells),
                        "--runs-root", str(tmp_path / "runs"), "--mock-model",
                        "--owner-config", str(tmp_path / "missing.yaml")],
                       capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert r.returncode != 0 and "owner-config" in r.stderr


def test_build_cell_list_refuses_a_final_sweep_on_an_incomplete_corpus(tmp_path):
    """A final sweep over 61 papers would not match the others' cell lists or
    dataset_sha256, so it is refused outright (it used to be a warning)."""
    ctx = tmp_path / "context"
    ctx.mkdir()
    for i in range(61):
        (ctx / f"PMC{i}.json").write_text("{}")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_cell_list.py"),
                        "--runs-root", str(tmp_path / "runs"), "--context-dir", str(ctx),
                        "--topologies", "chain", "--split", "final"],
                       capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert r.returncode != 0 and "61 context files" in (r.stdout + r.stderr)
