"""Setup pieces for teammates who work only in the cluster's web terminal
(Open OnDemand): the context build job, the dependency-free dataset digest,
and provisioning that skips the judge model for everyone who does not judge."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import re
import subprocess
import sys

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
REAL_CONTEXT = ROOT / "dataset" / "context"


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------- dataset digest

def test_the_digest_matches_metrics_manifest_on_a_small_corpus_with_crlf(tmp_path):
    from metrics.manifest import dataset_sha256 as manifest_digest
    (tmp_path / "PMC1.json").write_bytes(b'{"a": 1}\r\n')
    (tmp_path / "PMC2.json").write_bytes(b'{"b": 2}\n')
    assert load("dd", "scripts/dataset_digest.py").dataset_sha256(tmp_path) == manifest_digest(tmp_path)


@pytest.mark.skipif(len(list(REAL_CONTEXT.glob("*.json"))) != 97, reason="needs the 97 context files")
def test_the_digest_of_the_real_corpus_is_the_teams():
    dd = load("dd", "scripts/dataset_digest.py")
    assert dd.dataset_sha256(REAL_CONTEXT) == dd.TEAM_DATASET_SHA256
    assert dd.main([str(REAL_CONTEXT), "--expect"]) == 0


def test_the_team_digest_is_written_once():
    """check_environment.py and dataset_digest.py must expect the same value."""
    dd = load("dd", "scripts/dataset_digest.py")
    ce = load("ce", "scripts/check_environment.py")
    assert dd.TEAM_DATASET_SHA256 == ce.EXPECTED_DATASET_SHA256


def test_a_different_corpus_fails_the_expect_check(tmp_path):
    (tmp_path / "PMC1.json").write_text("{}")
    assert load("dd", "scripts/dataset_digest.py").main([str(tmp_path), "--expect"]) == 1


# ------------------------------------------------------- context build job

TEMPLATE = (ROOT / "scripts" / "slurm" / "build_context.sbatch").read_text(encoding="utf-8")


def test_the_context_job_keeps_the_proxy_by_never_purging_modules():
    code = "\n".join(l for l in TEMPLATE.splitlines() if not l.lstrip().startswith("#"))
    assert "module purge" not in code and 'module load "<PYTHON_MODULE>"' in code


def test_the_context_job_uses_the_libraries_the_team_corpus_was_built_with():
    assert 'pip install --quiet "requests==2.32.5" "lxml==5.3.0"' in TEMPLATE


def test_the_context_job_verifies_and_refuses_anything_but_the_team_corpus():
    assert "build_dataset --verify" in TEMPLATE and 'grep -q "VERIFY: OK"' in TEMPLATE
    assert '[ "$N" -eq 97 ]' in TEMPLATE
    assert "scripts/dataset_digest.py" in TEMPLATE and "--expect" in TEMPLATE


def test_the_context_job_copies_only_context_never_the_answer_key():
    code = "\n".join(l for l in TEMPLATE.splitlines() if not l.lstrip().startswith("#"))
    copies = [l for l in code.splitlines() if re.match(r"\s*(cp|rsync|mv)\b", l)]
    assert copies and all("dataset/context" in l for l in copies)
    assert "answers" not in code and "keys" not in code


def test_the_context_job_runs_on_a_cpu_partition_without_a_gpu():
    assert "#SBATCH --partition=<CPU_PARTITION>" in TEMPLATE and "--gres" not in TEMPLATE


# ------------------------------------------------- provisioning: the judge

def _judge_block() -> str:
    text = (ROOT / "scripts" / "provision_cluster.sh").read_text(encoding="utf-8")
    a = text.index("# ---------------------------------------------------------------- 4. judge")
    b = text.index("# ---------------------------------------------------------------- summary")
    return text[a:b]


def _run_judge_block(tmp_path, download, logged_in):
    from tests.test_sweep_startup import _BASH_OK
    if not _BASH_OK:
        pytest.skip("bash cannot run here")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    calls = tmp_path / "calls.txt"
    (bin_ / "hf").write_text(f'#!/bin/bash\necho "hf $*" >> "{calls}"\n'
                             f'[ "$1 $2" = "auth whoami" ] && exit {0 if logged_in else 1}\nexit 0\n')
    (bin_ / "hf").chmod(0o755)
    hf_home = tmp_path / "hf"
    hf_home.mkdir()
    judge_dir = tmp_path / "gemma"
    judge_dir.mkdir()
    script = (f'set -euo pipefail\nDOWNLOAD_JUDGE="{download}"\nHF_HOME="{hf_home}"\n'
              f'JUDGE_REPO=google/gemma-3-27b-it\nJUDGE_REVISION={"0" * 40}\nJUDGE_DIR="{judge_dir}"\n'
              f'SCRATCH_ROOT=/s\nPYTHON_MODULE=python/3.13.5\n' + _judge_block() + "echo BLOCK_DONE\n")
    env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
    env["PATH"] = f"{bin_}:{env['PATH']}"
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)
    return r, (calls.read_text() if calls.exists() else "")


def test_not_judging_skips_the_judge_model_and_needs_no_login(tmp_path):
    r, calls = _run_judge_block(tmp_path, "no", logged_in=False)
    assert r.returncode == 0 and "BLOCK_DONE" in r.stdout and "skipped" in r.stdout
    assert calls == ""                                   # hf never called


def test_judging_without_a_login_stops_with_instructions(tmp_path):
    r, _ = _run_judge_block(tmp_path, "yes", logged_in=False)
    assert r.returncode == 1 and "STOP: not logged in" in r.stdout and "module load python/3.13.5" in r.stdout


def test_judging_when_logged_in_downloads_the_pinned_revision(tmp_path):
    r, calls = _run_judge_block(tmp_path, "yes", logged_in=True)
    assert r.returncode == 0, r.stderr
    assert f"hf download google/gemma-3-27b-it --revision {'0' * 40}" in calls


# ------------------------------------------------------------------ filler

def _fill(tmp_path, **owner_extra):
    owner = yaml.safe_load((ROOT / "config" / "owner.example.yaml").read_text(encoding="utf-8"))
    owner["cluster"].update(scratch="/scratch/x/glp1r", partition="gpu", account="acct",
                            python_module="python/3.13.5", cuda_module="cuda/12.8.0",
                            gpu_type="h200", cpu_partition="short", user="x", login_host="h")
    owner.update(owner_extra)
    (tmp_path / "owner.yaml").write_text(yaml.safe_dump(owner))
    f = load("fill", "scripts/fill_cluster_scripts.py")
    code = f.main(["--owner", str(tmp_path / "owner.yaml"), "--out-dir", str(tmp_path / "out")])
    return code, tmp_path / "out"


@pytest.mark.parametrize("value,expected", [(True, "yes"), (False, "no")])
def test_runs_judge_decides_whether_provisioning_downloads_the_judge(tmp_path, value, expected):
    code, out = _fill(tmp_path, runs_judge=value)
    assert code == 0
    assert f'DOWNLOAD_JUDGE="{expected}"' in (out / "provision_cluster.sh").read_text()


def test_the_example_owner_file_does_not_judge(tmp_path):
    code, out = _fill(tmp_path)
    assert 'DOWNLOAD_JUDGE="no"' in (out / "provision_cluster.sh").read_text()


def test_a_non_boolean_runs_judge_is_refused(tmp_path):
    code, out = _fill(tmp_path, runs_judge="yes please")
    assert code == 1 and not out.exists()


def test_the_context_job_is_filled_for_everyone(tmp_path):
    code, out = _fill(tmp_path)
    job = (out / "build_context.sbatch").read_text()
    assert not re.search(r"<[A-Z_]+>", job)
    assert "#SBATCH --partition=short" in job and 'SCRATCH_ROOT="/scratch/x/glp1r"' in job
