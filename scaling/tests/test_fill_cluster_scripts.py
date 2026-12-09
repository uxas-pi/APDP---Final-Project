"""The cluster script templates and scripts/fill_cluster_scripts.py.

Templates stay in git with <PLACEHOLDERS>; each of us writes filled copies to
the gitignored scripts/filled/ from our own config/owner.yaml. These tests pin
what goes in, what is refused, and that vLLM is started with flags that exist.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re
import shutil
import subprocess

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEMPLATE_DIR = ROOT / "scripts"


def filler():
    spec = importlib.util.spec_from_file_location("fill_under_test", ROOT / "scripts" / "fill_cluster_scripts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OWNER = {
    "owner": "uzayr", "topology": "chain", "extra_rows": ["independent"],
    "cluster": {"user": "someone", "login_host": "login.example.edu",
                "scratch": "/scratch/someone/glp1r", "home_root": "~/glp1r-scaling",
                "partition": "gpu", "account": "cs0000.000000",
                "python_module": "python/3.13.5", "cuda_module": "cuda/13.2.0",
                "gpu_type": "h200", "gpu_memory_gb": 141,
                "max_array_tasks": 8, "max_running_tasks": 4},
}


def configs(tmp_path, owner=None, agent="mistral-small-3.2-24b-instruct", judge="gemma-3-27b-it"):
    exp = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text(encoding="utf-8"))
    exp["model"]["name"] = agent
    exp["scoring"]["judge"]["model"] = judge
    o, e = tmp_path / "owner.yaml", tmp_path / "experiment.yaml"
    o.write_text(yaml.safe_dump(owner or OWNER), encoding="utf-8")
    e.write_text(yaml.safe_dump(exp), encoding="utf-8")
    return o, e


def run(tmp_path, **kw):
    o, e = configs(tmp_path, **kw)
    out = tmp_path / "filled"
    code = filler().main(["--owner", str(o), "--experiment", str(e), "--out-dir", str(out)])
    return code, out


# ------------------------------------------------------------- templates

ALLOWED = {"ARRAY", "GRES", "PARTITION", "ACCOUNT", "SCRATCH", "HOME_ROOT", "EXPERIMENT_ID",
           "TOPOLOGY", "PYTHON_MODULE", "CUDA_MODULE", "AGENT_SERVED_NAME", "JUDGE_SERVED_NAME"}


@pytest.mark.parametrize("name", ["sweep.sbatch", "judge.sbatch", "provision_cluster.sh"])
def test_templates_use_only_placeholders_the_filler_knows(name):
    text = filler().TEMPLATES[name].read_text(encoding="utf-8")
    assert set(re.findall(r"<([A-Z_]+)>", text)) <= ALLOWED


@pytest.mark.parametrize("name", ["sweep.sbatch", "judge.sbatch"])
def test_vllm_is_not_given_the_flag_that_vllm_0_34_removed(name):
    text = filler().TEMPLATES[name].read_text(encoding="utf-8")
    serve = text[text.index("vllm serve"):text.index("VLLM_PID=")]
    assert "--disable-log-requests" not in serve
    assert "--served-model-name" in serve


def test_the_agent_is_served_in_mistral_format():
    text = filler().TEMPLATES["sweep.sbatch"].read_text(encoding="utf-8")
    for flag in ("--tokenizer-mode mistral", "--config-format mistral", "--load-format mistral"):
        assert flag in text


def test_provisioning_pins_revisions_and_fetches_only_the_mistral_format_files():
    text = filler().TEMPLATES["provision_cluster.sh"].read_text(encoding="utf-8")
    assert 'AGENT_REVISION="95a6d26c4bfb886c58daf9d3f7332c857cb27b43"' in text
    assert 'JUDGE_REVISION="005ad3404e59d6023443cb575daa05336842228a"' in text
    files = re.search(r"AGENT_FILES=\((.*?)\)", text, re.S).group(1).split()
    assert "consolidated.safetensors" in files and "tekken.json" in files and "params.json" in files
    assert not any(f.startswith("model-0") for f in files)    # not the duplicate HF shards


def test_provisioning_writes_and_reuses_a_lock_file():
    text = filler().TEMPLATES["provision_cluster.sh"].read_text(encoding="utf-8")
    assert "pip freeze --exclude-editable > \"$HOME_ROOT/requirements.lock\"" in text
    assert "pip install -r \"$HOME_ROOT/requirements.lock\"" in text


# ------------------------------------------------------------- filling

def test_all_three_are_filled_with_no_placeholders_left(tmp_path):
    code, out = run(tmp_path)
    assert code == 0
    for name in ("sweep.sbatch", "judge.sbatch", "provision_cluster.sh"):
        text = (out / name).read_text(encoding="utf-8")
        assert not re.search(r"<[A-Z_]+>", text), name


def test_owner_values_land_where_slurm_and_bash_read_them(tmp_path):
    _, out = run(tmp_path)
    sweep = (out / "sweep.sbatch").read_text(encoding="utf-8")
    assert "#SBATCH --array=0-7%4\n" in sweep
    assert "#SBATCH --gres=gpu:h200:1\n" in sweep
    assert "#SBATCH --partition=gpu\n" in sweep
    assert "#SBATCH --account=cs0000.000000\n" in sweep
    assert 'SCRATCH_ROOT="/scratch/someone/glp1r"' in sweep
    assert 'HOME_ROOT="$HOME/glp1r-scaling"' in sweep           # expanded on the cluster
    assert 'module load "python/3.13.5" "cuda/13.2.0"' in sweep
    assert 'AGENT_SERVED_NAME="mistral-small-3.2-24b-instruct"' in sweep
    assert 'TOPOLOGY="chain+independent"' in sweep
    assert 'JUDGE_SERVED_NAME="gemma-3-27b-it"' in (out / "judge.sbatch").read_text(encoding="utf-8")


def test_only_the_placeholders_change(tmp_path):
    """Every line without a placeholder is copied through unchanged."""
    _, out = run(tmp_path)
    for name, path in filler().TEMPLATES.items():
        template = path.read_text(encoding="utf-8").splitlines()
        filled = (out / name).read_text(encoding="utf-8").splitlines()
        assert [l for l in template if "<" not in l or not re.search(r"<[A-Z_]+>", l)] == \
               [l for l, t in zip(filled, template) if not re.search(r"<[A-Z_]+>", t)]


def test_without_model_names_the_jobs_are_not_written_but_provisioning_is(tmp_path):
    code, out = run(tmp_path, agent=None, judge=None)
    assert code == 1
    assert (out / "provision_cluster.sh").exists()
    assert not (out / "sweep.sbatch").exists() and not (out / "judge.sbatch").exists()


def test_a_stale_job_script_is_removed_when_it_can_no_longer_be_filled(tmp_path):
    run(tmp_path)
    code, out = run(tmp_path, agent=None)
    assert not (out / "sweep.sbatch").exists()


def test_a_path_is_refused_as_a_model_name(tmp_path):
    code, out = run(tmp_path, agent="/scratch/someone/glp1r/models/Mistral")
    assert code == 1 and not (out / "sweep.sbatch").exists()


def test_no_account_drops_the_account_line(tmp_path):
    owner = yaml.safe_load(yaml.safe_dump(OWNER))
    del owner["cluster"]["account"]
    _, out = run(tmp_path, owner=owner)
    assert "--account" not in (out / "sweep.sbatch").read_text(encoding="utf-8")


def test_no_gpu_type_asks_for_any_gpu(tmp_path):
    owner = yaml.safe_load(yaml.safe_dump(OWNER))
    del owner["cluster"]["gpu_type"]
    _, out = run(tmp_path, owner=owner)
    assert "#SBATCH --gres=gpu:1\n" in (out / "sweep.sbatch").read_text(encoding="utf-8")


def test_running_limit_equal_to_the_array_size_needs_no_throttle(tmp_path):
    owner = yaml.safe_load(yaml.safe_dump(OWNER))
    owner["cluster"]["max_running_tasks"] = 8
    _, out = run(tmp_path, owner=owner)
    assert "#SBATCH --array=0-7\n" in (out / "sweep.sbatch").read_text(encoding="utf-8")


@pytest.mark.parametrize("key,bad", [
    ("scratch", "<SCRATCH>/glp1r"), ("partition", "<PARTITION>"), ("scratch", "/scratch/my dir"),
    ("account", "x$(rm -rf ~)"), ("python_module", 'python"3'), ("gpu_type", "<GPU_TYPE>"),
])
def test_unfilled_or_unsafe_owner_values_are_refused(tmp_path, key, bad):
    owner = yaml.safe_load(yaml.safe_dump(OWNER))
    owner["cluster"][key] = bad
    code, out = run(tmp_path, owner=owner)
    assert code == 1 and not out.exists()


def test_check_mode_spots_a_stale_copy(tmp_path):
    o, e = configs(tmp_path)
    out = tmp_path / "filled"
    f = filler()
    f.main(["--owner", str(o), "--experiment", str(e), "--out-dir", str(out)])
    assert f.stale(o, e, out) == []
    (out / "sweep.sbatch").write_text("edited by hand\n", encoding="utf-8")
    assert any("sweep.sbatch: stale" in p for p in f.stale(o, e, out))


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_every_filled_script_is_valid_bash(tmp_path):
    _, out = run(tmp_path)
    for p in out.iterdir():
        r = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
        assert r.returncode == 0, f"{p.name}: {r.stderr}"


def test_filled_copies_are_gitignored():
    assert "scripts/filled/" in (ROOT / ".gitignore").read_text(encoding="utf-8").split()
