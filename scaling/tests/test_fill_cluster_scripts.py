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
                "python_module": "python/3.13.5", "cuda_module": "cuda/12.8.0",
                "cpu_partition": "short",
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

ALLOWED = {"ARRAY", "GRES", "PARTITION", "CPU_PARTITION", "ACCOUNT", "SCRATCH", "HOME_ROOT", "EXPERIMENT_ID",
           "TOPOLOGY", "PYTHON_MODULE", "CUDA_MODULE", "AGENT_SERVED_NAME", "JUDGE_SERVED_NAME",
           "DOWNLOAD_JUDGE"}


@pytest.mark.parametrize("name", ["sweep.sbatch", "judge.sbatch", "provision.sbatch", "provision_cluster.sh",
                                  "build_context.sbatch"])
def test_templates_use_only_placeholders_the_filler_knows(name):
    text = filler().TEMPLATES[name].read_text(encoding="utf-8")
    assert set(re.findall(r"<([A-Z_]+)>", text)) <= ALLOWED


@pytest.mark.parametrize("name", ["sweep.sbatch", "judge.sbatch"])
def test_vllm_is_not_given_the_flag_our_pinned_vllm_does_not_have(name):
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

def test_all_four_are_filled_with_no_placeholders_left(tmp_path):
    code, out = run(tmp_path)
    assert code == 0
    for name in ("sweep.sbatch", "judge.sbatch", "provision.sbatch", "provision_cluster.sh"):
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
    assert 'module load "python/3.13.5" "cuda/12.8.0"' in sweep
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
    assert (out / "provision_cluster.sh").exists() and (out / "provision.sbatch").exists()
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


# ------------------------------------------------- provisioning, compute node

def test_provisioning_is_a_batch_job_on_the_cpu_partition_without_a_gpu(tmp_path):
    """Explorer's login nodes forbid heavy work; provisioning installs ~170
    packages and downloads ~100 GB, so it runs as a job on a CPU node."""
    _, out = run(tmp_path)
    job = (out / "provision.sbatch").read_text(encoding="utf-8")
    assert "#SBATCH --partition=short\n" in job
    assert "--gres" not in job
    assert "bash scripts/filled/provision_cluster.sh" in job
    assert 'HOME_ROOT="$HOME/glp1r-scaling"' in job


def test_a_missing_cpu_partition_is_refused(tmp_path):
    owner = yaml.safe_load(yaml.safe_dump(OWNER))
    del owner["cluster"]["cpu_partition"]
    code, out = run(tmp_path, owner=owner)
    assert code == 1 and not out.exists()


def test_requirements_pin_a_cuda_12_8_stack():
    """The H200 nodes' driver (570.86) supports CUDA 12.8, not 13. vllm 0.19.1
    is the newest release whose PyPI build (torch 2.10.0) is CUDA 12.8."""
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert re.search(r"^vllm==0\.19\.1$", req, re.M)
    assert re.search(r"^torch==2\.10\.0$", req, re.M)


# ------------------------------------------- provisioning: interrupted installs

def _venv_block() -> str:
    text = filler().TEMPLATES["provision_cluster.sh"].read_text(encoding="utf-8")
    a = text.index("# ---------------------------------------------------------------- 1. venv")
    b = text.index('source "$VENV/bin/activate"\n\n# ---------------------------------------------------------------- 2. imports')
    return text[a:b]


FAKE_PYTHON = r'''#!/bin/bash
# stands in for the module's python: only `python -m venv DIR` and --version
if [ "$1" = "--version" ]; then echo "Python 3.13.5"; exit 0; fi
if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then
    mkdir -p "$3/bin"
    printf 'deactivate() { :; }\n' > "$3/bin/activate"
    printf '#!/bin/bash\nexit 0\n' > "$3/bin/python"; chmod +x "$3/bin/python"
    exit 0
fi
exit 1
'''
FAKE_PIP = r'''#!/bin/bash
echo "pip $*" >> "$CALLS"
if [ "$1" = "install" ] && [ "$2" = "-r" ] && [ -n "${FAIL_INSTALL:-}" ]; then exit 1; fi
if [ "$1" = "freeze" ]; then echo "vllm==0.19.1"; fi
exit 0
'''


def _run_venv_block(tmp_path, *, venv=None, marker=False, venv_python_ok=True, fail_install=False):
    from tests.test_sweep_startup import _BASH_OK
    if not _BASH_OK:
        pytest.skip("bash cannot run here")
    scratch, home, bin_ = tmp_path / "scratch", tmp_path / "home", tmp_path / "bin"
    for d in (scratch, home, bin_):
        d.mkdir(parents=True, exist_ok=True)
    (home / "requirements.txt").write_text("vllm==0.19.1\n")
    for name, body in (("python", FAKE_PYTHON), ("pip", FAKE_PIP)):
        (bin_ / name).write_text(body)
        (bin_ / name).chmod(0o755)
    v = scratch / "venv"
    if venv:
        (v / "bin").mkdir(parents=True)
        (v / "bin" / "activate").write_text("deactivate() { :; }\n")
        (v / "bin" / "python").write_text(f"#!/bin/bash\nexit {0 if venv_python_ok else 1}\n")
        (v / "bin" / "python").chmod(0o755)
        (v / "half_installed_package").write_text("x")
        if marker:
            (v / ".provisioned").write_text("2026-12-09T00:00:00Z\n")
    calls = tmp_path / "calls.txt"
    calls.write_text("")
    script = (f'set -euo pipefail\nSCRATCH_ROOT="{scratch}"\nHOME_ROOT="{home}"\n'
              + _venv_block() + "\necho BLOCK_DONE\n")
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", CALLS=str(calls))
    if fail_install:
        env["FAIL_INSTALL"] = "1"
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)
    return r, v, calls.read_text()


import os  # noqa: E402


def test_a_fresh_install_writes_the_marker_last(tmp_path):
    r, v, calls = _run_venv_block(tmp_path)
    assert r.returncode == 0 and "BLOCK_DONE" in r.stdout, r.stderr
    assert (v / ".provisioned").is_file()
    assert "install -r" in calls
    assert (tmp_path / "home" / "requirements.lock").read_text().strip() == "vllm==0.19.1"


def test_an_interrupted_install_leaves_no_marker(tmp_path):
    r, v, _ = _run_venv_block(tmp_path, fail_install=True)
    assert r.returncode != 0
    assert v.is_dir() and not (v / ".provisioned").exists()


def test_an_unmarked_broken_venv_is_rebuilt_not_kept(tmp_path):
    r, v, calls = _run_venv_block(tmp_path, venv=True, venv_python_ok=False)
    assert r.returncode == 0, r.stderr
    assert "INCOMPLETE venv" in r.stdout
    assert not (v / "half_installed_package").exists()       # the old one was removed
    assert (v / ".provisioned").is_file() and "install -r" in calls


def test_an_unmarked_working_venv_from_the_old_script_is_kept(tmp_path):
    """A venv built by the earlier script (no marker) that imports cleanly and
    passes pip check is kept, not thrown away and rebuilt."""
    r, v, calls = _run_venv_block(tmp_path, venv=True, venv_python_ok=True)
    assert r.returncode == 0, r.stderr
    assert (v / "half_installed_package").exists()           # untouched
    assert (v / ".provisioned").is_file() and "install" not in calls


def test_a_marked_venv_is_kept_without_reinstalling(tmp_path):
    r, v, calls = _run_venv_block(tmp_path, venv=True, marker=True, venv_python_ok=False)
    assert r.returncode == 0 and "venv complete" in r.stdout
    assert "install" not in calls


# ------------------------------------------------------- the sync to the cluster

SYNC_RULES = ["--exclude", "logs/*", "--filter", "P logs/", "--filter", "P requirements.lock"]


def test_preflight_prints_the_sync_rules_that_keep_cluster_only_files():
    src = (ROOT / "scripts" / "preflight.py").read_text(encoding="utf-8")
    for rule in ("--exclude 'logs/*'", "--filter 'P logs/'", "--filter 'P requirements.lock'",
                 "--exclude 'CLAUDE.md'", "--exclude 'dataset/'", "--exclude 'runs/'"):
        assert rule in src, rule
    assert "--exclude 'logs/'" not in src     # the old rule never created the folder


@pytest.mark.skipif(shutil.which("rsync") is None, reason="no rsync")
def test_the_sync_rules_create_logs_and_never_delete_cluster_only_files(tmp_path):
    laptop, cluster = tmp_path / "laptop", tmp_path / "cluster"
    (laptop / "logs").mkdir(parents=True)
    cluster.mkdir()
    (laptop / "a.py").write_text("code")
    (laptop / "logs" / "local.out").write_text("laptop log")

    def sync(src):
        subprocess.run(["rsync", "-a", "--delete", *SYNC_RULES, f"{src}/", f"{cluster}/"], check=True)

    sync(laptop)
    assert (cluster / "logs").is_dir()                       # SLURM needs it to exist
    assert not (cluster / "logs" / "local.out").exists()     # logs are not uploaded
    (cluster / "logs" / "provision_1.out").write_text("job log")
    (cluster / "requirements.lock").write_text("cluster lock")
    shutil.rmtree(laptop / "logs")                           # e.g. a fresh clone
    sync(laptop)
    assert (cluster / "logs" / "provision_1.out").exists()
    assert (cluster / "requirements.lock").read_text() == "cluster lock"
    (cluster / "logs" / "provision_1.out").unlink()
    sync(laptop)
    assert (cluster / "logs").is_dir()                       # even when empty
    (laptop / "requirements.lock").write_text("team lock")
    sync(laptop)
    assert (cluster / "requirements.lock").read_text() == "team lock"   # committed lock uploads


# ------------------------------------------------------------ the web proxy
# On Explorer the proxy is set by a module loaded at login, so `module purge`
# deletes it (checked 2026-12-09: the first provisioning job could not reach
# pypi.org). These run the scripts' real lines with a `module` stand-in that
# behaves the same way.

PROXY = "http://10.99.0.130:3128"
EXPLORER_MODULE = 'module() { if [ "$1" = purge ]; then unset http_proxy https_proxy ftp_proxy; fi; }\n'
CHANGED_SITE_MODULE = "module() { :; }\n"     # a site where purge leaves the proxy alone


def _bash(script, env_extra):
    from tests.test_sweep_startup import _BASH_OK
    if not _BASH_OK:
        pytest.skip("bash cannot run here")
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    env.update(env_extra)
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)


def _block(name, start, end):
    text = filler().TEMPLATES[name].read_text(encoding="utf-8")
    a = text.index(start)
    b = text.index(end, a) + len(end)
    return text[a:b]


def _provision_proxy_block():
    return _block("provision_cluster.sh", "SAVED_PROXY=", 'downloads will fail if this node needs a proxy"\nfi')


SHOW = '\necho "https_proxy=${https_proxy:-NONE} http_proxy=${http_proxy:-NONE} no_proxy=${no_proxy:-NONE}"\n'


def test_provisioning_keeps_the_proxy_across_module_purge():
    script = "set -euo pipefail\nPYTHON_MODULE=p\nCUDA_MODULE=c\n" + EXPLORER_MODULE + _provision_proxy_block() + SHOW
    r = _bash(script, {"https_proxy": PROXY, "http_proxy": PROXY, "ftp_proxy": PROXY})
    assert r.returncode == 0, r.stderr
    assert f"https_proxy={PROXY} http_proxy={PROXY}" in r.stdout
    assert "WARNING" not in r.stdout


def test_without_the_fix_module_purge_would_drop_the_proxy():
    """The failure itself, reproduced: what the first provisioning job saw."""
    script = "set -euo pipefail\n" + EXPLORER_MODULE + "module purge\nmodule load p c\n" + SHOW
    r = _bash(script, {"https_proxy": PROXY})
    assert "https_proxy=NONE" in r.stdout


def test_provisioning_with_no_proxy_at_all_warns_and_carries_on():
    script = "set -euo pipefail\nPYTHON_MODULE=p\nCUDA_MODULE=c\n" + EXPLORER_MODULE + _provision_proxy_block() + SHOW
    r = _bash(script, {})
    assert r.returncode == 0, r.stderr                 # set -e must not end the script
    assert "WARNING: no https_proxy set" in r.stdout and "https_proxy=NONE" in r.stdout


@pytest.mark.parametrize("name", ["sweep.sbatch", "judge.sbatch"])
@pytest.mark.parametrize("module_fn", [EXPLORER_MODULE, CHANGED_SITE_MODULE])
def test_inference_and_judging_jobs_never_send_localhost_through_a_proxy(tmp_path, name, module_fn):
    """Agents and the judge talk to vLLM at http://localhost; a proxy cannot see
    the node's localhost. Even if a site stopped `module purge` removing the
    proxy, these jobs must clear it."""
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "activate").write_text("")
    block = _block(name, "module purge", "export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1")
    script = f'set -euo pipefail\nSCRATCH_ROOT="{tmp_path}"\n' + module_fn + block + SHOW
    r = _bash(script, {"https_proxy": PROXY, "http_proxy": PROXY})
    assert r.returncode == 0, r.stderr
    assert "https_proxy=NONE http_proxy=NONE" in r.stdout
    assert "no_proxy=localhost,127.0.0.1" in r.stdout
