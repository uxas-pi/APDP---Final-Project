"""scripts/check_environment.py: every way a job's setup can drift from the
team's is refused before any GPU time is spent."""

from __future__ import annotations

import importlib.metadata as md
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def ce():
    spec = importlib.util.spec_from_file_location("ce_under_test", ROOT / "scripts" / "check_environment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------- python

def test_python_3_13_passes_and_others_fail():
    m = ce()
    assert m.check_python((3, 13, 5)) == []
    assert m.check_python((3, 12, 9)) and m.check_python((3, 14, 0))


# ----------------------------------------------------------------- packages

LOCK = """# a pip freeze
torch==2.10.0
vllm==0.19.1
PyYAML==6.0.4
mylib @ file:///tmp/mylib
-e git+https://example/x#egg=x
"""


def installed(**versions):
    norm = {k.replace("_", "-").lower(): v for k, v in versions.items()}

    def version_of(name):
        if name not in norm:
            raise md.PackageNotFoundError(name)
        return norm[name]
    return version_of


def test_lock_parsing_normalises_names_and_skips_noise():
    assert ce().parse_lock(LOCK) == {"torch": "2.10.0", "vllm": "0.19.1", "pyyaml": "6.0.4", "mylib": None}


def test_matching_packages_pass():
    v = installed(torch="2.10.0", vllm="0.19.1", pyyaml="6.0.4", mylib="0.1")
    assert ce().check_packages(LOCK, v) == []


def test_a_different_version_is_refused():
    v = installed(torch="2.14.0", vllm="0.19.1", pyyaml="6.0.4", mylib="0.1")
    problems = ce().check_packages(LOCK, v)
    assert len(problems) == 1 and "torch 2.14.0 installed" in problems[0]


def test_a_missing_package_is_refused():
    v = installed(torch="2.10.0", pyyaml="6.0.4", mylib="0.1")
    assert any("vllm is in requirements.lock but not installed" in p for p in ce().check_packages(LOCK, v))


def test_no_lock_file_is_refused():
    assert "requirements.lock not found" in ce().check_packages(None)[0]


# ------------------------------------------------------------------- weights

def test_pins_are_read_from_the_provisioning_template():
    pins = ce().read_pins(ROOT / "scripts" / "provision_cluster.sh")
    assert pins["agent"] == ("Mistral-Small-3.2-24B-Instruct-2506", "95a6d26c4bfb886c58daf9d3f7332c857cb27b43")
    assert pins["judge"] == ("gemma-3-27b-it", "005ad3404e59d6023443cb575daa05336842228a")


def _model(tmp_path, role, revision, files):
    pins = ce().read_pins(ROOT / "scripts" / "provision_cluster.sh")
    folder = tmp_path / pins[role][0]
    folder.mkdir(parents=True)
    if revision:
        (folder / ".pinned_revision").write_text(revision + "\n")
    for f in files:
        (folder / f).write_text("x")
    return pins


def test_the_pinned_agent_weights_pass(tmp_path):
    pins = _model(tmp_path, "agent", "95a6d26c4bfb886c58daf9d3f7332c857cb27b43",
                  ["consolidated.safetensors", "params.json", "tekken.json"])
    assert ce().check_model(tmp_path, "agent", pins) == []


def test_other_weights_are_refused(tmp_path):
    pins = _model(tmp_path, "agent", "0" * 40, ["consolidated.safetensors", "params.json", "tekken.json"])
    assert "revision" in ce().check_model(tmp_path, "agent", pins)[0]


def test_unrecorded_revision_and_missing_files_are_refused(tmp_path):
    pins = _model(tmp_path, "judge", None, ["config.json"])
    problems = ce().check_model(tmp_path, "judge", pins)
    assert any("unknown" in p for p in problems) and any("tokenizer.json" in p for p in problems)


def test_a_missing_model_folder_is_refused(tmp_path):
    pins = ce().read_pins(ROOT / "scripts" / "provision_cluster.sh")
    assert "not found" in ce().check_model(tmp_path, "agent", pins)[0]


# ----------------------------------------------------------------------- GPU

SMI = "| NVIDIA-SMI 570.86.15    Driver Version: 570.86.15    CUDA Version: 12.8     |"


def test_cuda_version_is_read_from_nvidia_smi():
    assert ce().parse_cuda_version(SMI) == (12, 8)
    assert ce().parse_cuda_version("no header") is None


def test_an_h200_with_cuda_12_8_passes():
    assert ce().check_gpu(SMI, ["NVIDIA H200"], False) == []


def test_an_old_driver_is_refused():
    old = SMI.replace("12.8", "12.4")
    assert "need 12.8 or newer" in ce().check_gpu(old, ["NVIDIA H200"], False)[0]


def test_another_gpu_is_refused_unless_allowed_knowingly():
    assert "expected H200" in ce().check_gpu(SMI, ["NVIDIA A100-SXM4-80GB"], False)[0]
    assert ce().check_gpu(SMI, ["NVIDIA A100-SXM4-80GB"], True) == []


def test_no_nvidia_smi_means_not_on_a_gpu_node():
    assert "GPU node" in ce().check_gpu(None, [], False)[0]


def test_torch_must_be_the_cuda_12_8_build_and_see_the_gpu():
    m = ce()
    assert m.check_torch("12.8", True) == []
    assert m.check_torch("13.0", True) and m.check_torch("12.8", False)


# ------------------------------------------------------------------- context

def test_context_needs_97_files_and_the_team_digest(tmp_path):
    m = ce()
    for i in range(97):
        (tmp_path / f"PMC{i}.json").write_text("{}")
    assert m.check_context(tmp_path, lambda d: m.EXPECTED_DATASET_SHA256) == ([], m.EXPECTED_DATASET_SHA256)
    problems, _ = m.check_context(tmp_path, lambda d: "f" * 64)
    assert "differs from the team's" in problems[0]
    (tmp_path / "PMC0.json").unlink()
    assert "96 context files" in m.check_context(tmp_path, lambda d: "x")[0][0]


@pytest.mark.skipif(len(list((ROOT / "dataset" / "context").glob("*.json"))) != 97,
                    reason="needs the 97 context files")
def test_the_expected_digest_is_this_machines_real_corpus():
    import sys
    sys.path.insert(0, str(ROOT))
    from metrics.manifest import dataset_sha256
    assert dataset_sha256(ROOT / "dataset" / "context") == ce().EXPECTED_DATASET_SHA256


# -------------------------------------------------------------- job scripts

@pytest.mark.parametrize("name,role", [("sweep.sbatch", "agent"), ("judge.sbatch", "judge")])
def test_both_jobs_run_the_check_before_starting_vllm(name, role):
    text = (ROOT / "scripts" / "slurm" / name).read_text(encoding="utf-8")
    check = text.index(f"check_environment.py --role {role}")
    assert check < text.index("vllm serve")
    assert "exit 1" in text[check:text.index("vllm serve")]
