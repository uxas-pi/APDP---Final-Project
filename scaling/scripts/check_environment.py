#!/usr/bin/env python3
"""Refuse to run unless this job's environment is the team's environment.

    python scripts/check_environment.py --role agent --models-root $SCRATCH/models \
        --context-dir dataset/context --out runs/<id>/environment/<job>.json

sweep.sbatch runs it with --role agent before starting vLLM, judge.sbatch with
--role judge. It exits 1, saying what differs, unless ALL of these hold:

    python     3.13, the cluster's python/3.13.5 module
    packages   every line of requirements.lock installed at exactly that version
               (provisioning installs from the lock, so a drifted venv means it
               was built some other way)
    weights    the model folder carries the pinned revision (.pinned_revision,
               written by provisioning) and its key files
    GPU        an H200 (unless --allow-other-gpu), with a driver that supports
               CUDA 12.8 or newer, and torch built for CUDA 12.8
    context    (agent role, --context-dir) exactly the 97 papers, with the
               team's dataset_sha256

core_sha256, config_sha256 and dataset_sha256 are compared again at merge; this
catches what the merge cannot see (package versions, weights, GPU) and catches
it before any GPU time is spent. With --out it also writes a JSON record of
all of the above, kept with the run's results.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import pathlib
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parent.parent

EXPECTED_PYTHON = (3, 13)
MIN_CUDA = (12, 8)
EXPECTED_TORCH_CUDA = "12.8"
EXPECTED_GPU = "H200"
CORPUS_SIZE = 97
# The team's 97 context files (scripts/build_cell_list.py, metrics.manifest
# dataset_sha256). Changes only by team decision, with a rebuild by everyone.
EXPECTED_DATASET_SHA256 = "54f7809be451e1d09f747aab7f5c5c289410696fda3455102a9e1a1286d7c203"

# Key files each model folder must hold (what provisioning downloads).
MODEL_FILES = {
    "agent": ("consolidated.safetensors", "params.json", "tekken.json"),
    "judge": ("config.json", "tokenizer.json"),
}


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


# ------------------------------------------------------------------- checks

def check_python(version=sys.version_info) -> list[str]:
    got = tuple(version[:2])
    if got != EXPECTED_PYTHON:
        return [f"python {got[0]}.{got[1]}, expected {EXPECTED_PYTHON[0]}.{EXPECTED_PYTHON[1]} "
                f"(module load python/3.13.5 before activating the venv)"]
    return []


def parse_lock(text: str) -> dict[str, str | None]:
    """`name==version` lines of a pip freeze. `name @ url` lines map to None
    (presence only). Comments, blanks and -e lines are skipped."""
    out: dict[str, str | None] = {}
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if not line or line.startswith("-"):
            continue
        if "==" in line:
            name, ver = line.split("==", 1)
            out[_norm(name)] = ver.strip()
        elif " @ " in line:
            out[_norm(line.split(" @ ", 1)[0])] = None
    return out


def check_packages(lock_text: str | None, version_of=None) -> list[str]:
    if lock_text is None:
        return ["requirements.lock not found. Provisioning writes it on the cluster; "
                "it must be committed so everyone installs the same environment"]
    version_of = version_of or (lambda name: md.version(name))
    problems = []
    for name, want in sorted(parse_lock(lock_text).items()):
        try:
            got = version_of(name)
        except md.PackageNotFoundError:
            problems.append(f"{name} is in requirements.lock but not installed")
            continue
        if want is not None and got != want:
            problems.append(f"{name} {got} installed, requirements.lock says {want}")
    return problems


def read_pins(provision_script: pathlib.Path) -> dict[str, tuple[str, str]]:
    """role -> (model folder name, pinned revision), read from the
    provisioning template so the pins are written in one place only."""
    text = provision_script.read_text(encoding="utf-8")
    pins = {}
    for role, key in (("agent", "AGENT"), ("judge", "JUDGE")):
        rev = re.search(rf'^{key}_REVISION="([0-9a-f]{{40}})"', text, re.M)
        folder = re.search(rf'^{key}_DIR="\$SCRATCH_ROOT/models/([^"]+)"', text, re.M)
        if not rev or not folder:
            raise SystemExit(f"cannot read the {role} pin from {provision_script}")
        pins[role] = (folder.group(1), rev.group(1))
    return pins


def check_model(models_root: pathlib.Path, role: str, pins: dict) -> list[str]:
    folder_name, want = pins[role]
    folder = models_root / folder_name
    if not folder.is_dir():
        return [f"{role} model folder {folder} not found (run provisioning)"]
    problems = []
    pinned = folder / ".pinned_revision"
    got = pinned.read_text(encoding="utf-8").strip() if pinned.is_file() else None
    if got != want:
        problems.append(f"{role} model revision {got or 'unknown'} in {folder}, pinned {want}")
    for f in MODEL_FILES[role]:
        if not (folder / f).is_file():
            problems.append(f"{role} model file {f} missing in {folder}")
    return problems


def parse_cuda_version(nvidia_smi_text: str) -> tuple[int, int] | None:
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", nvidia_smi_text)
    return (int(m.group(1)), int(m.group(2))) if m else None


def check_gpu(smi_header: str | None, gpu_names: list[str], allow_other_gpu: bool) -> list[str]:
    if smi_header is None:
        return ["nvidia-smi not available: this must run on a GPU node, inside the job"]
    problems = []
    cuda = parse_cuda_version(smi_header)
    if cuda is None:
        problems.append("could not read 'CUDA Version' from nvidia-smi")
    elif cuda < MIN_CUDA:
        problems.append(f"driver supports CUDA {cuda[0]}.{cuda[1]}, need {MIN_CUDA[0]}.{MIN_CUDA[1]} or newer")
    if not gpu_names:
        problems.append("no GPU visible to this job")
    elif not allow_other_gpu and not all(EXPECTED_GPU in n for n in gpu_names):
        problems.append(f"GPU {gpu_names}, expected {EXPECTED_GPU} "
                        f"(request --gres=gpu:h200:1, or pass --allow-other-gpu knowingly)")
    return problems


def check_torch(torch_cuda: str | None, cuda_available: bool) -> list[str]:
    problems = []
    if torch_cuda != EXPECTED_TORCH_CUDA:
        problems.append(f"torch built for CUDA {torch_cuda}, expected {EXPECTED_TORCH_CUDA}")
    if not cuda_available:
        problems.append("torch cannot use the GPU (torch.cuda.is_available() is False)")
    return problems


def check_context(context_dir: pathlib.Path, digest_of) -> tuple[list[str], str | None]:
    files = list(context_dir.glob("*.json"))
    if len(files) != CORPUS_SIZE:
        return [f"{context_dir} has {len(files)} context files, expected {CORPUS_SIZE}"], None
    got = digest_of(context_dir)
    if got != EXPECTED_DATASET_SHA256:
        return [f"dataset_sha256 {got[:12]}... differs from the team's "
                f"{EXPECTED_DATASET_SHA256[:12]}... (rebuild the context files)"], got
    return [], got


# ---------------------------------------------------------------- live probes

def _nvidia_smi() -> tuple[str | None, list[str], str | None]:
    try:
        header = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=60).stdout
        rows = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None, [], None
    lines = [l.strip() for l in rows.splitlines() if l.strip()]
    names = [l.split(",")[0].strip() for l in lines]
    driver = lines[0].split(",")[-1].strip() if lines else None
    return header, names, driver


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", choices=("agent", "judge"), required=True)
    ap.add_argument("--lock", type=pathlib.Path, default=ROOT / "requirements.lock")
    ap.add_argument("--models-root", type=pathlib.Path, required=True)
    ap.add_argument("--context-dir", type=pathlib.Path, default=None)
    ap.add_argument("--out", type=pathlib.Path, default=None, help="write the JSON record here")
    ap.add_argument("--allow-other-gpu", action="store_true")
    a = ap.parse_args(argv)

    problems: list[str] = []
    problems += check_python()

    lock_text = a.lock.read_text(encoding="utf-8") if a.lock.is_file() else None
    problems += check_packages(lock_text)

    pins = read_pins(ROOT / "scripts" / "provision_cluster.sh")
    problems += check_model(a.models_root, a.role, pins)

    header, names, driver = _nvidia_smi()
    problems += check_gpu(header, names, a.allow_other_gpu)

    try:
        import torch
        problems += check_torch(torch.version.cuda, torch.cuda.is_available())
        torch_info = {"version": torch.__version__, "cuda": torch.version.cuda}
    except Exception as e:  # noqa: BLE001
        problems.append(f"torch did not import: {e}")
        torch_info = None

    dataset = None
    if a.context_dir is not None and a.role == "agent":
        sys.path.insert(0, str(ROOT))
        from metrics.manifest import dataset_sha256
        more, dataset = check_context(a.context_dir, dataset_sha256)
        problems += more

    record = {
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(), "role": a.role,
        "python": platform.python_version(),
        "requirements_lock_sha256": hashlib.sha256(lock_text.encode()).hexdigest() if lock_text else None,
        "torch": torch_info,
        "gpu": names, "driver": driver,
        "cuda_supported_by_driver": ".".join(map(str, parse_cuda_version(header or "") or ())) or None,
        "model": {"folder": pins[a.role][0], "pinned_revision": pins[a.role][1]},
        "dataset_sha256": dataset,
        "problems": problems,
    }
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    if problems:
        print("ENVIRONMENT CHECK FAILED -- this job's setup differs from the team's:")
        for p in problems:
            print("  -", p)
        return 1
    print(f"environment check ok: python {record['python']}, torch {torch_info['version']} "
          f"(CUDA {torch_info['cuda']}), {names[0]} driver {driver}, "
          f"{a.role} weights {pins[a.role][1][:10]}"
          + (f", dataset {dataset[:12]}..." if dataset else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
