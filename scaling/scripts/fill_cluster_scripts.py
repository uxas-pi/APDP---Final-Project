#!/usr/bin/env python3
"""Fill the cluster script templates with YOUR values.

    python3 scripts/fill_cluster_scripts.py          # writes scripts/filled/
    python3 scripts/fill_cluster_scripts.py --check  # write nothing; exit 1 if stale

Run it ON THE CLUSTER (a login node), from ~/glp1r-scaling. It reads

    config/owner.yaml        your scratch path, account, partition, GPU type,
                             modules, array limits      (gitignored, yours)
    config/experiment.yaml   experiment id, and the LOGICAL names the models
                             are served under            (shared set)

and writes

    scripts/filled/build_context.sbatch sbatch scripts/filled/build_context.sbatch
                                        (builds the 97 context files on the cluster)
    scripts/filled/provision.sbatch     sbatch scripts/filled/provision.sbatch
    scripts/filled/provision_cluster.sh (run by provision.sbatch, on a compute node)
    scripts/filled/sweep.sbatch         sbatch scripts/filled/sweep.sbatch
    scripts/filled/judge.sbatch         sbatch scripts/filled/judge.sbatch

scripts/filled/ is gitignored. The templates in scripts/slurm/ and scripts/
keep their <PLACEHOLDERS> and are the only versions in the repo, so the three
of us share every improvement to them while nobody's paths or account reach
git. Re-run this after pulling: preflight fails if a filled copy is stale.

A script whose values are not all known is NOT written, and the reason is
printed: e.g. sweep.sbatch needs model.name, which the team sets in the shared
experiment.yaml.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "scripts" / "filled"

TEMPLATES = {
    "sweep.sbatch": ROOT / "scripts" / "slurm" / "sweep.sbatch",
    "judge.sbatch": ROOT / "scripts" / "slurm" / "judge.sbatch",
    "provision.sbatch": ROOT / "scripts" / "slurm" / "provision.sbatch",
    "provision_cluster.sh": ROOT / "scripts" / "provision_cluster.sh",
    "build_context.sbatch": ROOT / "scripts" / "slurm" / "build_context.sbatch",
}
PLACEHOLDER = re.compile(r"<([A-Z_]+)>")
# Values go into shell scripts inside double quotes or #SBATCH lines, so they
# must not be able to break out: no quotes, spaces, $, backticks or newlines.
SAFE = re.compile(r"^[A-Za-z0-9_@%:/.,+=-]+$")


class FillError(ValueError):
    pass


def _load(path: pathlib.Path) -> dict:
    if not path.is_file():
        hint = (" -- copy config/owner.example.yaml to config/owner.yaml and fill in "
                "your own values" if path.name == "owner.yaml" else "")
        raise FillError(f"{path} not found{hint}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _safe(name: str, value) -> str:
    v = str(value).strip()
    if not v or v.startswith("<"):
        raise FillError(f"{name} is not filled in ({value!r})")
    if not SAFE.match(v):
        raise FillError(f"{name}={v!r} has characters a shell script cannot hold safely")
    return v


def values(owner: dict, experiment: dict) -> tuple[dict[str, str], dict[str, str]]:
    """Every placeholder's value, plus the reason for any that cannot be known
    yet. Raises FillError for owner values that are missing or unsafe."""
    c = owner.get("cluster") or {}
    v: dict[str, str] = {}
    missing: dict[str, str] = {}

    v["SCRATCH"] = _safe("cluster.scratch", c.get("scratch", ""))
    home = str(c.get("home_root", "~/glp1r-scaling")).strip()
    # Expanded at run time ON THE CLUSTER, not here, so the file is right
    # wherever this script happens to run.
    v["HOME_ROOT"] = "$HOME/" + _safe("cluster.home_root", home[2:]) if home.startswith("~/") \
        else _safe("cluster.home_root", home)
    v["PARTITION"] = _safe("cluster.partition", c.get("partition", ""))
    # Provisioning needs no GPU and must not run on a login node.
    v["CPU_PARTITION"] = _safe("cluster.cpu_partition", c.get("cpu_partition", ""))
    v["PYTHON_MODULE"] = _safe("cluster.python_module", c.get("python_module", ""))
    v["CUDA_MODULE"] = _safe("cluster.cuda_module", c.get("cuda_module", ""))

    account = c.get("account")
    v["ACCOUNT"] = "" if account in (None, "") else _safe("cluster.account", account)

    gpu = c.get("gpu_type")
    v["GRES"] = f"gpu:{_safe('cluster.gpu_type', gpu)}:1" if gpu else "gpu:1"

    tasks = int(c.get("max_array_tasks", 8))
    running = int(c.get("max_running_tasks", tasks))
    if tasks < 1 or not 1 <= running <= tasks:
        raise FillError(f"max_array_tasks={tasks}, max_running_tasks={running} is not a valid array")
    v["ARRAY"] = f"0-{tasks - 1}" + (f"%{running}" if running < tasks else "")

    # Only the person who judges (Uzayr) downloads the judge model.
    runs_judge = owner.get("runs_judge", False)
    if not isinstance(runs_judge, bool):
        raise FillError(f"runs_judge must be true or false, got {runs_judge!r}")
    v["DOWNLOAD_JUDGE"] = "yes" if runs_judge else "no"

    rows = [owner.get("topology"), *(owner.get("extra_rows") or [])]
    v["TOPOLOGY"] = _safe("topology", "+".join(str(r) for r in rows if r))

    exp_id = (experiment.get("experiment") or {}).get("id")
    v["EXPERIMENT_ID"] = _safe("experiment.id", exp_id)

    agent = (experiment.get("model") or {}).get("name")
    judge = ((experiment.get("scoring") or {}).get("judge") or {}).get("model")
    for key, val, where in (("AGENT_SERVED_NAME", agent, "model.name"),
                            ("JUDGE_SERVED_NAME", judge, "scoring.judge.model")):
        if val in (None, ""):
            missing[key] = (f"{where} is null in config/experiment.yaml (shared set: "
                            f"the team sets the logical model name)")
        elif "/" in str(val):
            missing[key] = (f"{where}={val!r} looks like a path; it must be the LOGICAL "
                            f"served name, the same for all three of us")
        else:
            v[key] = _safe(where, val)
    return v, missing


def render(template: str, v: dict[str, str]) -> tuple[str, set[str]]:
    """Fill a template. Returns the text and the placeholders it could not fill."""
    lines = []
    for line in template.splitlines(keepends=True):
        if line.startswith("#SBATCH --account=") and v.get("ACCOUNT") == "":
            continue                      # no account on this site: drop the line
        lines.append(line)
    text = "".join(lines)
    unfilled = {m for m in PLACEHOLDER.findall(text) if m not in v}
    return PLACEHOLDER.sub(lambda m: v.get(m.group(1), m.group(0)), text), unfilled


def plan(owner_path: pathlib.Path, experiment_path: pathlib.Path) -> dict[str, tuple[str | None, str]]:
    """name -> (filled text or None, reason it was not written)."""
    v, missing = values(_load(owner_path), _load(experiment_path))
    out = {}
    for name, path in TEMPLATES.items():
        text, unfilled = render(path.read_text(encoding="utf-8"), v)
        if unfilled:
            reasons = "; ".join(missing.get(u, f"<{u}> has no value") for u in sorted(unfilled))
            out[name] = (None, reasons)
        else:
            out[name] = (text, "")
    return out


def stale(owner_path: pathlib.Path, experiment_path: pathlib.Path,
          out_dir: pathlib.Path = OUT_DIR) -> list[str]:
    """Problems with the filled copies on disk: missing, or not what the current
    templates and configs would produce. Used by preflight."""
    problems = []
    try:
        planned = plan(owner_path, experiment_path)
    except FillError as e:
        return [f"cannot fill: {e}"]
    for name, (text, why) in planned.items():
        target = out_dir / name
        if text is None:
            problems.append(f"{name}: cannot be filled yet ({why})")
        elif not target.is_file():
            problems.append(f"{name}: not filled; run python3 scripts/fill_cluster_scripts.py")
        elif target.read_text(encoding="utf-8") != text:
            problems.append(f"{name}: stale (template or config changed); re-run the filler")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--owner", type=pathlib.Path, default=ROOT / "config" / "owner.yaml")
    ap.add_argument("--experiment", type=pathlib.Path, default=ROOT / "config" / "experiment.yaml")
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT_DIR)
    ap.add_argument("--check", action="store_true", help="write nothing; exit 1 if anything is stale")
    a = ap.parse_args(argv)

    if a.check:
        problems = stale(a.owner, a.experiment, a.out_dir)
        for p in problems:
            print(" -", p)
        print("filled scripts are up to date" if not problems else "")
        return 1 if problems else 0

    try:
        planned = plan(a.owner, a.experiment)
    except FillError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    a.out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)          # sbatch writes job logs here
    written = 0
    for name, (text, why) in planned.items():
        target = a.out_dir / name
        if text is None:
            if target.exists():
                target.unlink()                    # never leave a stale copy behind
            print(f"  NOT WRITTEN  {name}: {why}")
            continue
        target.write_text(text, encoding="utf-8")
        target.chmod(0o755 if name.endswith(".sh") else 0o644)
        shown = target.relative_to(ROOT) if target.is_relative_to(ROOT) else target
        print(f"  wrote        {shown}")
        written += 1
    print(f"\n{written} of {len(planned)} scripts filled.")
    return 0 if written == len(planned) else 1


if __name__ == "__main__":
    sys.exit(main())
