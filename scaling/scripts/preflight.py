#!/usr/bin/env python3
"""
Preflight: is this code ready to ship to the cluster?

Runs entirely on the laptop. Never contacts a model, never needs a GPU.
Claude Code runs this and reports the result; it is the handshake that means
"ready to sync".

    python scripts/preflight.py
"""

import importlib
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

failures: list[str] = []
warnings: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'ok' if ok else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if not ok:
        failures.append(f"{label}: {detail}")


def warn(label: str, detail: str) -> None:
    print(f"  [warn] {label} -- {detail}")
    warnings.append(f"{label}: {detail}")


def last_line(b: bytes) -> str:
    s = b.decode(errors="replace").strip().splitlines()
    return s[-1] if s else ""


print("\n1. syntax")
bad = []
for p in sorted(ROOT.rglob("*.py")):
    if any(part in {".venv", "__pycache__"} for part in p.parts):
        continue
    r = subprocess.run([sys.executable, "-m", "py_compile", str(p)], capture_output=True)
    if r.returncode != 0:
        bad.append(f"{p.relative_to(ROOT)}: {r.stderr.decode().strip()[:100]}")
check("all modules compile", not bad, "; ".join(bad[:3]))

print("\n2. shared contract")
try:
    from core.types import SlotPrediction, Cell, MANIFEST_FIELDS  # noqa: F401
    check("core.types imports", True)
    p = SlotPrediction("x", "increase", "yes", reasoning="secret")
    check("as_artifact strips reasoning", p.as_artifact().reasoning == "")
    check("round-trips through dict", SlotPrediction.from_dict(p.to_dict()) == p)
except Exception as e:
    check("core.types imports", False, f"{type(e).__name__}: {e}"[:120])

try:
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "core_hash.py")],
                         capture_output=True, cwd=ROOT)
    digest = out.stdout.decode().strip().split()[-1]
    print(f"  [info] core_sha256 {digest}")
    print("         teammates must show the same digest before any sweep")
except Exception as e:
    warn("core_hash failed", str(e)[:80])

print("\n3. config")
cfg = None
cfg_path = ROOT / "config" / "experiment.yaml"
if not cfg_path.exists():
    check("config/experiment.yaml exists", False)
else:
    try:
        import yaml
        cfg = yaml.safe_load(cfg_path.read_text())
        check("experiment.yaml parses", True)
    except Exception as e:
        check("experiment.yaml parses", False, str(e)[:100])

owner_path = ROOT / "config" / "owner.yaml"
if not owner_path.exists():
    check("config/owner.yaml exists", False,
          "copy owner.example.yaml and fill it in")
else:
    try:
        import yaml
        own = yaml.safe_load(owner_path.read_text())
        check("owner.yaml parses", True)
        check("owner is set", own.get("owner") in {"uzayr", "vrishab", "banu"},
              f"got {own.get('owner')!r}")
        check("topology is set", own.get("topology") in {"chain", "star", "tree"},
              f"got {own.get('topology')!r}")
        holes = [k for k, v in (own.get("cluster") or {}).items()
                 if isinstance(v, str) and v.startswith("<")]
        if holes:
            warn("cluster placeholders unfilled", ", ".join(holes))
    except Exception as e:
        check("owner.yaml parses", False, str(e)[:100])

if cfg:
    m = cfg.get("model") or {}
    check("model.name is set", bool(m.get("name")),
          f"got {m.get('name')!r}" if m.get("name") else
          "null -- the team sets the LOGICAL served name here (never a local path)")
    if m.get("name") and "/" in str(m["name"]):
        check("model.name is a logical name", False,
              "looks like a path; it must be the served name, the same for all three of us")
    check("temperature > 0", bool(m.get("temperature")),
          "at temperature 0 every agent is identical and the curve is flat")
    judge = ((cfg.get("scoring") or {}).get("judge") or {}).get("model")
    if not judge:
        warn("judge model unset", "fine until scoring; must differ from agent family")
    elif m.get("name") and str(judge).split("/")[0] == str(m["name"]).split("/")[0]:
        check("judge is a different family", False, "models prefer their own outputs")
    t = cfg.get("tools") or {}
    if t.get("enabled") and not t.get("cache_dir"):
        check("tool cache_dir set", False,
              "web-backed tools without a cache make the study irreproducible")

print("\n4. imports")
for mod in ["agents", "topologies", "orchestration", "scoring", "metrics"]:
    d = ROOT / mod
    if not d.is_dir():
        continue
    if not [f for f in d.glob("*.py") if f.name != "__init__.py"]:
        warn(f"{mod}/ has no modules yet", "not built")
        continue
    try:
        importlib.import_module(mod)
        check(f"import {mod}", True)
    except Exception as e:
        check(f"import {mod}", False, f"{type(e).__name__}: {e}"[:110])

print("\n5. leakage guard")
guard = ROOT / "tests" / "test_leakage_guard.py"
if not guard.exists():
    check("tests/test_leakage_guard.py exists", False, "build this before anything else")
else:
    r = subprocess.run([sys.executable, "-m", "pytest", str(guard), "-q"],
                       capture_output=True, cwd=ROOT)
    check("leakage guard passes", r.returncode == 0, last_line(r.stdout))

print("\n6. tests")
if list((ROOT / "tests").glob("test_*.py")):
    r = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"],
                       capture_output=True, cwd=ROOT)
    check("pytest", r.returncode == 0, last_line(r.stdout))
else:
    warn("no tests", "none written yet")

print("\n7. dry run (mock model, no network)")
runner = ROOT / "scripts" / "run_one.py"
if not runner.exists():
    warn("scripts/run_one.py missing", "not built yet")
else:
    try:
        r = subprocess.run(
            [sys.executable, str(runner), "--mock-model", "--dry-run",
             "--topology", "star", "--n", "4"],
            capture_output=True, cwd=ROOT, timeout=120)
        check("mock dry run", r.returncode == 0, r.stderr.decode().strip()[-150:])
    except subprocess.TimeoutExpired:
        check("mock dry run", False, "timed out after 120s")

print("\n8. cluster scripts")
# The templates in scripts/slurm/ and scripts/ keep their <PLACEHOLDERS> (they
# are shared by all three of us). What gets submitted is the filled copy in
# scripts/filled/, written by scripts/fill_cluster_scripts.py from
# config/owner.yaml. It must exist and match the current templates and configs.
try:
    sys.path.insert(0, str(ROOT / "scripts"))
    import fill_cluster_scripts as fill  # noqa: E402
    problems = fill.stale(ROOT / "config" / "owner.yaml", ROOT / "config" / "experiment.yaml")
    for name in fill.TEMPLATES:
        mine = [p for p in problems if p.startswith(f"{name}:")]
        check(f"{name} filled and current", not mine, mine[0].split(": ", 1)[1] if mine else "")
    general = [p for p in problems if not any(p.startswith(f"{n}:") for n in fill.TEMPLATES)]
    for p in general:
        check("cluster scripts can be filled", False, p)
except Exception as e:  # noqa: BLE001
    check("cluster scripts can be filled", False, f"{type(e).__name__}: {e}"[:120])

print("\n" + "=" * 62)
if failures:
    print(f"NOT READY -- {len(failures)} failure(s):")
    for f in failures:
        print(f"  - {f}")
    sys.exit(1)

print("READY to sync to the cluster.")
if warnings:
    print(f"\n{len(warnings)} warning(s), not blocking:")
    for w in warnings:
        print(f"  - {w}")
# --delete makes the cluster an exact mirror of this folder, so anything that
# exists ONLY on the cluster must be kept out of it or it is wiped on every
# sync:
#   dataset/           excluded: context is synced separately, and the answer
#                      key must never be uploaded here
#   logs/              the FOLDER is sent and protected, its contents excluded:
#                      SLURM does not create the folder a job's log goes to,
#                      and a job without it dies with no log at all, so it must
#                      exist on the cluster; the job logs in it are never
#                      overwritten or deleted by a sync
#   requirements.lock  protected, not excluded: provisioning writes it on the
#                      cluster, and once committed it still uploads from here,
#                      so a teammate's provisioning installs the team's lock
# Tested with macOS's rsync in tests/test_fill_cluster_scripts.py.
_user, _host, _home = "<USER>", "<LOGIN_HOST>", "~/glp1r-scaling"
try:
    import yaml as _yaml
    _c = (_yaml.safe_load((ROOT / "config" / "owner.yaml").read_text()) or {}).get("cluster") or {}
    _user, _host = _c.get("user", _user), _c.get("login_host", _host)
    _home = _c.get("home_root", _home)
except Exception:  # noqa: BLE001
    pass
print("\n  Run on your LAPTOP, from this folder (scaling/):")
print("  rsync -avz --delete --exclude 'runs/' --exclude 'dataset/' \\")
print("    --exclude '.git/' --exclude '__pycache__/' --exclude '.venv/' \\")
print("    --exclude 'analysis/' --exclude 'CLAUDE.md' --exclude '.DS_Store' \\")
print("    --exclude '.pytest_cache/' --exclude 'logs/*' --filter 'P logs/' \\")
print("    --filter 'P requirements.lock' \\")
print(f"    ./ {_user}@{_host}:{_home}/")
sys.exit(0)
