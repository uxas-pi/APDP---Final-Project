#!/usr/bin/env python3
"""
Phase 2: score predictions already on disk. Never runs an agent.

For every COMPLETE cell under --runs-root (one with manifest.json), reads
prediction.json, loads that paper's key, scores it, and writes score.json
beside it. score.json is written atomically and last, so a cell is scored
IF AND ONLY IF score.json exists -- the same contract as manifest.json, which
makes judging resumable and rerunnable without touching inference.

    # on the cluster, from scripts/slurm/judge.sbatch:
    python scripts/run_judge.py --config config/experiment.yaml \
        --runs-root <SCRATCH>/glp1r/runs/<EXPERIMENT_ID> --keys dataset/keys \
        --base-url http://localhost:8100/v1 --skip-complete

    # on the laptop, no model:
    python scripts/run_judge.py --runs-root runs/... --keys ... --mock-judge
    python scripts/run_judge.py --runs-root runs/... --keys ... --dry-run

This module must never import anything from agents/.

Exit status: 0 all scored or skipped, 1 some cells failed, 2 bad setup.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import sys
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from core.types import Cell, SlotPrediction  # noqa: E402
from metrics.manifest import (  # noqa: E402
    MANIFEST_NAME, atomic_write_json, normalised_digest, read_manifest,
)
from scoring.judge import MockJudge, OpenAICompatibleJudge, check_guidance  # noqa: E402
from scoring.loader import KeyLoadError, load_key  # noqa: E402
from scoring.score import (  # noqa: E402
    SCORE_NAME, judge_sha256, score_prediction, validate_score,
)

PREDICTION_NAME = "prediction.json"


def now() -> datetime:
    return datetime.now(timezone.utc)


def find_cells(runs_root: pathlib.Path) -> list[pathlib.Path]:
    return sorted(p.parent for p in runs_root.rglob(MANIFEST_NAME))


async def score_cell(cell_dir: pathlib.Path, *, keys_dir, judge, judge_hash: str,
                     judge_cfg: dict, repeats: int, seed: int,
                     sem: asyncio.Semaphore) -> dict:
    started = now()
    manifest = read_manifest(cell_dir)
    cell = Cell.from_dict(manifest["cell"])
    pred_path = cell_dir / PREDICTION_NAME
    if not pred_path.is_file():
        raise FileNotFoundError(f"{PREDICTION_NAME} missing although the cell is complete")
    pred = SlotPrediction.from_dict(json.loads(pred_path.read_text(encoding="utf-8")))
    key = load_key(cell.paper_id, keys_dir)

    result = await score_prediction(pred, key, judge, repeats=repeats, seed=seed, sem=sem)
    score = {
        "cell": cell.to_dict(),
        "run_id": manifest["run_id"],
        "prediction_sha256": normalised_digest(pred_path),
        "key_sha256": key.sha256,
        "key_annotator": key.annotator,
        "key_human_verified": key.human_verified,
        "judge_model": judge.name,
        "judge_sha256": judge_hash,
        "judge_temperature": judge_cfg.get("temperature"),
        "repeats": repeats,
        "seed": seed,
        "result": result,
        "started_at": started.isoformat(),
        "ended_at": now().isoformat(),
    }
    validate_score(score)
    atomic_write_json(cell_dir / SCORE_NAME, score)   # LAST: marks the cell scored
    return score


def make_judge(args, judge_cfg: dict):
    if args.mock_judge:
        return MockJudge()
    model = judge_cfg.get("model")
    base_url = args.base_url or judge_cfg.get("base_url")
    if not model or not base_url:
        raise SystemExit("scoring.judge.model and a base URL (--base-url or "
                         "scoring.judge.base_url) are required; or pass --mock-judge")
    return OpenAICompatibleJudge(model, base_url,
                                 temperature=float(judge_cfg.get("temperature", 0.0)))


async def run(args) -> int:
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    judge_cfg = (cfg.get("scoring") or {}).get("judge") or {}
    repeats = args.repeats or int(judge_cfg.get("repeats", 1))
    seed = int(cfg["experiment"]["seed"])

    missing = check_guidance()
    if missing:
        print(f"FATAL: no judge guidance for free-text slot(s) {missing}. "
              "Add them to scoring/judge.py SLOT_GUIDANCE.")
        return 2
    if not args.runs_root.is_dir():
        print(f"FATAL: --runs-root {args.runs_root} is not a directory")
        return 2
    if not args.keys.is_dir():
        print(f"FATAL: --keys {args.keys} is not a directory")
        return 2

    cells = find_cells(args.runs_root)
    todo = [c for c in cells if not (args.skip_complete and (c / SCORE_NAME).exists())]
    print(f"{len(cells)} complete cells, {len(cells) - len(todo)} already scored, "
          f"{len(todo)} to score  (repeats={repeats})")
    if args.dry_run:
        for c in todo:
            print("  would score", c.relative_to(args.runs_root))
        return 0
    if not todo:
        return 0

    judge = make_judge(args, judge_cfg)
    judge_hash = judge_sha256(cfg.get("scoring") or {})
    sem = asyncio.Semaphore(args.concurrency)

    async def guarded(c: pathlib.Path):
        try:
            s = await score_cell(c, keys_dir=args.keys, judge=judge, judge_hash=judge_hash,
                                 judge_cfg=judge_cfg, repeats=repeats, seed=seed, sem=sem)
            return c, s, None
        except (KeyLoadError, FileNotFoundError, ValueError, KeyError) as e:
            return c, None, f"{type(e).__name__}: {e}"

    outcomes = await asyncio.gather(*(guarded(c) for c in todo))
    failed = [(c, err) for c, _, err in outcomes if err]
    judge_failures = sum(s["result"]["judge"]["failures"] for _, s, _ in outcomes if s)

    drafts = sum(1 for _, s, _ in outcomes if s and not s["key_human_verified"])

    print(f"scored {len(todo) - len(failed)}, failed {len(failed)}, "
          f"judge failures inside scored cells: {judge_failures}")
    for c, err in failed:
        print(f"  FAILED {c.relative_to(args.runs_root)}: {err}")
    if drafts:
        print(f"\nWARNING: {drafts} cell(s) were scored against keys that are NOT "
              "human-verified\n(agreement_checked is false: a MODEL DRAFT). These are "
              "not benchmark\nscores -- say so wherever they are reported. Every "
              "score.json records it\nin key_human_verified.")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=pathlib.Path, default=ROOT / "config" / "experiment.yaml")
    ap.add_argument("--runs-root", type=pathlib.Path, required=True)
    ap.add_argument("--keys", type=pathlib.Path, default=ROOT / "dataset" / "keys")
    ap.add_argument("--base-url", default=None, help="judge server, e.g. http://localhost:8100/v1")
    ap.add_argument("--skip-complete", action=argparse.BooleanOptionalAction, default=True,
                    help="skip cells that already have score.json (default on)")
    ap.add_argument("--repeats", type=int, default=None,
                    help="judge calls per free-text slot (default: scoring.judge.repeats)")
    ap.add_argument("--concurrency", type=int, default=16, help="judge calls in flight")
    ap.add_argument("--mock-judge", action="store_true", help="no model: exact-text mock judge")
    ap.add_argument("--dry-run", action="store_true", help="list what would be scored; write nothing")
    return asyncio.run(run(ap.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
