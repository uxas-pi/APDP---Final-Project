#!/usr/bin/env python3
"""
Judge calibration. Gates Phase B: report these numbers to the group before
anyone trusts a score. See scoring/calibration.py for what each measures.

  probe          fake predictions (empty, vague, another paper's) must score 0.
                 Needs keys + a judge model -- CLUSTER (or --mock-judge).
  consistency    repeat-to-repeat noise, and the smallest gap it can resolve.
                 Reads score.json written with --repeats 3 -- LAPTOP.
  export-labels  a blind sheet for humans to label -- LAPTOP.
  agreement      judge vs humans, humans vs each other -- LAPTOP.

  NOT USED IN THIS STUDY (decided 2026-12-11): export-labels and agreement.
  Part of the question is whether the judge can score without human
  verification, so calibration here is probe + consistency only. The two modes
  are kept, tested, for a possible later re-run with human labels.

    python scripts/calibrate_judge.py probe --keys dataset/keys \
        --papers dev_papers.txt --base-url http://localhost:8100/v1
    python scripts/calibrate_judge.py consistency --runs-root runs/scaling_v1
    python scripts/calibrate_judge.py export-labels --runs-root runs/scaling_v1 \
        --keys ../dataset/answers --out analysis/calibration/labels_banu.csv
    python scripts/calibrate_judge.py agreement --runs-root runs/scaling_v1 \
        --labels analysis/calibration/labels_banu.csv analysis/calibration/labels_uzayr.csv

Reports go to analysis/calibration/<mode>.json (override with --out) and a
summary is printed. Exit status: 0 pass or report written, 1 check failed,
2 bad setup. Never imports agent code.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from metrics.manifest import atomic_write_json, normalised_digest  # noqa: E402
from scoring import calibration as cal  # noqa: E402
from scoring.judge import MockJudge, OpenAICompatibleJudge, check_guidance  # noqa: E402
from scoring.loader import KeyLoadError, load_key  # noqa: E402
from scoring.score import SCORE_NAME, validate_score  # noqa: E402

OUT_DIR = ROOT / "analysis" / "calibration"


# -------------------------------------------------------------------- inputs

def read_papers(arg: str | None) -> list[str] | None:
    """--papers: a file of ids (one per line, # comments) or a comma list."""
    if not arg:
        return None
    p = pathlib.Path(arg)
    if p.is_file():
        ids = [line.split("#")[0].strip() for line in p.read_text(encoding="utf-8").splitlines()]
    else:
        ids = [x.strip() for x in arg.split(",")]
    return [i for i in ids if i]


def load_scores(runs_root: pathlib.Path, papers: list[str] | None) -> list[tuple[pathlib.Path, dict]]:
    """Every score.json under runs_root (optionally only these papers).
    Refuses a mix of judges: calibration describes ONE judge."""
    found = []
    for path in sorted(runs_root.rglob(SCORE_NAME)):
        s = json.loads(path.read_text(encoding="utf-8"))
        validate_score(s)
        if papers is None or s["cell"]["paper_id"] in papers:
            found.append((path, s))
    judges = {s["judge_sha256"] for _, s in found}
    if len(judges) > 1:
        raise SystemExit(f"FATAL: score.json files from {len(judges)} different judges "
                         f"(judge_sha256) under {runs_root}. Calibrate one judge at a time.")
    return found


def config(path: pathlib.Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_report(out: pathlib.Path, report: dict) -> None:
    atomic_write_json(out, report)
    print(f"\nreport: {out}")


def fmt(x, pct=False):
    if x is None:
        return "n/a"
    return f"{x:.1%}" if pct else f"{x:.3f}"


# --------------------------------------------------------------------- modes

def cmd_probe(args) -> int:
    cfg = config(args.config)
    judge_cfg = (cfg.get("scoring") or {}).get("judge") or {}
    if check_guidance():
        print(f"FATAL: no judge guidance for {check_guidance()}")
        return 2
    keys_dir = args.keys
    papers = read_papers(args.papers) or sorted(p.stem for p in keys_dir.glob("*.json"))
    try:
        keys = [load_key(p, keys_dir) for p in papers]
    except KeyLoadError as e:
        print(f"FATAL: {e}")
        return 2

    if args.mock_judge:
        judge = MockJudge()
    else:
        model, url = judge_cfg.get("model"), args.base_url or judge_cfg.get("base_url")
        if not model or not url:
            print("FATAL: scoring.judge.model and --base-url are required (or --mock-judge)")
            return 2
        judge = OpenAICompatibleJudge(model, url, temperature=float(judge_cfg.get("temperature", 0.0)))

    print(f"probing {len(keys)} key(s) with judge {judge.name!r}, repeats={args.repeats}")
    report = asyncio.run(cal.run_probes(keys, judge, repeats=args.repeats,
                                        seed=int(cfg["experiment"]["seed"]),
                                        sem=asyncio.Semaphore(args.concurrency)))
    report["judge"] = judge.name
    report["papers"] = papers

    print(f"\n{'probe':<13}{'n':>6}{'mean':>9}{'nonzero':>10}{'failures':>10}")
    for p, s in report["by_probe"].items():
        print(f"{p:<13}{s['n']:>6}{fmt(s['mean']):>9}{fmt(s['nonzero_rate'], True):>10}{s['failures']:>10}")
    c = report["checks"]
    for p in ("empty", "generic"):
        print(f"  {p:<11} {'PASS' if c[p]['pass'] else 'FAIL'}  (mean must be <= {c[p]['tolerance']})")
    if c["other_paper"]["warn"]:
        print(f"  other_paper WARN  mean {fmt(c['other_paper']['mean'])} > {c['other_paper']['warn_above']}"
              " -- inspect nonzero_items: related trials can share findings, but a high rate"
              " means the judge rewards topic rather than content")
    print(f"\n{len(report['nonzero_items'])} item(s) scored above 0 -- listed in the report as nonzero_items")
    write_report(args.out or OUT_DIR / "probe.json", report)
    return 0 if report["passed"] else 1


def cmd_consistency(args) -> int:
    scores = [s for _, s in load_scores(args.runs_root, read_papers(args.papers))]
    if not scores:
        print(f"nothing to measure: no {SCORE_NAME} under {args.runs_root}")
        return 2
    report = cal.consistency(scores, min_gap=args.min_gap,
                             papers_per_condition=tuple(args.papers_per_condition))
    if report.get("error"):
        print(report["error"])
        return 2
    print(f"{report['cells']} cells, {report['repeats']} repeats each; "
          f"judge noise on a cell's overall score: sd {fmt(report['cell_overall_sd'])}")
    print(f"\n{'slot':<28}{'items':>7}{'unanimous':>11}{'mean sd':>9}{'failures':>10}")
    for name, s in report["per_slot"].items():
        print(f"{name:<28}{s['items']:>7}{fmt(s['unanimous_rate'], True):>11}"
              f"{fmt(s['mean_sd']):>9}{s['failures']:>10}")
    print(f"\nsmallest gap between two conditions the judge can resolve (95%), "
          f"vs the gap we need ({args.min_gap}):")
    for P, g in report["resolvable_gap"].items():
        ok = report["resolves_min_gap"][P]
        print(f"  over {P:>3} papers: {fmt(g)}  {'OK' if ok else 'TOO NOISY'}")
    print("(judge noise only; agent sampling noise is on top of this)")
    write_report(args.out or OUT_DIR / "consistency.json", report)
    return 0 if all(report["resolves_min_gap"].values()) else 1


def cmd_export(args) -> int:
    found = load_scores(args.runs_root, read_papers(args.papers))
    entries = []
    for path, s in found:
        pred_path = path.parent / "prediction.json"
        if normalised_digest(pred_path) != s["prediction_sha256"]:
            print(f"FATAL: {pred_path} changed since it was scored; re-run the judge first")
            return 2
        entries.append((s, json.loads(pred_path.read_text(encoding="utf-8")),
                        load_key(s["cell"]["paper_id"], args.keys)))
    seed = int(config(args.config)["experiment"]["seed"])
    rows = cal.export_label_rows(entries, sample=args.sample, seed=seed)
    if not rows:
        print("nothing to label: no judge-decided items in these score.json files")
        return 2
    out = args.out or OUT_DIR / "labels.csv"
    cal.write_label_sheet(out, rows)
    print(f"wrote {len(rows)} item(s) to label -> {out}")
    print("The judge's scores are NOT in the sheet, on purpose. Each annotator fills a")
    print("separate copy without seeing the other's. Fill human_score (0/1/2) for")
    print("'grade' rows and human_matches (a count) for 'match' rows.")
    return 0


def cmd_agreement(args) -> int:
    scores = [s for _, s in load_scores(args.runs_root, read_papers(args.papers))]
    try:
        label_sets = {pathlib.Path(p).stem: cal.read_labels(pathlib.Path(p)) for p in args.labels}
        report = cal.agreement(scores, label_sets)
    except cal.LabelError as e:
        print(f"FATAL: {e}")
        return 2

    def show(title, groups):
        for name, r in groups.items():
            g, m = r["grade"], r["match"]
            print(f"  {title} {name}: {r['overlap']} items | free text: n={g['n']}, "
                  f"agree {fmt(g['exact_agreement'], True)}, kappa {fmt(g['weighted_kappa'])}, "
                  f"mae {fmt(g['mae'])} | lists: n={m['n']}, f1 mae {fmt(m['f1_mae'])}, "
                  f"r {fmt(m['f1_pearson'])}")

    show("judge vs", report["judge_vs_human"])
    show("human pair", report["human_vs_human"])
    print(f"  {report['unlabelled_judged_items']} judged item(s) have no human label")
    print("\nRead kappa against the human pair: the judge should agree with a human about")
    print("as well as the two humans agree with each other.")
    write_report(args.out or OUT_DIR / "agreement.json", report)
    return 0


# ---------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=pathlib.Path, default=ROOT / "config" / "experiment.yaml")
    sub = ap.add_subparsers(dest="mode", required=True)

    def common(p, runs=True, keys=False):
        if runs:
            p.add_argument("--runs-root", type=pathlib.Path, required=True)
        if keys:
            p.add_argument("--keys", type=pathlib.Path, required=True)
        p.add_argument("--papers", help="file of paper ids, or a comma list (default: all)")
        p.add_argument("--out", type=pathlib.Path, default=None)

    p = sub.add_parser("probe", help="fake predictions must score 0 (needs a judge)")
    common(p, runs=False, keys=True)
    p.add_argument("--base-url", default=None)
    p.add_argument("--mock-judge", action="store_true")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=16)
    p.set_defaults(fn=cmd_probe)

    p = sub.add_parser("consistency", help="judge repeat-to-repeat noise")
    common(p)
    p.add_argument("--min-gap", type=float, default=0.05,
                   help="smallest score difference the study must resolve (default 0.05)")
    p.add_argument("--papers-per-condition", type=int, nargs="+", default=[10, 97])
    p.set_defaults(fn=cmd_consistency)

    p = sub.add_parser("export-labels", help="blind sheet for human labelling")
    common(p, keys=True)
    p.add_argument("--sample", type=int, default=None, help="at most this many items")
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("agreement", help="judge vs human labels")
    common(p)
    p.add_argument("--labels", nargs="+", required=True, help="filled label sheets, one per annotator")
    p.set_defaults(fn=cmd_agreement)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
