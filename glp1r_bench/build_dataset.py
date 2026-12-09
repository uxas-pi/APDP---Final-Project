"""Build dataset/ in the teammate's structure (GLP-1R Prediction Benchmark - Dataset Structure, 2026-12-07).

    dataset/
      corpus_frozen.json      selected papers, pull date, raw sha256, selection rule
      corpus_frozen.sha256
      raw/<PMCID>.xml         original JATS bytes, never edited (copied from data/raw)
      context/<PMCID>.json    AGENTS READ THIS
      answers/<PMCID>.json    SCORING READS THIS
      audit/<PMCID>.log       what the splitter did, for leakage review

Usage:
    python -m glp1r_bench.build_dataset          # build (overwrites dataset/)
    python -m glp1r_bench.build_dataset --verify # integrity + leakage-structure checks only

Selection (since 2026-12-08) = small-molecule relevance, listed explicitly with tier,
category and reason in config/eligibility_small_molecule.json. The teammate's MeSH
rule (mesh_category below) is kept only for comparison and is not used to select.

The context fields stated_objective / experimental_units / measurements_taken are
read from data/extraction/<PMCID>.json when present (produced from context
sections only); otherwise they are null.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

from .common import AUDIT_DIR, DATA, ROOT, manifest_path, now_iso, read_jsonl, sha256_bytes
from .split import SPLITTER_VERSION, split_article

OUT = ROOT / "dataset"
EXTRACTION_DIR = DATA / "extraction"
MAJOR_DESCRIPTORS = ("Glucagon-Like Peptide-1 Receptor", "Glucagon-Like Peptide-1 Receptor Agonists")
CONTEXT_KEYS = ["paper_id", "pmid", "category", "year", "split", "sections", "stated_objective",
                "experimental_units", "measurements_taken", "token_count", "redaction_version"]
ANSWER_KEYS = ["paper_id", "slots", "source_sections", "annotator", "annotated_date",
               "agreement_checked", "sha256"]
SLOT_NAMES = ["primary_finding", "direction_of_effect", "primary_outcome_met", "mechanism_proposed",
              "null_or_negative_results", "authors_stated_limitation"]
SHINGLE = 12  # words; context/answer overlaps of this length are logged for review

try:  # exact tokenizer if available; otherwise a labelled estimate
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
    TOKEN_METHOD = "tiktoken cl100k_base"

    def count_tokens(s: str) -> int:
        return len(_ENC.encode(s))
except Exception:  # noqa: BLE001
    TOKEN_METHOD = "ESTIMATE chars/4 (no tokenizer installed)"

    def count_tokens(s: str) -> int:
        return (len(s) + 3) // 4


# ------------------------------------------------------------------ selection

def mesh_category(rec: dict) -> tuple[str | None, str]:
    mh = (rec.get("meshHeadingList") or {}).get("meshHeading") or []
    if not mh:
        return None, "no MeSH indexing"
    names = {h.get("descriptorName") for h in mh}
    if not any(h.get("descriptorName") in MAJOR_DESCRIPTORS and h.get("majorTopic_YN") == "Y" for h in mh):
        return None, "GLP-1R not a MeSH major topic"
    if "Cryoelectron Microscopy" in names:
        return "structural", "ok"
    if "Animals" in names or "Mice" in names:
        return "in_vivo", "ok"
    if "Cells, Cultured" in names:
        return "cell_mech", "ok"
    return None, "no target check tag (e.g. Humans-only)"


ELIGIBILITY_PATH = ROOT / "config" / "eligibility_small_molecule.json"


def load_eligibility() -> dict:
    return json.loads(ELIGIBILITY_PATH.read_text(encoding="utf-8"))


def select(manifest: list[dict]) -> tuple[list[tuple[dict, dict, str]], dict, str]:
    """Small-molecule eligibility (config/eligibility_small_molecule.json).

    Judgement-based and explicit: every included paper names its tier, category and
    reason. The teammate's MeSH rule (mesh_category) is no longer used for selection.
    """
    elig = load_eligibility()["include"]
    runs = sorted({r for p in manifest for r in p["discovered_in"]})
    run_id = runs[-1]
    chosen, reasons = [], {}
    for p in manifest:
        pmcid = p["source_ids"].get("pmcid")
        if pmcid in elig:
            if p["status"] != "downloaded":
                raise SystemExit(f"{pmcid} is listed as eligible but has status {p['status']}")
            chosen.append((p, elig[pmcid], elig[pmcid]["category"]))
        else:
            key = "not small-molecule relevant" if p["status"] == "downloaded" else f"status {p['status']}"
            reasons[key] = reasons.get(key, 0) + 1
    missing = set(elig) - {c[0]["source_ids"]["pmcid"] for c in chosen}
    if missing:
        raise SystemExit(f"eligibility lists papers not in the manifest: {sorted(missing)}")
    chosen.sort(key=lambda t: t[0]["source_ids"]["pmcid"])
    return chosen, reasons, run_id


# ------------------------------------------------------------------ leakage overlap check

def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", s.lower())


def overlaps(context_text: str, answer_text: str, n: int = SHINGLE, limit: int = 8) -> list[str]:
    a = _words(answer_text)
    ans = {" ".join(a[i:i + n]) for i in range(len(a) - n + 1)}
    c = _words(context_text)
    hits, i = [], 0
    while i <= len(c) - n:
        sh = " ".join(c[i:i + n])
        if sh in ans:
            j = i + n
            while j < len(c) and " ".join(c[j - n + 1:j + 1]) in ans:
                j += 1
            hits.append(" ".join(c[i:j]))
            i = j
        else:
            i += 1
    hits.sort(key=len, reverse=True)
    return hits[:limit]


# ------------------------------------------------------------------ build

def canonical_sha(obj: dict) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_extraction(pmcid: str) -> dict:
    """The three agent-visible fields for one paper.

    Prefers data/extraction/<PMCID>.json when present; otherwise reads them from
    data/paper_records.jsonl, which is what a published clone ships. Without one of
    these the fields would silently rebuild as null, so build() reports a paper with
    no extraction as an issue.
    """
    f = EXTRACTION_DIR / f"{pmcid}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    rec = _records().get(pmcid)
    if not rec or rec.get("stated_objective") is None:
        return {}
    return {"stated_objective": rec["stated_objective"],
            "experimental_units": rec["experimental_units"],
            "measurements_taken": rec["measurements_taken"],
            "extracted_by": rec.get("extracted_by"), "source": rec.get("extraction_source"),
            "notes": rec.get("extraction_notes", "")}


def discovery_runs(manifest: list[dict]) -> list[dict]:
    """Every discovery run that fed the manifest, with its exact query and cap disclosure."""
    out = []
    for run in sorted({r for p in manifest for r in p["discovered_in"]}):
        d = AUDIT_DIR / "discovery" / run
        q = json.loads((d / "query.json").read_text(encoding="utf-8"))
        s = json.loads((d / "summary.json").read_text(encoding="utf-8")) if (d / "summary.json").exists() else {}
        out.append({"run_id": run, "query_name": q.get("query_name", "general"), "query": q["query"],
                    "sort": q["sort"], "hit_count": s.get("hit_count"), "records_saved": s.get("records_saved"),
                    "capped": s.get("capped"), "note": s.get("note")})
    return out


REVIEW_DIR = DATA / "leakage_review"


# One line per paper: the three agent-visible fields, plus the leakage review.
# This is what a published clone ships in place of data/extraction/ and
# data/leakage_review/, which stay with the dataset's author.
RECORDS_JSONL = DATA / "paper_records.jsonl"
_RECORDS_CACHE: dict[str, dict] | None = None


def _records() -> dict[str, dict]:
    global _RECORDS_CACHE
    if _RECORDS_CACHE is None:
        _RECORDS_CACHE = {}
        if RECORDS_JSONL.exists():
            for line in RECORDS_JSONL.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    _RECORDS_CACHE[rec["paper_id"]] = rec
    return _RECORDS_CACHE


ANNOTATIONS_JSONL = DATA / "annotations.jsonl"
_ANNOTATIONS_CACHE: dict[str, dict] | None = None


def _annotations() -> dict[str, dict]:
    global _ANNOTATIONS_CACHE
    if _ANNOTATIONS_CACHE is None:
        _ANNOTATIONS_CACHE = {}
        if ANNOTATIONS_JSONL.exists():
            for line in ANNOTATIONS_JSONL.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    _ANNOTATIONS_CACHE[rec["paper_id"]] = rec
    return _ANNOTATIONS_CACHE


def load_annotation(pmcid: str) -> dict:
    """Filled answer slots for one paper, from data/annotations.jsonl.

    Absent, the slots rebuild as null, which is the unannotated state. A record
    must carry `annotator`; `agreement_checked` stays false until two independent
    human annotators have been compared. The slots currently hold a model-written
    draft, not human ground truth: see the README.
    """
    return _annotations().get(pmcid, {})


def load_review(pmcid: str) -> dict:
    """Leakage review for one paper.

    Prefers the per-paper file (data/leakage_review/<PMCID>.json) when present; otherwise
    falls back to the consolidated data/leakage_review.jsonl, which is what the published
    repository ships. Without one of these, a rebuild would silently skip the reviewer's
    sentence removals, so a missing review is reported by build() as an issue.
    """
    f = REVIEW_DIR / f"{pmcid}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    return _records().get(pmcid, {})


def apply_review(sections: dict[str, str], flagged: list[dict]) -> tuple[list[tuple], list[str]]:
    """Remove model-flagged sentences (verbatim quotes) from context sections.

    Matching tolerates whitespace differences only. A quote that cannot be found is
    reported, never silently ignored.
    """
    removed, missing = [], []
    for item in flagged:
        quote, sec = item.get("sentence", "").strip(), item.get("section")
        if not quote:
            continue
        pat = re.compile(r"\s+".join(re.escape(w) for w in quote.split()))
        targets = [sec] if sec in sections else list(sections)
        for k in targets:
            new, n = pat.subn("", sections[k], count=1)
            if n:
                sections[k] = re.sub(r"[ \t]{2,}", " ", new).replace(" \n", "\n").strip()
                removed.append((k, quote, item.get("reason", "")))
                break
        else:
            missing.append(quote)
    return removed, missing


def build() -> dict:
    manifest = read_jsonl(manifest_path())
    chosen, reasons, run_id = select(manifest)
    # Read every paper's XML BEFORE clearing the output directories. In a published clone the
    # only copy of a paper's bytes is dataset/raw/, so clearing first would destroy the input.
    raw_by_id: dict[str, bytes] = {}
    skipped_missing: list[str] = []
    for p, _rec, _cat in chosen:
        pmcid = p["source_ids"]["pmcid"]
        for cand in (ROOT / p["jobs"]["download"]["output"], OUT / "raw" / f"{pmcid}.xml"):
            if cand.exists():
                raw_by_id[pmcid] = cand.read_bytes()
                break
        else:
            skipped_missing.append(pmcid)

    if OUT.exists():
        for sub in ("raw", "context", "answers", "audit"):
            shutil.rmtree(OUT / sub, ignore_errors=True)
    built_at = now_iso()
    papers = []
    for p, rec, cat in chosen:
        pmcid = p["source_ids"]["pmcid"]
        job = p["jobs"]["download"]
        # Prefer the working copy; fall back to the published dataset/raw/, which is the same
        # bytes. A clone has dataset/raw/ for the papers it ships and nothing in data/raw/.
        if pmcid not in raw_by_id:
            continue  # no local XML; already recorded in skipped_missing
        raw_bytes = raw_by_id[pmcid]
        if sha256_bytes(raw_bytes) != job["sha256"]:
            raise SystemExit(f"{pmcid}: raw file hash differs from manifest; refusing to build")
        (OUT / "raw").mkdir(parents=True, exist_ok=True)
        (OUT / "raw" / f"{pmcid}.xml").write_bytes(raw_bytes)

        r = split_article(raw_bytes)
        ex = load_extraction(pmcid)
        sections = {k: v for k, v in r.context.items()}
        review = load_review(pmcid)
        review_removed, review_missing = apply_review(sections, review.get("flagged", []))
        visible = "\n\n".join([*sections.values(), ex.get("stated_objective") or "",
                               ex.get("experimental_units") or "", *(ex.get("measurements_taken") or [])])
        context = {
            "paper_id": pmcid,
            "pmid": p["source_ids"].get("pmid"),
            "category": cat,
            "year": int(p["first_publication_date"][:4]),
            "split": "unassigned",
            "sections": sections,
            "stated_objective": ex.get("stated_objective"),
            "experimental_units": ex.get("experimental_units"),
            "measurements_taken": ex.get("measurements_taken"),
            "token_count": count_tokens(visible),
            "redaction_version": SPLITTER_VERSION,
        }
        ann = load_annotation(pmcid)
        ann_slots = ann.get("slots") or {}
        answers = {
            "paper_id": pmcid,
            "slots": {s: ann_slots.get(s) for s in SLOT_NAMES},
            "source_sections": r.answers,
            "annotator": ann.get("annotator"),
            "annotated_date": ann.get("annotated_date"),
            # Stays false until two independent annotators have been compared.
            "agreement_checked": bool(ann.get("agreement_checked", False)),
        }
        answers["sha256"] = canonical_sha(answers)
        write_json(OUT / "context" / f"{pmcid}.json", context)
        write_json(OUT / "answers" / f"{pmcid}.json", answers)

        # ---- paper-level status
        issues = []
        unmatched = [row for row in r.log if row[0] == "UNMATCHED" and row[2] > 0]
        if unmatched:
            issues.append(f"{len(unmatched)} UNMATCHED section(s) with text")
        for k in ("introduction", "methods"):
            if not sections[k].strip():
                issues.append(f"empty context.{k}")
        if not r.answers["results"].strip():
            issues.append("empty answers.results")
        if not ex:
            issues.append("extraction fields missing")
        if not review:
            issues.append("model leakage review missing")
        if review_missing:
            issues.append(f"{len(review_missing)} flagged sentence(s) not found for removal")
        for f in review.get("extraction_field_issues", []) or []:
            issues.append(f"reviewer: extraction field issue: {f}")
        ans_text = "\n".join(r.answers.values())
        # Logged as OVERLAP lines for the leakage reviewer; not a status issue by itself,
        # because methods text (doses, assays, statistics) is routinely repeated in results.
        ov = overlaps(visible, ans_text)

        # ---- audit log (teammate format + extra lines)
        lines = [f"{pmcid}  splitter {SPLITTER_VERSION}  {built_at}"]
        for label, title, n_p, note in r.log:
            lines.append(f"  {label:<10} {title[:48]:<48} {n_p:>3}p   {note}".rstrip())
        lines.append(f"  -- sec-type used for {r.sectype_used}/{r.n_top_sections} top-level sections; rest matched on title")
        if r.stripped_from_context:
            lines.append("  -- removed from context: " + ", ".join(f"{v} {k}" for k, v in r.stripped_from_context.items()))
        for title, s in r.redactions:
            lines.append(f"  REDACT     [{title[:30]}] {s}")
        for k, q, why in review_removed:
            lines.append(f"  REDACT     [model-review:{k}] {q}   ({why})")
        for q in review_missing:
            lines.append(f"  NOTFOUND   [model-review] {q[:200]}   >>> REVIEW BY HAND")
        lines.append(f"  -- leakage review: {review.get('reviewed_by', 'NONE')}; "
                     f"{len(review_removed)} sentence(s) removed")
        for o in ov:
            lines.append(f"  OVERLAP    \"{o[:300]}\"   >>> CHECK FOR LEAKAGE")
        lines.append(f"  -- extraction: {ex.get('extracted_by', 'NONE')} ({ex.get('source', '-')})")
        lines.append(f"  -- token_count {context['token_count']} via {TOKEN_METHOD}")
        lines.append(f"  STATUS     {'needs_review: ' + '; '.join(issues) if issues else 'ok'}")
        (OUT / "audit").mkdir(parents=True, exist_ok=True)
        (OUT / "audit" / f"{pmcid}.log").write_text("\n".join(lines) + "\n", encoding="utf-8")

        papers.append({
            "paper_id": pmcid, "pmid": p["source_ids"].get("pmid"), "doi": p["source_ids"].get("doi"),
            "title": p["title"], "category": cat, "year": context["year"], "split": "unassigned",
            "pulled_at": job["finished_at"], "raw_sha256": job["sha256"], "raw_bytes": job["bytes"],
            "license": p["access"].get("license"),
            "small_molecule_tier": rec["tier"], "eligibility_reason": rec["why"],
            "status": "ok" if not issues else "needs_review",
            "issues": issues,
        })

    cats: dict[str, int] = {}
    for pp in papers:
        cats[pp["category"]] = cats.get(pp["category"], 0) + 1
    corpus = {
        "dataset": "GLP-1R prediction benchmark - pipeline B (Europe PMC newest-500 pull)",
        "built_at": built_at,
        "source": "Europe PMC REST, full-text JATS XML",
        "discovery_runs": discovery_runs(manifest),
        "selection_rule": {k: v for k, v in load_eligibility().items() if k not in ("include", "notable_exclusions")},
        "notable_exclusions": load_eligibility()["notable_exclusions"],
        "excluded_counts": reasons,
        "category_counts": cats,
        "n_papers": len(papers),
        "splitter_version": SPLITTER_VERSION,
        "token_count_method": TOKEN_METHOD,
        "split_note": "split = 'unassigned': dev/sealed to be assigned after merging with the teammate corpus",
        "papers": papers,
    }
    write_json(OUT / "corpus_frozen.json", corpus)
    digest = sha256_bytes((OUT / "corpus_frozen.json").read_bytes())
    (OUT / "corpus_frozen.sha256").write_text(f"{digest}  corpus_frozen.json\n", encoding="utf-8")
    if skipped_missing:
        print(f"NOTE: {len(skipped_missing)} paper(s) have no local XML and were skipped. To fetch:\n"
              f"  python -m glp1r_bench.download --only config/restricted_licence_papers.txt\n"
              f"  python -m glp1r_bench.build_dataset")
    return {"n_papers": len(papers), "skipped_no_local_xml": len(skipped_missing),
            "category_counts": cats, "excluded_counts": reasons,
            "needs_review": [pp["paper_id"] for pp in papers if pp["status"] != "ok"],
            "corpus_sha256": digest}


# ------------------------------------------------------------------ verify

def verify() -> list[str]:
    errs = []
    cf = OUT / "corpus_frozen.json"
    want = (OUT / "corpus_frozen.sha256").read_text(encoding="utf-8").split()[0]
    if sha256_bytes(cf.read_bytes()) != want:
        return ["corpus_frozen.json sha256 mismatch: refusing to continue"]
    corpus = json.loads(cf.read_text(encoding="utf-8"))
    ids = {p["paper_id"] for p in corpus["papers"]}

    # A published clone legitimately ships only the papers whose licence allows it. Absent
    # papers are fine when they are exactly the ones on the restricted list; anything else
    # absent is a real error. Present papers are verified normally.
    restricted_file = ROOT / "config" / "restricted_licence_papers.txt"
    restricted = {l.strip() for l in restricted_file.read_text(encoding="utf-8").splitlines()
                  if l.strip()} if restricted_file.exists() else set()
    present = {f.stem for f in (OUT / "raw").glob("*.xml")}
    absent = ids - present
    unexpected = absent - restricted
    if unexpected:
        errs.append(f"raw/: {len(unexpected)} paper(s) missing and NOT on the restricted list: "
                    f"{sorted(unexpected)[:5]}{'...' if len(unexpected) > 5 else ''}")
    if absent:
        print(f"NOTE: {len(absent)} of {len(ids)} papers have no local text (restricted licence). "
              f"To fetch them:\n"
              f"  python -m glp1r_bench.download --only config/restricted_licence_papers.txt\n"
              f"  python -m glp1r_bench.build_dataset")
    for sub, ext in (("raw", ".xml"), ("context", ".json"), ("answers", ".json"), ("audit", ".log")):
        have = {f.name[: -len(ext)] for f in (OUT / sub).glob("*" + ext)}
        if have != present:
            errs.append(f"{sub}/: files {sorted(have ^ present)} do not match the papers present")
    for p in corpus["papers"]:
        pid = p["paper_id"]
        if pid not in present:
            continue
        if sha256_bytes((OUT / "raw" / f"{pid}.xml").read_bytes()) != p["raw_sha256"]:
            errs.append(f"{pid}: raw sha256 mismatch")
        ctx = json.loads((OUT / "context" / f"{pid}.json").read_text(encoding="utf-8"))
        if list(ctx) != CONTEXT_KEYS:
            errs.append(f"{pid}: context keys {list(ctx)} != spec")
        if set(ctx["sections"]) != {"introduction", "methods"}:
            errs.append(f"{pid}: context.sections keys {list(ctx['sections'])}")
        blob = json.dumps(ctx).lower()
        for forbidden in ("source_sections", "primary_finding", "supplementary-material", "<abstract"):
            if forbidden in blob:
                errs.append(f"{pid}: context contains forbidden token {forbidden!r}")
        ans = json.loads((OUT / "answers" / f"{pid}.json").read_text(encoding="utf-8"))
        if list(ans) != ANSWER_KEYS:
            errs.append(f"{pid}: answers keys {list(ans)} != spec")
        body = {k: v for k, v in ans.items() if k != "sha256"}
        if canonical_sha(body) != ans["sha256"]:
            errs.append(f"{pid}: answers sha256 mismatch")
    return errs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args(argv)
    if not a.verify:
        print(json.dumps(build(), indent=2))
    errs = verify()
    print("VERIFY:", "OK" if not errs else f"{len(errs)} problem(s)")
    for e in errs:
        print("  -", e)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
