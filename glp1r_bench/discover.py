"""Stage 1a: discover candidate GLP-1R papers in Europe PMC and update the manifest.

Usage:
    python -m glp1r_bench.discover                 # new discovery run
    python -m glp1r_bench.discover --resume RUN_ID # continue an interrupted run
    python -m glp1r_bench.discover --max-records N # override the cap for this run

Every run saves the exact query, parameters, timestamps, per-page cursor state and
every returned record under data/audit/discovery/<run_id>/. The run is capped
(config europepmc.max_records) and ordered (config europepmc.sort); summary.json
records both, so a capped run is never described as the full population.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

from .common import (
    AUDIT_DIR, MANIFEST_PATH, append_jsonl, http_get, load_config, make_session,
    now_iso, read_jsonl, sha256_bytes, write_jsonl_atomic,
)


# ---------------------------------------------------------------- identifiers

def norm_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    d = doi.strip().lower()
    for p in ("https://doi.org/", "http://doi.org/", "http://dx.doi.org/", "doi:"):
        if d.startswith(p):
            d = d[len(p):]
    return d or None


def norm_pmcid(p: str | None) -> str | None:
    if not p:
        return None
    p = p.strip().upper()
    if not p.startswith("PMC"):
        p = "PMC" + p
    return p if p[3:].isdigit() else None


def norm_pmid(p) -> str | None:
    if p is None:
        return None
    p = str(p).strip()
    return p if p.isdigit() else None


def record_keys(r: dict) -> list[str]:
    """Dedup keys for one Europe PMC result record."""
    keys = []
    if (v := norm_pmcid(r.get("pmcid"))):
        keys.append("pmcid:" + v)
    if (v := norm_pmid(r.get("pmid"))):
        keys.append("pmid:" + v)
    if (v := norm_doi(r.get("doi"))):
        keys.append("doi:" + v)
    if r.get("source") and r.get("id"):
        keys.append(f"epmc:{r['source']}:{r['id']}")
    return keys


def paper_keys(p: dict) -> list[str]:
    keys = []
    for alt in p.get("alt_records", []):
        keys.extend(record_keys(alt))
    return sorted(set(keys))


def make_paper_id(canonical_key: str) -> str:
    return "GLP1R-" + sha256_bytes(canonical_key.encode())[:10]


# ---------------------------------------------------------------- record shaping

def pub_types(r: dict) -> list[str]:
    pt = (r.get("pubTypeList") or {}).get("pubType") or []
    if isinstance(pt, str):
        pt = [pt]
    return list(pt)


def excluded_types(types: list[str], cfg: dict) -> list[str]:
    excl = {x.lower() for x in cfg["metadata_exclude_pub_types"]}
    return sorted({t for t in types if t.lower() in excl})


def metadata_flags(r: dict, cfg: dict) -> dict:
    hits = excluded_types(pub_types(r), cfg)
    return {
        "excluded_pub_types": hits,
        "is_preprint": r.get("source") == "PPR",
        "no_pmcid": norm_pmcid(r.get("pmcid")) is None,
        "metadata_excluded": bool(hits),
    }


def slim(r: dict) -> dict:
    """Fields kept per source record inside the manifest (full record stays in audit)."""
    return {
        "source": r.get("source"), "id": r.get("id"),
        "pmcid": norm_pmcid(r.get("pmcid")), "pmid": norm_pmid(r.get("pmid")),
        "doi": norm_doi(r.get("doi")),
    }


def new_paper(r: dict, cfg: dict, run_id: str, retrieved_at: str) -> dict:
    keys = record_keys(r)
    journal = ((r.get("journalInfo") or {}).get("journal") or {}).get("title")
    return {
        "paper_id": make_paper_id(keys[0]),
        "source_ids": slim(r),
        "alt_records": [slim(r)],
        "title": r.get("title"),
        "pub_year": r.get("pubYear"),
        "first_publication_date": r.get("firstPublicationDate"),
        "journal": journal,
        "pub_types": pub_types(r),
        "access": {
            "is_open_access": r.get("isOpenAccess"),
            "in_epmc": r.get("inEPMC"),
            "in_pmc": r.get("inPMC"),
            "license": r.get("license"),
            "has_suppl": r.get("hasSuppl"),
        },
        "metadata_flags": metadata_flags(r, cfg),
        "discovered_in": [run_id],
        "first_retrieved_at": retrieved_at,
        # filled by later stages
        "study_labels": None,
        "split": None,
        "related_group": None,
        "status": "discovered",
        "jobs": {},
    }


def merge_into_manifest(manifest: list[dict], records: list[dict], cfg: dict,
                        run_id: str, retrieved_at: str) -> tuple[list[dict], dict]:
    """Deduplicate records by PMCID / PMID / DOI / source id against the manifest.

    Linked versions are kept as alt_records (provenance preserved, nothing silently
    discarded). Returns (new manifest, stats).
    """
    by_id = {p["paper_id"]: p for p in manifest}
    index: dict[str, str] = {}
    for p in manifest:
        for k in paper_keys(p):
            index[k] = p["paper_id"]

    stats = {"records_in": len(records), "new_papers": 0, "merged_into_existing": 0,
             "papers_unified": 0, "records_without_keys": 0}
    for r in records:
        keys = record_keys(r)
        if not keys:
            stats["records_without_keys"] += 1
            continue
        hits = sorted({index[k] for k in keys if k in index})
        if not hits:
            p = new_paper(r, cfg, run_id, retrieved_at)
            by_id[p["paper_id"]] = p
            stats["new_papers"] += 1
        else:
            p = by_id[hits[0]]
            # If a record links two existing papers, unify them and record it.
            for other_id in hits[1:]:
                other = by_id.pop(other_id)
                p["alt_records"].extend(other["alt_records"])
                p.setdefault("merged_from", []).append(other_id)
                for k in paper_keys(other):
                    index[k] = p["paper_id"]
                stats["papers_unified"] += 1
            if slim(r) not in p["alt_records"]:
                p["alt_records"].append(slim(r))
            if run_id not in p["discovered_in"]:
                p["discovered_in"].append(run_id)
            # Fill a missing PMCID from a linked record (needed for full text).
            if not p["source_ids"].get("pmcid") and norm_pmcid(r.get("pmcid")):
                p["source_ids"] = slim(r)
                p["metadata_flags"]["no_pmcid"] = False
            stats["merged_into_existing"] += 1
        for k in keys:
            index[k] = p["paper_id"]
    return list(by_id.values()), stats


# ---------------------------------------------------------------- search loop

def run_discovery(cfg: dict, run_id: str | None = None, max_records: int | None = None,
                  session=None, query_name: str | None = None) -> dict:
    e = cfg["europepmc"]
    query = e["query"] if not query_name else e["named_queries"][query_name]
    cap = max_records if max_records is not None else e["max_records"]
    resuming = run_id is not None
    run_id = run_id or ("D" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                        + (f"_{query_name}" if query_name else ""))
    run_dir = AUDIT_DIR / "discovery" / run_id
    qpath, pages_path, recs_path = run_dir / "query.json", run_dir / "pages.jsonl", run_dir / "records.jsonl"

    if resuming:
        if not qpath.exists():
            raise SystemExit(f"cannot resume: {qpath} not found")
        q = json.loads(qpath.read_text(encoding="utf-8"))
        cap = q["max_records"]
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        q = {"run_id": run_id, "started_at": now_iso(), "search_url": e["search_url"],
             "query_name": query_name or "general", "query": query, "sort": e["sort"], "page_size": e["page_size"],
             "result_type": e["result_type"], "max_records": cap,
             "config_version": cfg["_config_version"]}
        qpath.write_text(json.dumps(q, indent=2), encoding="utf-8")

    pages = read_jsonl(pages_path)
    seen = {(r.get("source"), r.get("id")) for r in read_jsonl(recs_path)}
    cursor = pages[-1]["next_cursor"] if pages else "*"
    hit_count = pages[-1]["hit_count"] if pages else None
    exhausted = bool(pages) and pages[-1].get("exhausted", False)
    session = session or make_session(cfg)

    while not exhausted and len(seen) < cap:
        params = {"query": q["query"], "format": "json", "resultType": q["result_type"],
                  "pageSize": q["page_size"], "cursorMark": cursor, "sort": q["sort"]}
        resp, attempts = http_get(session, q["search_url"], cfg, params=params)
        try:
            data = resp.json()
            results = data["resultList"]["result"]
        except (ValueError, KeyError) as err:
            raise RuntimeError(f"unexpected search response on cursor {cursor!r}: {err}")
        hit_count = data.get("hitCount")
        next_cursor = data.get("nextCursorMark")
        added = 0
        for r in results:
            key = (r.get("source"), r.get("id"))
            if key in seen or len(seen) >= cap:
                continue
            append_jsonl(recs_path, r)
            seen.add(key)
            added += 1
        exhausted = (not results) or (not next_cursor) or next_cursor == cursor
        append_jsonl(pages_path, {"cursor": cursor, "next_cursor": next_cursor,
                                  "returned": len(results), "added": added,
                                  "hit_count": hit_count, "attempts": attempts,
                                  "fetched_at": now_iso(), "exhausted": exhausted})
        print(f"  page cursor={cursor[:12]}.. returned={len(results)} total={len(seen)}/{hit_count}",
              flush=True)
        cursor = next_cursor

    records = read_jsonl(recs_path)
    summary = {
        "run_id": run_id, "finished_at": now_iso(), "hit_count": hit_count,
        "records_saved": len(records), "cap": cap, "ordering": q["sort"],
        "capped": (hit_count or 0) > len(records),
        "note": ("Capped sample: first {} records by '{}' out of {} hits. Not the full "
                 "population.".format(len(records), q["sort"], hit_count))
        if (hit_count or 0) > len(records) else "All hits retrieved.",
    }
    manifest = read_jsonl(MANIFEST_PATH)
    manifest, stats = merge_into_manifest(manifest, records, cfg, run_id, q["started_at"])
    write_jsonl_atomic(MANIFEST_PATH, manifest)
    summary["merge"] = stats
    summary["manifest_papers"] = len(manifest)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resume", metavar="RUN_ID")
    ap.add_argument("--max-records", type=int)
    ap.add_argument("--query", metavar="NAME", help="a key of europepmc.named_queries in the config")
    a = ap.parse_args(argv)
    cfg = load_config()
    s = run_discovery(cfg, run_id=a.resume, max_records=a.max_records, query_name=a.query)
    print(json.dumps(s, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
