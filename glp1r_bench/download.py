"""Stage 1b: download full-text JATS XML for manifest papers and verify it.

Usage:
    python -m glp1r_bench.download            # resume: fetch anything not yet done
    python -m glp1r_bench.download --limit 20 # only the first N eligible papers
    python -m glp1r_bench.download --force    # re-fetch even completed papers

A download is marked successful only when the response parses as an XML document
whose root element is <article> and which contains a non-trivial <body>. HTTP 200
alone is not success. Original bytes are stored unchanged in data/raw/<paper_id>.xml
with a SHA-256 hash in the manifest job record. Failures keep their error text.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from lxml import etree

from .common import (
    AUDIT_DIR, RAW_DIR, ROOT, HttpError, http_get, load_config, manifest_path,
    thread_session, now_iso, read_jsonl, sha256_bytes, write_bytes_atomic, write_jsonl_atomic,
)
from .discover import excluded_types

MIN_BODY_CHARS = 2000  # below this the "full text" is effectively abstract-only
TERMINAL_OK = {"downloaded", "no_body"}

_PARSER = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False,
                          huge_tree=False, recover=False)


def _local(tag) -> str:
    return etree.QName(tag).localname if isinstance(tag, str) else ""


def validate_article(data: bytes) -> dict:
    """Return a validation report for a fullTextXML response body."""
    head = data[:300].lstrip()
    if head.startswith(b"{") or head.startswith(b"["):
        return {"ok": False, "reason": "json_error_body", "detail": data[:300].decode("utf-8", "replace")}
    try:
        root = etree.fromstring(data, _PARSER)
    except etree.XMLSyntaxError as e:
        return {"ok": False, "reason": "malformed_xml", "detail": str(e)[:300]}
    if _local(root.tag) != "article":
        return {"ok": False, "reason": "root_not_article", "detail": _local(root.tag)}
    body = root.find(".//body")
    body_chars = len("".join(body.itertext()).strip()) if body is not None else 0
    lic = root.find(".//permissions/license")
    lic_text = None
    if lic is not None:
        lic_text = lic.get("{http://www.w3.org/1999/xlink}href") or " ".join(
            "".join(lic.itertext()).split())[:300]
    report = {
        "article_type": root.get("article-type"),
        "body_chars": body_chars,
        "n_sections": len(body.findall(".//sec")) if body is not None else 0,
        "n_tables": len(root.findall(".//table-wrap")),
        "n_figures": len(root.findall(".//fig")),
        "n_supplementary": len(root.findall(".//supplementary-material")),
        "license": lic_text,
    }
    if body_chars < MIN_BODY_CHARS:
        return {"ok": False, "reason": "no_body", **report}
    return {"ok": True, "reason": None, **report}


def plan(manifest: list[dict], cfg: dict, force: bool) -> tuple[list[dict], dict]:
    """Decide which papers to fetch; mark skipped papers in place."""
    todo, counts = [], {"skipped_metadata": 0, "no_pmcid": 0, "already_done": 0}
    for p in manifest:
        flags = p["metadata_flags"]
        # Re-apply the current config's exclusion list so config edits take effect.
        flags["excluded_pub_types"] = excluded_types(p["pub_types"], cfg)
        flags["metadata_excluded"] = bool(flags["excluded_pub_types"])
        if cfg["download"]["skip_metadata_excluded"] and flags["metadata_excluded"]:
            p["status"] = "skipped_metadata"
            counts["skipped_metadata"] += 1
            continue
        if not p["source_ids"].get("pmcid"):
            p["status"] = "no_pmcid"
            counts["no_pmcid"] += 1
            continue
        job = p["jobs"].get("download") or {}
        raw = ROOT / job["output"] if job.get("output") else None
        if (not force and job.get("status") in TERMINAL_OK and raw and raw.exists()
                and sha256_bytes(raw.read_bytes()) == job.get("sha256")):
            counts["already_done"] += 1
            continue
        todo.append(p)
    return todo, counts


def fetch_one(p: dict, cfg: dict) -> dict:
    pmcid = p["source_ids"]["pmcid"]
    url = cfg["europepmc"]["fulltext_url_template"].format(pmcid=pmcid)
    prev = p["jobs"].get("download") or {}
    job = {
        "stage": "download", "input_hash": sha256_bytes(url.encode())[:16],
        "config_version": cfg["_config_version"], "url": url,
        "started_at": now_iso(), "attempts": 0,
        "attempts_total": prev.get("attempts_total", 0),
        "status": "running", "output": None, "sha256": None, "bytes": None,
        "error": None, "validation": None,
    }
    try:
        resp, attempts = http_get(thread_session(cfg), url, cfg)
        job["attempts"] = attempts
        data = resp.content
        v = validate_article(data)
        job["validation"] = v
        if v["ok"] or v["reason"] == "no_body":
            out = RAW_DIR / f"{p['paper_id']}.xml"
            write_bytes_atomic(out, data)
            job.update(output=out.relative_to(ROOT).as_posix(), sha256=sha256_bytes(data),
                       bytes=len(data), status="downloaded" if v["ok"] else "no_body")
        else:
            job.update(status="download_failed", error=f"{v['reason']}: {v.get('detail', '')}"[:500])
    except HttpError as e:
        job.update(status="download_failed", attempts=e.attempts, error=str(e)[:500])
    except Exception as e:  # never let an unexpected error look like success
        job.update(status="download_failed", error=f"{type(e).__name__}: {e}"[:500])
    job["attempts_total"] += job["attempts"]
    job["finished_at"] = now_iso()
    return job


def run_download(cfg: dict, limit: int | None = None, force: bool = False,
                 only: set[str] | None = None) -> dict:
    manifest = read_jsonl(manifest_path())
    if not manifest:
        raise SystemExit("manifest is empty: run `python -m glp1r_bench.discover` first")
    todo, counts = plan(manifest, cfg, force)
    if only is not None:  # restrict to a screened shortlist (PMCIDs)
        todo = [p for p in todo if p["source_ids"]["pmcid"] in only]
        counts["restricted_to_list"] = len(only)
    if limit is not None:
        todo = todo[:limit]
    by_id = {p["paper_id"]: p for p in manifest}
    results = {"downloaded": 0, "no_body": 0, "download_failed": 0}
    done_since_save = 0
    print(f"fetching {len(todo)} papers with concurrency {cfg['http']['concurrency']}", flush=True)
    with ThreadPoolExecutor(max_workers=cfg["http"]["concurrency"]) as ex:
        futs = {ex.submit(fetch_one, p, cfg): p["paper_id"] for p in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            pid = futs[fut]
            job = fut.result()
            by_id[pid]["jobs"]["download"] = job
            by_id[pid]["status"] = job["status"]
            results[job["status"]] += 1
            print(f"  [{i}/{len(todo)}] {pid} {by_id[pid]['source_ids']['pmcid']} -> {job['status']}"
                  + (f" ({job['error'][:80]})" if job["error"] else ""), flush=True)
            done_since_save += 1
            if done_since_save >= 10:  # periodic checkpoint so a crash loses little
                write_jsonl_atomic(manifest_path(), manifest)
                done_since_save = 0
    write_jsonl_atomic(manifest_path(), manifest)

    status_counts: dict[str, int] = {}
    for p in manifest:
        status_counts[p["status"]] = status_counts.get(p["status"], 0) + 1
    summary = {"finished_at": now_iso(), "config_version": cfg["_config_version"],
               "attempted_this_run": len(todo), "this_run": results, "plan": counts,
               "manifest_status_counts": status_counts}
    out = AUDIT_DIR / "download" / f"summary_{summary['finished_at'].replace(':', '')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", metavar="FILE", help="text file with one PMCID per line; download only these")
    a = ap.parse_args(argv)
    only = None
    if a.only:
        only = {l.strip() for l in open(a.only, encoding="utf-8") if l.strip()}
    print(json.dumps(run_download(load_config(), limit=a.limit, force=a.force, only=only), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
