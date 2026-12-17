#!/usr/bin/env python3
"""
Hash the shared set.

Three people are building in parallel. These files must be byte-identical
across all three, or a topology comparison compares prompts instead of graphs.
The digest goes into every manifest as `core_sha256`, and merge_results.py
refuses to combine runs whose digests disagree.

    python scripts/core_hash.py              # print the digest
    python scripts/core_hash.py --verbose    # per-file digests, to find drift
    python scripts/core_hash.py --expect <d> # exit 1 if it does not match
"""

import argparse
import hashlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

# The shared set. Narrow on purpose: these are the files that can reach the
# numbers. Everything else -- logging, helpers, file layout, your own plots --
# you write however you like.
#
# orchestration/runner.py joined on 2026-12-09. It decides what each agent is
# shown on an edge (both artifacts), what the cell's answer is (the aggregate
# of every node), what is checkpointed and retried, and what is counted. Two
# copies that differ there produce different numbers under the same prompt,
# and before this nothing would have caught it at merge.
#
# config/dev_papers.txt joined the same day: the 10 dev papers. A different
# list would make three people's dev numbers incomparable.
SHARED_FILES = (
    "core/types.py",
    "agents/prompt.py",
    "agents/schema.py",
    "orchestration/aggregate.py",
    "orchestration/runner.py",
    "config/experiment.yaml",
    "config/dev_papers.txt",
)


def file_digest(path: pathlib.Path) -> str:
    # Normalise line endings so a Windows checkout does not read as drift.
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def core_hash(verbose: bool = False) -> tuple[str, list[str]]:
    h = hashlib.sha256()
    missing = []
    for rel in SHARED_FILES:
        p = ROOT / rel
        if not p.exists():
            missing.append(rel)
            h.update(f"{rel}:MISSING".encode())
            if verbose:
                print(f"  {'(missing)':<64}  {rel}")
            continue
        d = file_digest(p)
        h.update(f"{rel}:{d}".encode())
        if verbose:
            print(f"  {d}  {rel}")
    return h.hexdigest(), missing


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", "-v", action="store_true")
    ap.add_argument("--expect", help="fail if the digest differs from this")
    args = ap.parse_args()

    if args.verbose:
        print("shared set:")
    digest, missing = core_hash(args.verbose)

    if args.verbose:
        print()
    print(f"core_sha256: {digest}")

    if missing:
        print(f"\nWARNING: {len(missing)} shared file(s) not yet written:")
        for m in missing:
            print(f"  - {m}")
        print("The digest is still stable, but it will change as these land.")

    if args.expect:
        if digest != args.expect:
            print(f"\nMISMATCH\n  expected {args.expect}\n  got      {digest}")
            print("\nSomeone's shared set differs. Run with --verbose on both")
            print("machines and compare per-file digests to find which one.")
            return 1
        print("matches expected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
