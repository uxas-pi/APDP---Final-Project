#!/usr/bin/env python3
"""dataset_sha256 of a context directory, with no third-party imports.

    python3 scripts/dataset_digest.py dataset/context
    python3 scripts/dataset_digest.py dataset/context --expect 54f7809b...

The same digest metrics.manifest.dataset_sha256 writes into every manifest
(tests/test_cluster_setup.py checks they agree). Usable before the venv exists,
e.g. by scripts/slurm/build_context.sbatch, to prove a freshly built corpus is
the team's corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys

TEAM_DATASET_SHA256 = "54f7809be451e1d09f747aab7f5c5c289410696fda3455102a9e1a1286d7c203"


def dataset_sha256(context_dir: str | pathlib.Path) -> str:
    d = pathlib.Path(context_dir)
    files = sorted(d.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no context files in {d}")
    h = hashlib.sha256()
    for f in files:
        # Line endings normalised, as in metrics.manifest.normalised_digest.
        digest = hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        h.update(f"{f.name}:{digest}\n".encode())
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("context_dir")
    ap.add_argument("--expect", nargs="?", const=TEAM_DATASET_SHA256, default=None,
                    help="exit 1 unless the digest equals this (default: the team's)")
    a = ap.parse_args(argv)
    n = len(list(pathlib.Path(a.context_dir).glob("*.json")))
    got = dataset_sha256(a.context_dir)
    print(f"{n} context files, dataset_sha256 {got}")
    if a.expect and got != a.expect:
        print(f"MISMATCH: expected {a.expect}")
        return 1
    if a.expect:
        print("matches the team's dataset")
    return 0


if __name__ == "__main__":
    sys.exit(main())
