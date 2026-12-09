"""
Stage 0 -- the leakage guard. The ONLY way agent code gets a paper.

    load_context(paper_id) -> PaperContext

An ALLOWLIST, not a denylist: the requested path is resolved and must sit
inside CONTEXT_DIR. This module never names any other dataset directory, so
there is nothing here to get wrong, and a traversal such as "../<anywhere>/X"
is refused for free. Symlinks are resolved before the check, so a link inside
the context directory that points elsewhere is refused too.

Three independent refusals, in order:
  1. the id must look like a paper id (no separators, no dots-only, no NUL);
  2. the resolved path must be inside CONTEXT_DIR;
  3. the file must be exactly the shape a context file has. A file holding
     anything else (extra sections, an answer slot) is rejected rather than
     passed through, so a mis-copied file cannot reach an agent.

The scoring side has its own loader. Nothing may import both.

SETUP. The loader reads scaling/dataset/context/ (gitignored). Put the dataset's
context files there by copying them, or by linking the repo's dataset/context
folder (run from the repo root, after making scaling/dataset):

    Mac / Linux:  mkdir -p scaling/dataset && ln -s ../../dataset/context scaling/dataset/context
    Windows:      mkdir scaling\\dataset & cmd /c mklink /J scaling\\dataset\\context dataset\\context

A clone ships only 61 of the 97 papers. Rebuild the other 36 first (see the
dataset README), or dataset_sha256 will not match your teammates' and the
merge will refuse your runs.
"""

from __future__ import annotations

import json
import pathlib
import re

from core.types import PaperContext

ROOT = pathlib.Path(__file__).resolve().parent.parent
CONTEXT_DIR = (ROOT / "dataset" / "context").resolve()

# PMC ids today; the pattern is deliberately a little wider so fixtures work,
# but it has no "/" and no "\\" and cannot be ".." or ".".
_PAPER_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

# Exactly what the dataset builder writes (dataset CLAUDE.md, "context/").
EXPECTED_KEYS = (
    "paper_id", "pmid", "category", "year", "split", "sections",
    "stated_objective", "experimental_units", "measurements_taken",
    "token_count", "redaction_version",
)
EXPECTED_SECTIONS = ("introduction", "methods")
CATEGORIES = ("in_vivo", "cell_mech", "structural", "clinical")


class ContextLoadError(ValueError):
    """The paper id is unsafe, the file is missing, or the file is malformed."""


def set_context_dir(path: str | pathlib.Path) -> pathlib.Path:
    """Point the loader at a different context directory, for a run script's
    --context-dir (on the cluster the files live under ~/glp1r-scaling).

    The allowlist moves with it and stays an allowlist: ids still cannot
    resolve outside the directory, and every file must still be exactly a
    context file. A directory of answer keys therefore fails on the first
    load even if someone points the loader at it; directories NAMED like the
    answer side are refused here, before anything is read.
    """
    global CONTEXT_DIR
    p = pathlib.Path(path).expanduser().resolve()
    if p.name in {"answers", "keys"}:
        raise ContextLoadError(f"refusing to load agent context from {p}")
    if not p.is_dir():
        raise ContextLoadError(f"context directory {p} does not exist")
    CONTEXT_DIR = p
    return p


def context_path(paper_id: str) -> pathlib.Path:
    """Resolve a paper id to a file inside CONTEXT_DIR, or raise."""
    if not isinstance(paper_id, str) or not _PAPER_ID.match(paper_id):
        raise ContextLoadError(f"invalid paper id {paper_id!r}")
    path = (CONTEXT_DIR / f"{paper_id}.json").resolve()
    if not path.is_relative_to(CONTEXT_DIR):
        raise ContextLoadError(f"{paper_id!r} resolves outside the context directory")
    return path


def _count_words(sections: dict[str, str]) -> int:
    return sum(len(text.split()) for text in sections.values())


def load_context(paper_id: str) -> PaperContext:
    """Load one paper's agent-visible context. Raises ContextLoadError."""
    path = context_path(paper_id)
    if not path.is_file():
        raise ContextLoadError(f"no context file for {paper_id}")
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise ContextLoadError(f"{path.name}: unreadable: {e}") from e

    if not isinstance(d, dict) or tuple(d) != EXPECTED_KEYS:
        got = list(d) if isinstance(d, dict) else type(d).__name__
        raise ContextLoadError(f"{path.name}: keys {got} are not a context file's keys")
    if d["paper_id"] != paper_id:
        raise ContextLoadError(f"{path.name} says paper_id {d['paper_id']!r}")

    sections = d["sections"]
    if not isinstance(sections, dict) or tuple(sections) != EXPECTED_SECTIONS:
        raise ContextLoadError(f"{path.name}: sections must be exactly {EXPECTED_SECTIONS}")
    if not all(isinstance(v, str) for v in sections.values()):
        raise ContextLoadError(f"{path.name}: every section must be text")
    if d["category"] not in CATEGORIES:
        raise ContextLoadError(f"{path.name}: unknown category {d['category']!r}")
    year = d["year"]
    if year is not None and (isinstance(year, bool) or not isinstance(year, int)):
        raise ContextLoadError(f"{path.name}: year must be an integer or null")

    objective, units, measured = d["stated_objective"], d["experimental_units"], d["measurements_taken"]
    for name, v in (("stated_objective", objective), ("experimental_units", units)):
        if v is not None and not isinstance(v, str):
            raise ContextLoadError(f"{path.name}: {name} must be text or null")
    if measured is None:
        measured = []
    if not isinstance(measured, list) or not all(isinstance(x, str) for x in measured):
        raise ContextLoadError(f"{path.name}: measurements_taken must be a list of text")

    return PaperContext(
        paper_id=paper_id,
        category=d["category"],
        year=year,
        sections=dict(sections),
        word_count=_count_words(sections),
        stated_objective=objective,
        experimental_units=units,
        measurements_taken=tuple(measured),
    )
