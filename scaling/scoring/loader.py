"""
The only way scoring code gets an answer key.

The mirror of agents/loader.py: an ALLOWLIST. The requested path is resolved
and must sit inside the keys directory, so a paper id like "../context/PMC1"
is refused. Nothing under agents/, topologies/ or orchestration/ may import
this module (tests/test_leakage_guard.py checks).

KEY FILES ARE THE DATASET'S OWN answers/<paper_id>.json, unchanged. The
slot names in core/types.py are the dataset's, so no conversion step exists
to drift. The keys directory holds copies of those files: locally
`--keys ../dataset/answers`; on the cluster they are rsynced into
dataset/keys/ only for Phase 2 (sweep.sbatch refuses to start if either
dataset/keys/ or dataset/answers/ is present during inference).

    {
      "paper_id": "PMC123",
      "slots":    { <exactly the slots in core.types.ALL_SLOTS> },

      "source_sections": { "results": ..., "discussion": ...,
                           "conclusions": ..., "unclassified": ... }
      -- or, for test fixtures --
      "evidence": "text"  or  { "<slot>": "text", ... },

      "annotator": "who wrote the slots",          optional
      "agreement_checked": false                   optional, default false
      ...                                          other fields are ignored
    }

Slot VALUES are validated against the vocabularies in core/types.py: a typo
in data/annotations.jsonl would otherwise silently score every agent wrong
on that slot, and an unannotated paper (all slots null) would score as if
it had a key.

EVIDENCE is what the LLM judge sees alongside the key. From source_sections
it is the discussion + conclusions: they restate the findings in prose and fit
the judge's context (median ~7,900 chars). Papers with neither fall back to
results + unclassified.

KEY STATUS. A key counts as human-verified only if agreement_checked is true:
two humans annotated independently and their agreement was measured
(dataset CLAUDE.md, rule 5). Today every key is a MODEL DRAFT, and every
score.json records that, so a draft-based score cannot pass as a benchmark
score.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import typing
from dataclasses import dataclass, field

from core.types import (
    ALL_SLOTS, CATEGORICAL_SLOTS, FREE_TEXT_SLOTS, LIST_SLOTS, SlotPrediction,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
KEYS_DIR = ROOT / "dataset" / "keys"

_PAPER_ID = re.compile(r"^[A-Za-z0-9_.-]+$")

PRIMARY_EVIDENCE = ("discussion", "conclusions")
FALLBACK_EVIDENCE = ("results", "unclassified")


class KeyLoadError(ValueError):
    """A key that is missing, outside the keys directory, or malformed."""


@dataclass(frozen=True)
class Key:
    paper_id: str
    slots: SlotPrediction
    evidence: dict[str, str] = field(default_factory=dict)
    sha256: str = ""
    annotator: str | None = None
    agreement_checked: bool = False

    @property
    def human_verified(self) -> bool:
        return self.agreement_checked is True

    def evidence_for(self, slot: str) -> str:
        return self.evidence.get(slot, "")


def evidence_from_sections(sections: dict) -> str:
    """Discussion + conclusions, each under its heading; if both are empty,
    results + unclassified instead."""
    def join(names):
        return "\n\n".join(f"## {n.title()}\n\n{(sections.get(n) or '').strip()}"
                           for n in names if (sections.get(n) or "").strip())
    return join(PRIMARY_EVIDENCE) or join(FALLBACK_EVIDENCE)


def allowed_values(slot: str) -> tuple[str, ...]:
    """A categorical slot's vocabulary, read from the Literal annotation on
    SlotPrediction, so core/types.py stays the only place it is written."""
    hint = typing.get_type_hints(SlotPrediction)[slot]
    return tuple(a for a in typing.get_args(hint) if isinstance(a, str))


def _check_values(slots: dict) -> list[str]:
    problems = []
    for s in CATEGORICAL_SLOTS:
        if slots[s] not in allowed_values(s):
            problems.append(f"{s}={slots[s]!r} is not one of {allowed_values(s)}")
    for s in LIST_SLOTS:
        v = slots[s]
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            problems.append(f"{s} must be a list of strings, got {v!r:.60}")
    for s in FREE_TEXT_SLOTS:
        if slots[s] is not None and not isinstance(slots[s], str):
            problems.append(f"{s} must be text or null")
    if not isinstance(slots.get("primary_finding"), str) or not slots["primary_finding"].strip():
        problems.append("primary_finding is empty: this paper is not annotated")
    return problems


def key_path(paper_id: str, keys_dir: str | os.PathLike = KEYS_DIR) -> pathlib.Path:
    base = pathlib.Path(keys_dir).resolve()
    if not _PAPER_ID.match(paper_id):
        raise KeyLoadError(f"invalid paper id {paper_id!r}")
    path = (base / f"{paper_id}.json").resolve()
    if not path.is_relative_to(base):
        raise KeyLoadError(f"{paper_id!r} resolves outside the keys directory")
    return path


def _evidence(d: dict, name: str) -> dict[str, str]:
    if "source_sections" in d:
        sections = d["source_sections"]
        if not isinstance(sections, dict):
            raise KeyLoadError(f"{name}: source_sections must be a dict")
        text = evidence_from_sections(sections)
        return {s: text for s in ALL_SLOTS}
    ev = d.get("evidence") or {}
    if isinstance(ev, str):
        ev = {s: ev for s in ALL_SLOTS}
    if not isinstance(ev, dict) or not all(isinstance(v, str) for v in ev.values()):
        raise KeyLoadError(f"{name}: evidence must be a string or a dict of strings")
    return dict(ev)


def load_key(paper_id: str, keys_dir: str | os.PathLike = KEYS_DIR) -> Key:
    path = key_path(paper_id, keys_dir)
    if not path.is_file():
        raise KeyLoadError(f"no key for {paper_id} in {pathlib.Path(keys_dir)}")
    raw = path.read_bytes()
    try:
        d = json.loads(raw)
    except json.JSONDecodeError as e:
        raise KeyLoadError(f"{path.name}: not JSON: {e}") from e

    if d.get("paper_id") != paper_id:
        raise KeyLoadError(f"{path.name} says paper_id {d.get('paper_id')!r}")
    slots = d.get("slots") or {}
    if not isinstance(slots, dict):
        raise KeyLoadError(f"{path.name}: slots must be a dict")
    missing = [s for s in ALL_SLOTS if s not in slots]
    extra = [s for s in slots if s not in ALL_SLOTS]
    if missing or extra:
        raise KeyLoadError(f"{path.name}: slots missing {missing}, unexpected {extra}")
    problems = _check_values(slots)
    if problems:
        raise KeyLoadError(f"{path.name}: " + "; ".join(problems))
    pred = SlotPrediction.from_dict({**slots, "reasoning": ""})

    checked = d.get("agreement_checked", False)
    if not isinstance(checked, bool):
        raise KeyLoadError(f"{path.name}: agreement_checked must be true or false")

    return Key(
        paper_id=paper_id,
        slots=pred,
        evidence=_evidence(d, path.name),
        sha256=hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
        annotator=d.get("annotator"),
        agreement_checked=checked,
    )
