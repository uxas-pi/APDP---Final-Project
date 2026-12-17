"""
The LLM judge. Two kinds of call, each answering one narrow question:

  grade()   free-text slots: does this predicted value say the same thing as
            the reference? Scale 0 (wrong or absent), 1 (partly right),
            2 (right), reported as 0, 0.5, 1.0.
  match()   list slots: which predicted items state the same finding as which
            reference items? Returns one-to-one index pairs; score.py turns
            them into F1.

The judge sees the reference, the evidence text the reference came from, and
the prediction. It never sees the paper's context, an agent's reasoning, or
any other slot.

Model: MUST be a different family from the agents (config scoring.judge.model;
preflight checks) and, while the key is a model draft written by Claude, not a
Claude model either -- otherwise the key's author is also grading. Served by
vLLM over the OpenAI API at temperature 0.

The judge is never run against a real model on the laptop. MockJudge stands
in for it in tests and in `run_judge.py --mock-judge`.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from core.types import FREE_TEXT_SLOTS, LIST_SLOTS

from .compare import exact_pairs, normalise, one_to_one

SCALE_MAX = 2

# Evidence is the paper's discussion + conclusions (scoring/loader.py). Median
# ~7,900 chars, longest ~20,400, so 24,000 fits every paper seen so far. At
# ~3.5 chars/token that is ~7,000 tokens: judge.sbatch serves the judge with
# --max-model-len 16384 to leave room for the prompt, the items and the reply.
MAX_EVIDENCE_CHARS = 24_000

# ------------------------------------------------------------------ the prompt
# TEAM INPUT NEEDED: one line per free-text and list slot saying what the slot
# means. tests/test_scoring.py fails if a slot has none, so a schema change
# cannot silently fall back to a vague prompt.

SLOT_GUIDANCE = {
    "primary_finding": "the main result the paper reports",
    "mechanism_proposed": "the biological or chemical mechanism the authors "
                          "propose to explain their result",
    "authors_stated_limitation": "a limitation of the study that the authors "
                                 "themselves state, such as what the evidence "
                                 "does not yet show or what work is still needed",
    "null_or_negative_results": "results the authors report as null, negative, "
                                "absent or not statistically significant",
}

SYSTEM = (
    "You are grading predictions about the findings of published biomedical "
    "research papers. You compare a prediction against the reference answer "
    "taken from the paper. Judge meaning, not wording: a paraphrase that makes "
    "the same claim is correct. A prediction that is vaguer than the reference, "
    "or gets the direction or the key entity wrong, is not. Do not reward a "
    "prediction for being plausible; reward it only for matching what this "
    "paper reported."
)

GRADE_TEMPLATE = """\
Slot: {slot} -- {guidance}

Reference answer (from the paper):
{reference}

Supporting text from the paper:
<<<
{evidence}
>>>

Predicted answer:
{predicted}

Score the predicted answer:
  2 = states the same claim as the reference
  1 = partly right: the right general idea, but missing or misstating an
      important part
  0 = wrong, contradicts the reference, or says nothing specific

Give one sentence of justification, then on the last line exactly:
SCORE: <0, 1 or 2>"""

MATCH_TEMPLATE = """\
Slot: {slot} -- {guidance}

Reference items (from the paper):
{reference}

Supporting text from the paper:
<<<
{evidence}
>>>

Predicted items:
{predicted}

Pair each predicted item with the reference item that states the same finding:
the same measurement or entity, with the same null or negative result. Wording
may differ. Each P and each R may appear in at most one pair. Leave unpaired
any item with no same-meaning counterpart; do not pair items that are merely
on a related topic.

List the pairs with a few words of justification each, then on the last line
exactly one of:
MATCHES: P1=R2, P3=R1
MATCHES: none"""


def clip(text: str, limit: int = MAX_EVIDENCE_CHARS) -> str:
    """Keep the start and the end: a discussion's conclusion sits at the end."""
    text = text.strip() or "(none provided)"
    if len(text) <= limit:
        return text
    head = (limit * 2) // 3
    return text[:head] + "\n[...middle omitted...]\n" + text[-(limit - head):]


def _guidance(slot: str) -> str:
    if slot not in SLOT_GUIDANCE:
        raise KeyError(f"no judge guidance for slot {slot!r}; add it to SLOT_GUIDANCE")
    return SLOT_GUIDANCE[slot]


def build_messages(slot: str, predicted: str, reference: str, evidence: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": GRADE_TEMPLATE.format(
            slot=slot, guidance=_guidance(slot), reference=reference.strip(),
            evidence=clip(evidence), predicted=predicted.strip() or "(empty)")},
    ]


def build_match_messages(slot: str, predicted: list[str], reference: list[str],
                         evidence: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": MATCH_TEMPLATE.format(
            slot=slot, guidance=_guidance(slot), evidence=clip(evidence),
            reference="\n".join(f"R{j + 1}. {r.strip()}" for j, r in enumerate(reference)),
            predicted="\n".join(f"P{i + 1}. {p.strip()}" for i, p in enumerate(predicted)))},
    ]


_SCORE = re.compile(r"SCORE:\s*\**\s*([0-9])\b", re.IGNORECASE)
_MATCHES = re.compile(r"MATCHES:\s*\**\s*(.*)", re.IGNORECASE)
_PAIR = re.compile(r"P\s*(\d+)\s*[=:\-]+\s*R\s*(\d+)", re.IGNORECASE)


def parse_score(text: str) -> int | None:
    """The LAST 'SCORE: n' in the reply, if n is on the scale; else None."""
    hits = _SCORE.findall(text or "")
    if not hits:
        return None
    s = int(hits[-1])
    return s if 0 <= s <= SCALE_MAX else None


def parse_matches(text: str, n_pred: int, n_ref: int) -> list[tuple[int, int]] | None:
    """The LAST 'MATCHES:' line as 0-based one-to-one (pred, ref) pairs.
    [] for 'none'. None if absent, garbled, or naming an item that does not
    exist -- an invented index means the judge misread the lists."""
    hits = _MATCHES.findall(text or "")
    if not hits:
        return None
    line = hits[-1].strip().strip("*").strip()
    if line.lower().startswith("none"):
        return []
    found = _PAIR.findall(line)
    if not found:
        return None
    pairs = [(int(p) - 1, int(r) - 1) for p, r in found]
    if any(not (0 <= i < n_pred and 0 <= j < n_ref) for i, j in pairs):
        return None
    return one_to_one(pairs)


# ------------------------------------------------------------------ the judge

@dataclass
class Verdict:
    score: float | None = None               # grade(): in [0, 1]
    pairs: list[tuple[int, int]] | None = None  # match(): 0-based index pairs
    raw: str = ""
    attempts: int = 1
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    error: str | None = None

    @property
    def failed(self) -> bool:
        return self.score is None and self.pairs is None


@runtime_checkable
class Judge(Protocol):
    name: str

    async def grade(self, slot: str, predicted: str, reference: str,
                    evidence: str, seed: int) -> Verdict: ...

    async def match(self, slot: str, predicted: list[str], reference: list[str],
                    evidence: str, seed: int) -> Verdict: ...


class MockJudge:
    """Deterministic stand-in: same-after-normalisation counts as same
    meaning. Builds the real prompts, so a missing SLOT_GUIDANCE entry fails
    in mock runs too."""

    name = "mock"

    async def grade(self, slot, predicted, reference, evidence, seed) -> Verdict:
        build_messages(slot, predicted, reference, evidence)
        hit = bool(normalise(predicted)) and normalise(predicted) == normalise(reference)
        s = SCALE_MAX if hit else 0
        return Verdict(score=s / SCALE_MAX, raw=f"mock\nSCORE: {s}")

    async def match(self, slot, predicted, reference, evidence, seed) -> Verdict:
        build_match_messages(slot, predicted, reference, evidence)
        pairs = exact_pairs(predicted, reference)
        line = ", ".join(f"P{i + 1}=R{j + 1}" for i, j in pairs) or "none"
        return Verdict(pairs=pairs, raw=f"mock\nMATCHES: {line}")


class OpenAICompatibleJudge:
    """The real judge: any OpenAI-compatible server (vLLM on the cluster).
    Retries on a transport error or an unparseable reply; after max_attempts
    the verdict is a recorded failure, never a silent zero."""

    def __init__(self, model: str, base_url: str, *, temperature: float = 0.0,
                 max_tokens: int = 384, max_attempts: int = 3, timeout_s: float = 120.0):
        from openai import AsyncOpenAI  # only needed on the cluster

        self.name = model
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_attempts = max_attempts
        self.client = AsyncOpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout_s)

    async def grade(self, slot, predicted, reference, evidence, seed) -> Verdict:
        def accept(v: Verdict, text: str) -> bool:
            s = parse_score(text)
            if s is not None:
                v.score = s / SCALE_MAX
            return s is not None
        return await self._call(build_messages(slot, predicted, reference, evidence), seed, accept)

    async def match(self, slot, predicted, reference, evidence, seed) -> Verdict:
        def accept(v: Verdict, text: str) -> bool:
            pairs = parse_matches(text, len(predicted), len(reference))
            if pairs is not None:
                v.pairs = pairs
            return pairs is not None
        return await self._call(
            build_match_messages(slot, predicted, reference, evidence), seed, accept)

    async def _call(self, messages: list[dict], seed: int,
                    accept: Callable[[Verdict, str], bool]) -> Verdict:
        v = Verdict(attempts=0)
        t0 = time.perf_counter()
        for _ in range(self.max_attempts):
            v.attempts += 1
            try:
                resp = await self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=self.temperature,
                    max_tokens=self.max_tokens, seed=seed)
            except Exception as e:  # noqa: BLE001 -- record and retry
                v.error = f"{type(e).__name__}: {e}"[:300]
                continue
            if resp.usage:
                v.prompt_tokens += resp.usage.prompt_tokens or 0
                v.completion_tokens += resp.usage.completion_tokens or 0
            v.raw = resp.choices[0].message.content or ""
            if accept(v, v.raw):
                v.error = None
                break
            v.error = "unparseable judge reply"
        v.latency_ms = (time.perf_counter() - t0) * 1000
        return v


def check_guidance() -> list[str]:
    """Judged slots (free text and lists) with no guidance. Empty = complete."""
    return [s for s in FREE_TEXT_SLOTS + LIST_SLOTS if s not in SLOT_GUIDANCE]
