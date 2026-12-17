"""
Shared test fixtures. They let each of us build and test without waiting for
the others' real code, and they are what lets preflight dry-run with no GPU.

One section per owner (PIPELINE_SPEC.md, "Hour one"):

    mock_context()          Uzayr    -- a canned PaperContext
    MockAgent               Vrishab  -- satisfies Agent, returns a fixed prediction
    mock_predictions(n)     Banu     -- n SlotPredictions with controllable agreement

Everything in Banu's section is driven by the slot constants and the
SlotPrediction annotations in core/types.py. No slot name and no allowed value
is written out here, so if the team changes the schema these mocks follow it
without an edit.
"""

from __future__ import annotations

import random
import typing
from collections.abc import Mapping
from dataclasses import fields

from core.types import (
    ALL_SLOTS,
    CATEGORICAL_SLOTS,
    FREE_TEXT_SLOTS,
    LIST_SLOTS,
    SlotPrediction,
)

# ============================================================== Banu's section

Dissent = typing.Literal["spread", "bloc"]


def categorical_values(slot: str) -> tuple[str, ...]:
    """The allowed values of a categorical slot, read from the Literal type
    annotation on SlotPrediction. Order is the order the Literal declares."""
    hint = typing.get_type_hints(SlotPrediction)[slot]
    values: list[str] = []

    def collect(t) -> None:
        if typing.get_origin(t) is typing.Literal:
            values.extend(a for a in typing.get_args(t) if isinstance(a, str))
        else:  # unions such as Direction | None
            for a in typing.get_args(t):
                collect(a)

    collect(hint)
    if len(values) < 2:
        raise TypeError(
            f"categorical slot {slot!r} needs a Literal with at least two values "
            f"to mock agreement and dissent; got {hint!r}")
    return tuple(values)


def _consensus_value(slot: str):
    if slot in CATEGORICAL_SLOTS:
        return categorical_values(slot)[0]
    if slot in FREE_TEXT_SLOTS:
        return f"consensus {slot}"
    if slot in LIST_SLOTS:
        return (f"consensus {slot} item 1", f"consensus {slot} item 2")
    raise KeyError(slot)


def _dissent_value(slot: str, j: int, dissent: Dissent):
    """Value for the j-th dissenting agent (j counts dissenters only).

    spread: dissenters disagree with the consensus AND with each other, as
            evenly as the slot allows (categoricals cycle the alternatives).
    bloc:   every dissenter gives the same wrong value, so a minority bloc
            can be made to out-vote a split consensus.
    """
    k = 0 if dissent == "bloc" else j
    if slot in CATEGORICAL_SLOTS:
        alternatives = categorical_values(slot)[1:]
        return alternatives[k % len(alternatives)]
    if slot in FREE_TEXT_SLOTS:
        return f"dissent {slot} {k}"
    if slot in LIST_SLOTS:
        return (f"dissent {slot} item {k}",)
    raise KeyError(slot)


def _check_schema() -> None:
    names = {f.name for f in fields(SlotPrediction)}
    missing = set(ALL_SLOTS) - names
    if missing:
        raise TypeError(f"ALL_SLOTS names fields SlotPrediction lacks: {sorted(missing)}")


def mock_key() -> SlotPrediction:
    """A stand-in ground-truth key. Every slot holds its consensus value, so an
    agent that agrees with the consensus is, by construction, correct.

    Stand-in only: the real key format (and the `evidence` the judge needs)
    is not settled yet. Scoring tests should go through this function so
    there is one place to change when it is.
    """
    _check_schema()
    return SlotPrediction(**{s: _consensus_value(s) for s in ALL_SLOTS})


def mock_key_record(paper_id: str, key: SlotPrediction | None = None,
                    evidence: str | dict | None = None, *,
                    annotator: str | None = "mock (MODEL DRAFT)",
                    agreement_checked: bool = False) -> dict:
    """A key FILE's contents in the format scoring/loader.py reads.
    Defaults to mock_key(), one line of evidence per slot, and a draft status
    -- the honest default, since no key is human-verified yet."""
    k = (key or mock_key()).to_dict()
    k.pop("reasoning")
    if evidence is None:
        evidence = {s: f"the paper reports the {s}" for s in ALL_SLOTS}
    return {"paper_id": paper_id, "slots": k, "evidence": evidence,
            "annotator": annotator, "agreement_checked": agreement_checked}


def agreeing_count(n: int, agreement: float) -> int:
    """How many of n agents hold the consensus value at a given agreement:
    agreement * n rounded to nearest, halves rounding up."""
    return int(agreement * n + 0.5)


def mock_predictions(
    n: int,
    agreement: float | Mapping[str, float] = 1.0,
    *,
    dissent: Dissent = "spread",
    seed: int = 0,
) -> list[SlotPrediction]:
    """n agent predictions with controllable consensus.

    agreement  Fraction of agents holding the consensus (= mock_key()) value.
               A float applies to every slot. A mapping sets it per slot;
               slots left out default to 1.0. The count is exact, not
               sampled: agreeing_count(n, agreement) agents agree in each slot.
    dissent    "spread" or "bloc"; see _dissent_value.
    seed       Chooses WHICH agents agree, independently per slot. Same
               arguments and seed give the same list.

    Every prediction carries non-empty `reasoning`, so tests can check it is
    stripped by as_artifact() before crossing an edge.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if dissent not in typing.get_args(Dissent):
        raise ValueError(f"dissent must be one of {typing.get_args(Dissent)}, got {dissent!r}")

    if isinstance(agreement, Mapping):
        unknown = set(agreement) - set(ALL_SLOTS)
        if unknown:
            raise ValueError(f"unknown slot(s) in agreement: {sorted(unknown)}")
        per_slot = {s: float(agreement.get(s, 1.0)) for s in ALL_SLOTS}
    else:
        per_slot = {s: float(agreement) for s in ALL_SLOTS}
    for s, a in per_slot.items():
        if not 0.0 <= a <= 1.0:
            raise ValueError(f"agreement for {s!r} must be in [0, 1], got {a}")

    _check_schema()
    rng = random.Random(seed)
    values: list[dict] = [{} for _ in range(n)]

    for slot in ALL_SLOTS:  # fixed order, so the rng stream is reproducible
        agree = set(rng.sample(range(n), agreeing_count(n, per_slot[slot])))
        j = 0
        for i in range(n):
            if i in agree:
                values[i][slot] = _consensus_value(slot)
            else:
                values[i][slot] = _dissent_value(slot, j, dissent)
                j += 1

    return [SlotPrediction(**v, reasoning=f"mock reasoning, agent {i}")
            for i, v in enumerate(values)]


# ============================================================ Uzayr's section
# mock_context() -> PaperContext

from core.types import PaperContext  # noqa: E402

MOCK_INTRODUCTION = (
    "Compound X is a small molecule proposed to act at the GLP-1 receptor. "
    "Earlier work established the receptor's role in glucose-dependent insulin "
    "secretion, but no oral non-peptide agonist has been characterised in this model."
)
MOCK_METHODS = (
    "## Study design\n\nAdult mice were randomised to compound X or vehicle for "
    "eight weeks. Body weight and fasting glucose were measured weekly, and an "
    "oral glucose tolerance test was run at the end of the study."
)


def mock_context_record(paper_id: str = "PMC_MOCK", category: str = "in_vivo",
                        year: int | None = 2025) -> dict:
    """A context FILE's contents, in the exact key order the dataset builder
    writes. Tests write this to a temp directory to exercise the real loader."""
    return {
        "paper_id": paper_id,
        "pmid": "00000000",
        "category": category,
        "year": year,
        "split": "unassigned",
        "sections": {"introduction": MOCK_INTRODUCTION, "methods": MOCK_METHODS},
        "stated_objective": "To test compound X in mice.",
        "experimental_units": "Adult mice, randomised, eight weeks.",
        "measurements_taken": ["Body weight", "Fasting glucose", "OGTT"],
        "token_count": 120,
        "redaction_version": "v1.0-b",
    }


def mock_context(paper_id: str = "PMC_MOCK", category: str = "in_vivo",
                 year: int | None = 2025) -> PaperContext:
    """A canned PaperContext, with no file and no loader involved. This is
    what Vrishab and Banu build against until the real loader is wired in."""
    rec = mock_context_record(paper_id, category, year)
    sections = dict(rec["sections"])
    return PaperContext(
        paper_id=paper_id, category=category, year=year, sections=sections,
        word_count=sum(len(t.split()) for t in sections.values()),
        stated_objective=rec["stated_objective"],
        experimental_units=rec["experimental_units"],
        measurements_taken=tuple(rec["measurements_taken"]),
    )


# ========================================================== Vrishab's section
# class MockAgent: satisfies core.types.Agent


# ---------------------------------------------------------------- MockAgent
# Vrishab's piece of this file (PIPELINE_SPEC.md: tests/mocks.py::MockAgent).
# A fake agent so the orchestrator can be built and tested before the real
# agent exists, and so preflight can dry-run the whole path with no GPU.

import asyncio  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402

from core.types import (  # noqa: E402
    DIRECTIONS,
    OUTCOME_VALUES,
    NodeResult,
    SlotPrediction,
    ToolCall,
)


@dataclasses.dataclass
class MockCall:
    """One recorded invocation, so tests can assert what the runner passed in."""

    node_seed: int
    n_peer_artifacts: int
    peer_reasonings: tuple[str, ...]
    """Reasoning strings seen on incoming artifacts.

    Artifact-only propagation means every one of these must be empty. A test
    asserts exactly that - it is the cheapest check for the single easiest
    thing to get wrong in the orchestrator.
    """


class MockAgent:
    """A deterministic stand-in for the real agent. Satisfies core.types.Agent.

    Deterministic given (paper_id, seed): the same inputs always produce the
    same prediction, which is what lets cache and resume logic be tested.

    Parameters
    ----------
    delay_s:
        Simulated latency per call. Keep at 0 for fast tests; set a small
        value to check that same-depth nodes really do run concurrently.
    vary_by_seed:
        When True the categorical slots derive from the seed, so agents
        disagree and aggregation has something to do. When False every agent
        returns the same prediction, making vote counting trivial to assert.
    fail_on_nodes:
        Agent seeds that should fail, for testing failure accounting.
    """

    def __init__(
        self,
        *,
        delay_s: float = 0.0,
        vary_by_seed: bool = True,
        fail_on_nodes: frozenset[int] | set[int] | None = None,
    ) -> None:
        self.delay_s = delay_s
        self.vary_by_seed = vary_by_seed
        self.fail_on_nodes = frozenset(fail_on_nodes or ())
        self.calls: list[MockCall] = []
        self.max_concurrent = 0
        self._in_flight = 0

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def reset(self) -> None:
        self.calls.clear()
        self.max_concurrent = 0
        self._in_flight = 0

    async def run(
        self,
        context: PaperContext,
        seed: int,
        peer_artifacts: tuple[SlotPrediction, ...] = (),
    ) -> NodeResult:
        self.calls.append(
            MockCall(
                node_seed=seed,
                n_peer_artifacts=len(peer_artifacts),
                peer_reasonings=tuple(p.reasoning for p in peer_artifacts),
            )
        )

        self._in_flight += 1
        self.max_concurrent = max(self.max_concurrent, self._in_flight)
        try:
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
        finally:
            self._in_flight -= 1

        node_id = seed  # the runner seeds node i as experiment.seed + i
        if node_id in self.fail_on_nodes:
            return NodeResult(
                node_id=node_id,
                agent_seed=seed,
                prediction=None,
                llm_calls=1,
                error="MockAgent was told to fail on this node",
            )

        return NodeResult(
            node_id=node_id,
            agent_seed=seed,
            prediction=self.predict(context, seed, peer_artifacts),
            llm_calls=1,
            prompt_tokens=100,
            completion_tokens=50,
            latency_ms=self.delay_s * 1000,
            tool_calls=[ToolCall(name="mock", latency_ms=0.0, ok=True, cached=True)],
        )

    def predict(
        self,
        context: PaperContext,
        seed: int,
        peer_artifacts: tuple[SlotPrediction, ...] = (),
    ) -> SlotPrediction:
        """The prediction this agent would return. Pure and deterministic."""
        if self.vary_by_seed:
            digest = hashlib.sha256(f"{context.paper_id}:{seed}".encode()).digest()
            direction = DIRECTIONS[digest[0] % len(DIRECTIONS)]
            outcome = OUTCOME_VALUES[digest[1] % len(OUTCOME_VALUES)]
            nulls = tuple(f"null finding {i}" for i in range(digest[2] % 3))
        else:
            direction = "increase"
            outcome = "yes"
            nulls = ("null finding 0",)

        return SlotPrediction(
            primary_finding=f"finding for {context.paper_id} from agent seed {seed}",
            direction_of_effect=direction,
            primary_outcome_met=outcome,
            mechanism_proposed=f"mechanism {seed}",
            null_or_negative_results=nulls,
            authors_stated_limitation=None,
            # Non-empty on purpose: if the runner ever forgets as_artifact(),
            # this string shows up downstream and a test catches it.
            reasoning=f"PRIVATE REASONING of agent {seed} - must never cross an edge",
        )
