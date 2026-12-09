"""
THE INTEGRATION CONTRACT.

This file is the agreement between Uzayr, Vrishab and Banu. Every module
imports its types from here, so three people building in parallel produce
pieces that fit together without a rewrite.

It is part of the SHARED SET: byte-identical for all three of us, hashed into
every manifest, changed only by agreement (see TEAM.md).

Nothing here does any work. It defines shapes and signatures only, so that it
has no dependencies and cannot drift.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal, Protocol, runtime_checkable

# --------------------------------------------------------------------- enums

# The slot names and vocabularies are the dataset's own (dataset CLAUDE.md,
# rule 5), so an answers/<id>.json key loads as a SlotPrediction with no
# mapping, and annotators correcting data/annotations.jsonl see the same names
# as the code.

Direction = Literal["increase", "decrease", "no_change", "mixed", "not_applicable"]
OutcomeMet = Literal["yes", "no", "partial"]
Confidence = Literal["high", "medium", "low"]

DIRECTIONS: tuple[Direction, ...] = (
    "increase", "decrease", "no_change", "mixed", "not_applicable",
)
OUTCOME_VALUES: tuple[OutcomeMet, ...] = ("yes", "no", "partial")

# Slots, grouped by how they are scored. scoring/ relies on this grouping.
CATEGORICAL_SLOTS = ("direction_of_effect", "primary_outcome_met")
FREE_TEXT_SLOTS = ("primary_finding", "mechanism_proposed", "authors_stated_limitation")
LIST_SLOTS = ("null_or_negative_results",)
ALL_SLOTS = CATEGORICAL_SLOTS + FREE_TEXT_SLOTS + LIST_SLOTS


# ------------------------------------------------------------------ the task

@dataclass(frozen=True)
class PaperContext:
    """What an agent is allowed to see. Produced only by agents.loader."""

    paper_id: str
    category: str
    year: int | None
    sections: dict[str, str]        # e.g. {"introduction": "...", "methods": "..."}
    word_count: int                 # of the two sections only
    # Agent-facing summary fields the dataset ships in every context file. They
    # describe what was set up and measured, never what was found; they were
    # written from the context sections only and reviewed for leaks. Defaults
    # keep every existing PaperContext(...) call working.
    stated_objective: str | None = None
    experimental_units: str | None = None
    measurements_taken: tuple[str, ...] = ()

    def as_prompt_text(self) -> str:
        """Deterministic rendering. Section order is sorted, never dict order,
        so the same paper always produces the same prompt and the LLM cache
        actually hits."""
        return "\n\n".join(
            f"## {name.replace('_', ' ').title()}\n\n{body}"
            for name, body in sorted(self.sections.items())
        )


# ------------------------------------------------------------- the prediction

@dataclass(frozen=True)
class SlotPrediction:
    """One agent's answer, and also the shape of a ground-truth key.

    `reasoning` is kept for analysis but MUST NOT cross an edge between agents.
    Use `.as_artifact()` whenever passing this to another agent.
    """

    primary_finding: str
    direction_of_effect: Direction
    primary_outcome_met: OutcomeMet
    mechanism_proposed: str | None = None          # None: the paper proposes none
    null_or_negative_results: tuple[str, ...] = ()  # possibly empty
    authors_stated_limitation: str | None = None   # None: the paper states none
    reasoning: str = ""

    def as_artifact(self) -> SlotPrediction:
        """Artifact-only propagation (MacNet). Strips reasoning before this
        prediction is shown to a downstream agent. Keeping context growth
        linear in n depends on this being used at every edge."""
        return replace(self, reasoning="")

    def to_dict(self) -> dict:
        return {
            "primary_finding": self.primary_finding,
            "direction_of_effect": self.direction_of_effect,
            "primary_outcome_met": self.primary_outcome_met,
            "mechanism_proposed": self.mechanism_proposed,
            "null_or_negative_results": list(self.null_or_negative_results),
            "authors_stated_limitation": self.authors_stated_limitation,
            "reasoning": self.reasoning,
        }

    @classmethod
    def from_dict(cls, d: dict) -> SlotPrediction:
        return cls(
            primary_finding=d["primary_finding"],
            direction_of_effect=d["direction_of_effect"],
            primary_outcome_met=d["primary_outcome_met"],
            mechanism_proposed=d.get("mechanism_proposed"),
            null_or_negative_results=tuple(d.get("null_or_negative_results") or ()),
            authors_stated_limitation=d.get("authors_stated_limitation"),
            reasoning=d.get("reasoning", ""),
        )


# --------------------------------------------------------------- per-node log

@dataclass
class ToolCall:
    name: str
    latency_ms: float
    ok: bool
    cached: bool
    error: str | None = None


@dataclass
class NodeResult:
    """What one agent did. Checkpointed to runs/.../nodes/<node_id>.json so an
    interrupted cell resumes instead of recomputing."""

    node_id: int
    agent_seed: int
    prediction: SlotPrediction | None       # None means the node failed
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    parse_retries: int = 0
    tool_calls: list[ToolCall] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.prediction is not None and self.error is None


# ------------------------------------------------------------------ the cell

@dataclass(frozen=True)
class Cell:
    """One unit of work. The sweep is 1,649 of these."""

    topology: str
    n_agents: int
    paper_id: str
    repeat: int = 0

    def rel_path(self) -> str:
        return f"{self.topology}/n{self.n_agents}/{self.paper_id}/r{self.repeat}"

    def to_dict(self) -> dict:
        return {"topology": self.topology, "n_agents": self.n_agents,
                "paper_id": self.paper_id, "repeat": self.repeat}

    @classmethod
    def from_dict(cls, d: dict) -> Cell:
        return cls(d["topology"], d["n_agents"], d["paper_id"], d.get("repeat", 0))


# --------------------------------------------------------------- the protocols
# Implement these; do not change their signatures without a team decision.

@runtime_checkable
class Agent(Protocol):
    """Uzayr implements this. Vrishab builds the orchestrator against a mock
    that satisfies it."""

    async def run(
        self,
        context: PaperContext,
        seed: int,
        peer_artifacts: tuple[SlotPrediction, ...] = (),
    ) -> NodeResult:
        """Produce one prediction.

        `peer_artifacts` are upstream results already stripped of reasoning.
        Empty for source nodes and for every node in `independent`.
        """
        ...


@runtime_checkable
class TopologyBuilder(Protocol):
    """Each of us implements one of these: chain, star, tree."""

    def build(self, n: int, rng) -> "nx.DiGraph":  # noqa: F821
        """Return a DAG with exactly n nodes, numbered 0..n-1.

        Must be acyclic by construction, not by post-hoc check. Must be
        deterministic given `rng`. For n == 1 return a single node, no edges.
        """
        ...


@runtime_checkable
class Aggregator(Protocol):
    """Vrishab implements this. RULE-BASED ONLY -- no LLM call, or the
    aggregator's capability confounds the scaling signal."""

    def combine(self, predictions: tuple[SlotPrediction, ...]) -> tuple[SlotPrediction, dict]:
        """Return the merged prediction and a stats dict (vote distributions,
        cluster counts). The stats go into the manifest; the spread across
        agents is itself a result."""
        ...


# -------------------------------------------------------------- the manifest
# Banu owns metrics/. These keys are fixed: merge_results.py and the analysis
# both read them, and three people's runs must be comparable.

MANIFEST_FIELDS = (
    # identity
    "run_id", "experiment_id", "owner", "cell", "split",
    # provenance -- the merge refuses to combine runs where these disagree
    "core_sha256", "config_sha256", "dataset_sha256", "git_sha", "seed",
    # what ran
    "model", "graph",
    # the course brief requires all three of these at every scale
    "cost", "latency", "reliability",
    # aggregation detail
    "aggregation_stats",
    # timing
    "started_at", "ended_at",
)

COST_FIELDS = ("llm_calls", "prompt_tokens", "completion_tokens",
               "tool_calls", "cache_hits", "gpu_seconds")

LATENCY_FIELDS = ("wall_clock_s", "critical_path_s", "mean_node_s", "p95_node_s")

# failed_calls: agent calls anywhere in the cell (baselines and every critic /
# actor call on an edge) that still failed after all retries. A node can end
# ok while some of its exchange calls failed; node_failures cannot see those.
# timeouts counts timed-out attempts, including ones a retry then recovered.
RELIABILITY_FIELDS = ("node_failures", "parse_retries", "timeouts", "tool_failures",
                      "failed_calls")

GRAPH_FIELDS = ("nodes", "edges", "density", "longest_path", "mean_in_degree")
