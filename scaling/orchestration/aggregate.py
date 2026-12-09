"""Turning n predictions into one. Vrishab owns this file.

SHARED SET. Uzayr and Banu must hold a byte-identical copy; it is hashed into
every manifest as part of core_sha256. Changing it means a team decision, a
re-tag and all three of us re-running (TEAM.md).

RULE-BASED ONLY. There is no LLM call in this module and there must never be
one. An LLM aggregator would make its own capability a confound with n, which
is the thing the study measures.

Three slot families, three rules (PIPELINE_SPEC.md Stage 4):

  categorical   plurality vote; the vote distribution goes into stats, because
                how much the n agents disagree is itself a result
  list          union, then drop entries appearing in under MIN_SUPPORT of agents
  free text     cluster the strings, return the medoid of the largest cluster,
                report cluster count and silhouette

NO THIRD-PARTY IMPORTS, ON PURPOSE
----------------------------------
The spec suggests embedding free text with "a small local sentence model".
This module uses a deterministic lexical embedding from the standard library
instead, because a shared-set file that depends on sentence-transformers would
silently produce different numbers on three machines with three model
versions, and nothing in the output would look wrong. Reproducibility beats
embedding quality here: the free-text slots are judged by Banu's LLM judge
anyway, so the aggregator only needs to pick a representative member, not to
understand the sentence.

If the team decides it wants true sentence embeddings, pass an embedder into
Aggregator(embedder=...). The name of whatever is used is recorded in stats
under "embedder", so a manifest always says how its free text was merged.

TIE-BREAKING
------------
The spec breaks categorical ties by highest in-degree, then seed order. The
Aggregator protocol in core/types.py only receives predictions, with no graph
and no seeds, so that information cannot be recovered in here. The rule is
honoured by ORDER INSTEAD: ties go to whichever option appears first in the
input sequence, and the runner passes predictions sorted by in-degree
descending, then seed ascending. Callers that do not sort still get a
deterministic answer, just one ordered by node id.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from core.types import (
    CATEGORICAL_SLOTS,
    FREE_TEXT_SLOTS,
    LIST_SLOTS,
    SlotPrediction,
)

#: An entry must appear in at least this fraction of agents to survive in a
#: list slot. 0.20 is PIPELINE_SPEC.md Stage 4.
MIN_SUPPORT = 0.20

#: Two free-text strings join the same cluster when their cosine similarity is
#: at least this. Tuned so near-duplicates merge and distinct claims do not.
CLUSTER_SIMILARITY = 0.45

_TOKEN = re.compile(r"[a-z0-9]+")


# ----------------------------------------------------------------- embedding

def lexical_embed(text: str) -> dict[str, float]:
    """A sparse, L2-normalised bag of lowercased word tokens.

    Deterministic, dependency-free and identical on every machine. Returned as
    a dict rather than a list so that cosine similarity costs O(terms) instead
    of O(vocabulary).
    """
    counts = Counter(_TOKEN.findall(text.lower()))
    if not counts:
        return {}
    norm = math.sqrt(sum(v * v for v in counts.values()))
    return {term: value / norm for term, value in counts.items()}


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(weight * b.get(term, 0.0) for term, weight in a.items())


# ---------------------------------------------------------------- clustering

def _cluster(vectors: list[dict[str, float]], threshold: float) -> list[list[int]]:
    """Greedy single-link agglomerative clustering on cosine similarity.

    Deterministic: members are visited in index order, so the same input always
    yields the same clusters in the same order. Good enough for the handful of
    strings an aggregation sees, and it avoids a scikit-learn dependency in a
    shared-set file.
    """
    clusters: list[list[int]] = []
    for i, vector in enumerate(vectors):
        for cluster in clusters:
            if any(cosine(vector, vectors[j]) >= threshold for j in cluster):
                cluster.append(i)
                break
        else:
            clusters.append([i])
    return clusters


def _silhouette(vectors: list[dict[str, float]], clusters: list[list[int]]) -> float | None:
    """Mean silhouette over all points, or None when it is undefined.

    Undefined with fewer than two clusters, or fewer than two points - there is
    no "other cluster" to compare against. None is reported rather than 0.0 so
    that "we could not measure separation" is distinguishable from "the
    clusters overlap completely".
    """
    if len(clusters) < 2 or len(vectors) < 2:
        return None

    distance = lambda i, j: 1.0 - cosine(vectors[i], vectors[j])  # noqa: E731
    owner = {i: c for c, cluster in enumerate(clusters) for i in cluster}
    scores: list[float] = []

    for i in range(len(vectors)):
        own = clusters[owner[i]]
        same = [distance(i, j) for j in own if j != i]
        a = sum(same) / len(same) if same else 0.0

        others = [
            sum(distance(i, j) for j in cluster) / len(cluster)
            for c, cluster in enumerate(clusters)
            if c != owner[i] and cluster
        ]
        if not others:
            continue
        b = min(others)
        scores.append(0.0 if max(a, b) == 0 else (b - a) / max(a, b))

    return sum(scores) / len(scores) if scores else None


def _medoid(members: list[int], vectors: list[dict[str, float]]) -> int:
    """Index of the cluster member closest to all the others.

    Ties go to the lowest index, which combined with the runner's ordering means
    the most-connected, lowest-seeded agent wins - the same rule the categorical
    slots use.
    """
    if len(members) == 1:
        return members[0]
    best, best_total = members[0], None
    for i in members:
        total = sum(1.0 - cosine(vectors[i], vectors[j]) for j in members if j != i)
        if best_total is None or total < best_total - 1e-12:
            best, best_total = i, total
    return best


# ------------------------------------------------------------------ the slots

def _vote(values: list[str]) -> tuple[str, dict[str, int], float]:
    """Plurality vote. Ties go to the earliest value in input order."""
    counts = Counter(values)
    top = max(counts.values())
    winner = next(v for v in values if counts[v] == top)
    return winner, dict(counts), top / len(values)


def _merge_lists(lists: list[tuple[str, ...]], n_agents: int) -> tuple[tuple[str, ...], dict]:
    """Union, then drop anything supported by fewer than MIN_SUPPORT of agents.

    Support is counted per agent, not per mention: an agent listing the same
    entry twice still counts once. Entries are compared case-insensitively and
    whitespace-normalised, but the most common original spelling is returned.
    """
    support: Counter[str] = Counter()
    spellings: dict[str, Counter[str]] = {}
    for items in lists:
        seen = set()
        for item in items:
            key = " ".join(item.lower().split())
            if not key or key in seen:
                continue
            seen.add(key)
            support[key] += 1
            spellings.setdefault(key, Counter())[item] += 1

    floor = MIN_SUPPORT * n_agents
    kept = [key for key, count in support.items() if count >= floor]
    # Strongest support first, then alphabetical, so the output is stable.
    kept.sort(key=lambda key: (-support[key], key))

    merged = tuple(spellings[key].most_common(1)[0][0] for key in kept)
    stats = {
        "proposed": len(support),
        "kept": len(kept),
        "dropped_below_support": len(support) - len(kept),
        "min_support": MIN_SUPPORT,
        "support": {key: support[key] for key in kept},
    }
    return merged, stats


def _merge_text(values: list[str | None], embed=lexical_embed) -> tuple[str | None, dict]:
    """Cluster the non-empty strings and return the largest cluster's medoid."""
    present = [v for v in values if v and v.strip()]
    if not present:
        return None, {"n_present": 0, "n_clusters": 0, "silhouette": None,
                      "largest_cluster": 0, "agreement": 0.0}
    if len(present) == 1:
        return present[0], {"n_present": 1, "n_clusters": 1, "silhouette": None,
                            "largest_cluster": 1, "agreement": 1.0}

    vectors = [embed(v) for v in present]
    clusters = _cluster(vectors, CLUSTER_SIMILARITY)
    # Largest cluster; ties go to the one containing the earliest index, which
    # under the runner's ordering is the most-connected, lowest-seeded agent.
    largest = max(clusters, key=lambda c: (len(c), -min(c)))

    chosen = _medoid(largest, vectors)
    stats = {
        "n_present": len(present),
        "n_clusters": len(clusters),
        "silhouette": _silhouette(vectors, clusters),
        "largest_cluster": len(largest),
        "agreement": len(largest) / len(present),
    }
    return present[chosen], stats


# ------------------------------------------------------------- the aggregator

class Aggregator:
    """Rule-based combination of n predictions. Satisfies core.types.Aggregator."""

    def __init__(self, *, embedder=None, embedder_name: str = "lexical-v1") -> None:
        """`embedder` maps str -> dict[str, float]; default is lexical_embed."""
        self._embed = embedder or lexical_embed
        self.embedder_name = embedder_name if embedder is None else embedder_name

    def combine(
        self, predictions: tuple[SlotPrediction, ...]
    ) -> tuple[SlotPrediction, dict]:
        if not predictions:
            raise ValueError("cannot aggregate an empty set of predictions")

        n = len(predictions)
        stats: dict = {"n_agents": n, "embedder": self.embedder_name,
                       "categorical": {}, "list": {}, "free_text": {}}
        merged: dict = {}

        for slot in CATEGORICAL_SLOTS:
            values = [getattr(p, slot) for p in predictions]
            winner, distribution, share = _vote(values)
            merged[slot] = winner
            stats["categorical"][slot] = {
                "winner": winner,
                "distribution": distribution,
                "winner_share": share,
                "unanimous": len(distribution) == 1,
            }

        for slot in LIST_SLOTS:
            values = [tuple(getattr(p, slot) or ()) for p in predictions]
            merged[slot], stats["list"][slot] = _merge_lists(values, n)

        for slot in FREE_TEXT_SLOTS:
            values = [getattr(p, slot) for p in predictions]
            # Free text uses this instance's embedder, so a team that opts into
            # sentence embeddings changes only this path.
            merged[slot], stats["free_text"][slot] = _merge_text(values, self._embed)

        # reasoning is deliberately dropped: an aggregate has no private
        # reasoning of its own, and leaving it empty keeps as_artifact() a no-op.
        return SlotPrediction(**merged, reasoning=""), stats
