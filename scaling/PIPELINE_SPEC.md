# Build spec

Stages are grouped by owner. Within Phase A the three groups run in parallel
behind the interfaces in `core/types.py`. Read `TEAM.md` first.

---

# PHASE A — build the core (all three, in parallel)

## Hour one, together

Read `core/types.py` as a group. Change anything you disagree with now, while
it is free. Commit. After this it changes only by team decision.

Then each of you writes your mocks **first**, so the other two are never
blocked:

- Uzayr: `tests/mocks.py::mock_context()` — a canned `PaperContext`
- Vrishab: `tests/mocks.py::MockAgent` — satisfies `Agent`, returns a fixed
  `SlotPrediction` after a configurable delay
- Banu: `tests/mocks.py::mock_predictions(n)` — a list of `SlotPrediction`

These stay useful forever as test fixtures, and they are what lets
`preflight.py` dry-run the whole path with no GPU.

---

## UZAYR — Stage 0: leakage guard

`agents/loader.py` is the only way agent code gets a paper:

```python
def load_context(paper_id: str) -> PaperContext
```

Use an **allowlist**, not a denylist: resolve the requested path and assert it
is under `dataset/context/`. The module then never names the answers or keys
directories at all, and `../keys/PMC123` is caught for free.

```python
CONTEXT_DIR = (ROOT / "dataset" / "context").resolve()
path = (CONTEXT_DIR / f"{paper_id}.json").resolve()
if not path.is_relative_to(CONTEXT_DIR):
    raise ValueError(...)
```

`scoring/loader.py` is a separate module for keys. Nothing imports both.

`tests/test_leakage_guard.py`, two layers:

- **Behavioural (what matters):** traversal raises; a valid id succeeds
- **Static:** no module under `agents/`, `topologies/` or `orchestration/`
  imports `scoring.loader` or contains the literal strings `dataset/keys` or
  `dataset/answers`. With the allowlist this passes with no exemptions.

## UZAYR — Stage 1: the anchor agent

This is the Track A agent and the anchor of the whole study.

`agents/prompt.py` (**shared set**) holds the prompt text as module constants.
`agents/schema.py` (**shared set**) parses and validates model output into a
`SlotPrediction`, with up to 3 reparse attempts; a malformed final output is a
recorded failure, not a silent drop.

`agents/agent.py` implements `Agent`. It must:

- accept `peer_artifacts` and incorporate them when non-empty (this is how it
  behaves as an actor on an edge)
- record `prompt_tokens`, `completion_tokens`, `latency_ms`, `parse_retries`
  and every `ToolCall` into the `NodeResult`
- be deterministic given `(paper_id, seed)`
- use tools per the `tools` block in config: cached, rate-limited,
  record-and-continue on failure

**Done when:** valid slots for all 10 dev papers, and you have its standalone
score. This is the number every other result is measured against.

Also Stage 2 for your own topology: `topologies/chain.py`.

---

## VRISHAB — Stage 3: orchestration

`orchestration/runner.py` executes a topology over one paper.

- Nodes in **topological order**; same-depth nodes concurrently under a
  semaphore of `concurrency`
- Each **edge** is a critic/actor exchange, capped at `max_rounds_per_edge`,
  enforced by a loop counter
- **`prediction.as_artifact()` at every edge.** Reasoning never crosses
- At convergent nodes (in-degree > 1), aggregate inputs before the node runs
- Checkpoint each `NodeResult` to `nodes/<node_id>.json` as it completes
- LLM cache on `(model, prompt_hash, temperature, seed)`, file-backed
- Build against `MockAgent` until Uzayr's agent lands

## VRISHAB — Stage 4: aggregation

`orchestration/aggregate.py` (**shared set**) implements `Aggregator`.
Rule-based only.

- Categoricals: plurality vote; ties broken by highest in-degree, then seed
  order. Return the vote distribution in stats — the spread across agents is
  itself a result
- `null_or_negative_results`: union, then drop entries appearing in under 20% of agents
- Free text: embed with a small local sentence model, cluster, return the
  medoid of the largest cluster. Report cluster count and silhouette

No LLM call anywhere in this module.

Also Stage 2 for your own topology: `topologies/star.py`.

---

## BANU — Stage 5: metrics and manifest

`metrics/manifest.py` writes the manifest using exactly `MANIFEST_FIELDS` from
`core/types.py`. The course brief requires **success, total cost and
wall-clock latency at every scale**, so `cost` and `latency` are mandatory and
written from the first run.

Note `critical_path_s` as distinct from `wall_clock_s`: the first is the floor
implied by the DAG's depth, the second is what was actually paid. Their ratio
is how we show orchestration overhead scaling with n.

**Atomicity matters more than it looks.** `manifest.json` is written to `.tmp`
then `os.replace`d, as the last action of a successful cell. A cell is complete
**iff** its manifest exists. Get this wrong and a crash leaves a half-written
manifest that makes an incomplete cell look done.

`scripts/core_hash.py` already exists — make sure `core_sha256` from it lands
in every manifest.

## BANU — Stage 6: judge and scoring (Phase 2 on the cluster)

`scripts/run_judge.py` reads `prediction.json` files already on disk and writes
`score.json` beside each, with its own manifest so judging is independently
resumable. It must never import anything from `agents/`.

- Categoricals: exact match
- `null_or_negative_results`: F1 over items matched by meaning (exact pairs first, then the LLM judge)
- Free text: LLM judge, **different model family from the agents**,
  temperature 0, with the key's `evidence` field in the prompt

**Judge calibration gates Phase B.** Before any headline number: score 10 dev
papers 3× each and report self-consistency; and run it with no agent output at
all to confirm it cannot recover the answer from context alone. (Checking the
judge against hand labels is out of scope for this study, decided 2026-12-11:
part of the question is whether the judge can score without human
verification. The `export-labels`/`agreement` code is kept for a later re-run.) If judge variance exceeds the gap expected between
n=16 and n=64, the experiment cannot resolve the effect — find that out now.

## BANU — Stage 7: merge

`scripts/merge_results.py` collects all three result sets, **verifies
`core_sha256`, `config_sha256` and `dataset_sha256` agree**, and writes one
combined table. Refuse the merge on mismatch; print which runs disagree.

Also Stage 2 for your own topology: `topologies/tree.py`.

---

## Stage 2 — topologies (one each)

`topologies/<name>.py` exposes a `TopologyBuilder`. Returns a DAG with exactly
n nodes, numbered 0..n-1, acyclic **by construction**, deterministic given
`rng`, and a single node with no edges when n == 1.

Record per graph: nodes, edges, density, longest path, mean in-degree. These
go in the manifest and are what the topology comparison is explained by.

Property tests: acyclic; exactly n nodes; weakly connected; deterministic
under a fixed seed.

---

# THE INTEGRATION GATE

Phase A ends when all of these hold:

- real agent replaces the mock, everything wired
- `scripts/preflight.py` READY for all three
- anchor agent evaluated on 10 dev papers
- judge calibrated on the dev set
- repo tagged `core-v1`, all three `core_sha256` values match

**No sweeps before the tag.**

---

# PHASE B — sweeps (independent)

`scripts/build_cell_list.py` writes `cells.jsonl`, one JSON object per
`(topology, n, paper_id, repeat)`, cheapest first. n=1 appears once, not once
per topology.

`scripts/run_sweep.py` takes `--cells`, `--runs-root`, `--shard-index`,
`--shard-count`, `--base-url`, `--skip-complete` (default on). It processes
lines where `lineno % shard_count == shard_index`, skips cells whose manifest
exists, and reuses any `nodes/*.json` within an incomplete cell.

`scripts/run_one.py` runs a single cell and must support `--mock-model` and
`--dry-run` so preflight exercises the whole path with no GPU.

Order: dev sweep (10 papers) → post numbers to the group → full sweep (97).

---

# PHASE C — analysis (together, on the merged data)

`analysis/` fits logistic curves to score vs log(n) per topology, reports
fitted saturation points with bootstrap CIs, and produces:

1. score vs n, one line per topology, with fits
2. score vs cumulative LLM calls (cost-effectiveness)
3. wall-clock and critical-path vs n
4. topology ranking at each n — MacNet's "does the ranking change" question
5. per-slot curves — `null_or_negative_results` may keep improving after the rest flatten,
   which would be the most interesting result in the study
