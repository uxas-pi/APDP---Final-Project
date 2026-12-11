# Team split

Three people. Read this before `PIPELINE_SPEC.md`.

| Person | Topology | Core module |
|---|---|---|
| **Uzayr** | `chain` | loader + leakage guard, the n=1 anchor agent, prompt, schema |
| **Vrishab** | `star` | orchestration (DAG execution, edges, retries, cache) + aggregation |
| **Banu** | `tree` | metrics + manifest, judge + scoring, merge script |

Uzayr also runs the shared `n=1` row and the `independent` control row, since
both are topology-free and everyone's analysis depends on them.

---

## What is split and what is not

**Execution is fully independent.** In Phase B nobody waits for anybody.
Separate allocations, separate times, your own sweep whenever you like.

**A small set of files must be byte-identical.** If Vrishab's agent prompt
differs from Banu's, then "star beats tree" might mean "Vrishab writes better
prompts", and the topology axis is worthless. Same model is *not* enough — the
prompt is a bigger lever than the topology.

### The shared set — identical for all three, hashed into every manifest

```
core/types.py                the integration contract
agents/prompt.py             the agent's system + user prompt text
agents/schema.py             response parsing and validation
orchestration/aggregate.py   how n predictions become one
orchestration/runner.py      what each agent sees on an edge, the cell's
                             answer, checkpoints, retries and counts
config/experiment.yaml       model, seed, temperature, caps
config/dev_papers.txt        the 10 dev papers (the other 87 stay sealed)
```

That is seven files. `orchestration/runner.py` and `config/dev_papers.txt` were added on 2026-12-09.
The runner decides what crosses each edge and what the cell's answer is, so two different
copies would give different numbers under the same prompt. Everything else —
logging, helpers, file organisation, your own plots, your own scratch layout —
you write however you like. Those cannot reach the numbers.

### Owned individually

```
topologies/chain.py     Uzayr
topologies/star.py      Vrishab
topologies/tree.py      Banu
config/owner.yaml       each person's local override (gitignored)
```

### The hash

`python scripts/core_hash.py` prints a digest over the shared set. It goes into
every manifest as `core_sha256`, and `scripts/merge_results.py` refuses to
merge runs whose digests disagree.

That is the safeguard that makes parallel work safe. Someone will tweak a
prompt and forget. The merge catches it instead of the divergence quietly
becoming a finding.

---

## Phase A — build in parallel, integrate once

All three of you start on day one. The core is not one person's job; it splits
into three modules that fit behind agreed interfaces.

### Hour one, together

Settle the interfaces before anyone writes an implementation. They are already
drafted in `core/types.py` — read it as a group and change what you disagree
with **now**, while changing it is free:

- `SlotPrediction` — the exact fields and types
- `Agent.run(context, seed, peer_artifacts) -> NodeResult`
- `TopologyBuilder.build(n, rng) -> DiGraph`
- `Aggregator.combine(predictions) -> (SlotPrediction, stats)`
- `MANIFEST_FIELDS` and its sub-field tuples

Commit it. After this point it changes only by agreement.

### Then, in parallel

Vrishab builds the orchestrator against a **mock agent** that returns a canned
`SlotPrediction`. Banu builds the judge against **mock predictions**. Neither
waits for Uzayr's real agent. Write the mocks first; they stay useful forever
as test fixtures and they are what lets preflight dry-run with no GPU.

### The integration gate

Phase A ends when all of these are true:

- the real agent replaces the mock and everything is wired
- `scripts/preflight.py` prints READY for all three of you
- the n=1 anchor agent has been evaluated on the 10 dev papers
- the judge has been calibrated on the dev set (probe + self-consistency) —
  run by Uzayr on Uzayr's account. No human labels: judge-vs-human agreement
  is out of scope for this study (decided 2026-12-11)
- the repo is tagged `core-v1` and all three `core_sha256` values match

Realistically a few days to a week. Everyone is busy throughout.

---

## Phase B — parallel sweeps, no coordination

Each person:

1. Write `topologies/<name>.py` and its property tests (~30 lines plus tests)
2. Dev sweep: 10 papers × n ∈ {4,16,64,128} = 40 cells
3. **Post dev numbers to the group before going further**
4. Full sweep: 97 papers × 4 agent counts = 388 cells
5. Pull results to your laptop, push to shared storage

Step 3 matters. Ten papers takes under an hour. If one topology's dev numbers
look wildly unlike the others', that is usually a bug, and finding it before
388 cells is much cheaper than after.

**Do not start Phase B before the `core-v1` tag.** A core change afterwards
invalidates every cell you ran.

---

## Phase C — merge and analyse, together

`scripts/merge_results.py` collects all three result sets, verifies that
`core_sha256`, `config_sha256` and `dataset_sha256` agree across them, and
writes one combined table. Analysis runs once on the merged data.

---

## Rules

**Never change a shared-set file alone.** PR, one review, re-tag. Everyone
re-runs `core_hash.py` after pulling.

**Never edit `config/experiment.yaml` except through a PR.** Your `owner` and
`topology` live in `config/owner.yaml`, which is gitignored.

**Same model, same seed, same dataset.** All pinned; all verified at merge.

**Nobody touches the sealed 87 papers** until all three dev sweeps are done and
the pipeline is frozen.

**If you need a core change mid-project**, the answer is not "no" — it is "then
all three of us re-run". Decide together, tag `core-v2`, re-run every sweep.
`core-v1` and `core-v2` results are never mixed; the merge script enforces it.

---

## A note on the topology axis

Chain, star and tree are all regular topologies and all have exactly n−1 edges,
so your three sweeps cost the same and are directly comparable. But MacNet's
headline claim is that **irregular** topologies beat regular ones, and none of
the three tests that.

If anyone has capacity after their own sweep, adding `random` as a fourth row
would let you address that claim directly. It is the same cost per cell at
small n, more at n=128 since edges grow with density.
