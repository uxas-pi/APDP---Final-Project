# Collaborative scaling study — GLP-1R paper prediction

Does prediction quality improve as the number of agents increases, and where
does it stop paying? We sweep n ∈ {1, 4, 16, 64, 128} across four topologies on
97 papers, and fit the result against MacNet's reported logistic scaling law.

Course Track B — Many Agents. The named source of difficulty is **scale**.

---

## Read these in order

| | |
|---|---|
| `CLAUDE.md` | project context and CURRENT STATE; Claude Code reads it automatically |
| `HPC_WORKFLOW.md` | **the runbook**: setup and runs on Explorer, exactly as everyone must do them |
| `TEAM.md` | **who owns what, and which files must stay identical** |
| `core/types.py` | the integration contract — read it as a group, hour one |
| `PIPELINE_SPEC.md` | what to build, grouped by owner |
| `kickoff/<YOUR_NAME>.md` | the original day-one brief (historical; the runbook supersedes it) |

---

## Who does what

| Person | Topology | Core module |
|---|---|---|
| Uzayr | `chain` | loader + leakage guard, anchor agent, prompt, schema |
| Vrishab | `star` | orchestration, aggregation |
| Banu | `tree` | metrics + manifest, judge + scoring, merge |

Uzayr also runs the shared `n=1` row and the `independent` control row.

**Execution is independent. Five files are not.** See `TEAM.md`.

---

## Getting started

```bash
cp config/owner.example.yaml config/owner.yaml   # edit: your name, topology
python scripts/core_hash.py                      # note the digest
python scripts/preflight.py                      # expect NOT READY at first
```

Then open Claude Code in this directory: it reads `CLAUDE.md`, whose CURRENT
STATE points it to the runbook (`HPC_WORKFLOW.md`).

---

## The three phases

**A — build the core, in parallel.** All three of you start day one, behind the
interfaces in `core/types.py`. Write your mocks first so nobody blocks anybody.
Ends at the `core-v1` tag, with preflight READY, the anchor agent evaluated on
10 dev papers, and the judge calibrated (probe + self-consistency; no human
labels in this study -- see `HPC_WORKFLOW.md`).

**B — sweeps, independent.** Your topology, your allocation, your schedule.
Dev sweep of 10 papers first, post the numbers, then the full 97.

**C — merge and analyse, together.** One analysis on the merged results.

---

## The rules that matter most

1. **No sweeps before the `core-v1` tag.** A core change afterwards invalidates
   every cell you ran.
2. **Post dev numbers before your full sweep.** Ten papers, under an hour. If
   one topology looks wildly unlike the others, that is usually a bug.
3. **The sealed 87 papers stay sealed** until all three dev sweeps are done and
   the pipeline is frozen.
4. **Claude Code never runs the pipeline, sbatch, ssh or rsync.** It writes
   code, validates locally, and hands you commands.
5. **Check `core_sha256` matches your teammates'** before a sweep. The merge
   script will refuse mismatched runs, but finding out then is expensive.

---

## Budget

```bash
python scripts/estimate_budget.py --topologies chain --shared-n1
```

Roughly 5–6 GPU-hours each. Chain, star and tree all have n−1 edges, so the
three of you cost about the same.

Reference: MacNet, *Scaling Large-Language-Model-based Multi-Agent
Collaboration*, arXiv:2406.07155.
