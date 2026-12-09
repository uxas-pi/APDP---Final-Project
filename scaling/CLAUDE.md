# Project context

Read this first, then `TEAM.md`, then `PIPELINE_SPEC.md`, then
`HPC_WORKFLOW.md`.

## What this project is

A **collaborative scaling study** (course Track B — Many Agents). We sweep
agent count n ∈ {1, 4, 16, 64, 128} over a fixed task suite and measure whether
prediction quality improves, where the curve flattens, and what it costs.

**The named source of difficulty is SCALE.** Not cost, not verification, not
horizon. When a design choice is ambiguous, resolve it toward measuring scale
cleanly. We are not building a cost-optimal system and we are not claiming a
novel verifier — the judge exists to produce a score, nothing more.

Topology is a **second axis**, not a confound: the same agent runs on every
topology at every n, so we can ask both "does quality improve with agent count"
(within a topology) and "does the topology ranking change with agent count"
(across them).

## This is a three-person project

Uzayr (chain), Vrishab (star), Banu (tree). The user of this session is one of
them; `config/owner.yaml` says which. **Read `TEAM.md` before writing any
code** — it defines which files are shared and must stay byte-identical, and
which are the user's own.

Never edit a shared-set file without saying clearly that it is shared, what the
change is, and that it requires a team decision plus a re-tag plus everyone
re-running their sweeps. Treat that as a significant request, not a routine
edit.

## The task

Each agent reads a research paper with its findings removed (introduction and
methods only) and predicts what the authors concluded, emitting a fixed slot
object. 97 papers. Ground truth is a hand-verified answer key with the same
slots.

Agents never see `dataset/answers/` or `dataset/keys/`.

## The prior we are testing

MacNet (Qian et al., arXiv:2406.07155) reports:

- Performance follows **logistic growth** in log(agent count)
- Saturation around **~100 agents** for most topologies
- **Irregular topologies beat dense regular ones** (information overload)
- Only the **refined artifact** propagates between agents, not the dialogue —
  this keeps context growth linear rather than quadratic
- Each edge pairs a **critic** (instructs) with an **actor** (produces), capped
  at 3 exchange rounds

Our n=128 sits at their reported saturation point, so the sweep should capture
the flattening.

---

## EXECUTION BOUNDARY — read before running anything

**You do not run the pipeline. Ever.** It runs on a university SLURM cluster
with GPUs, reached over SSH. This machine has no GPU and no model server. You
write code, validate it without executing it against a model, and tell the user
exactly what to run where.

You MAY run locally:
- `pytest`, `python -m py_compile`, linters, type checkers
- `scripts/preflight.py`, `scripts/core_hash.py`, `scripts/estimate_budget.py`
- anything touching only files already on disk

You MUST NOT run:
- `run_sweep.py`, `run_one.py`, `run_judge.py` against a real model
- `vllm serve`, or any model download
- `sbatch`, `srun`, `squeue`, `scancel`, or any SLURM command
- `ssh` or `rsync`

When a step needs one of those, stop and give the user the exact command, say
**which node type it runs on** (login or compute), say what success looks like,
and say what to check first if it fails. The user is new to HPC and SSH —
explain each command the first time it appears.

**The handshake.** When a stage is done, run `scripts/preflight.py` and report
its output verbatim. If READY, say so, list changed files, give the `rsync`
command. Never call code ready without preflight passing.

---

## The network: available, but we pin anyway

Both login and compute nodes have outbound internet. That does not change the
plan:

1. **Never download weights inside a job.** 16 array tasks each pulling 15 GB
   wastes the allocation and fails opaquely. `provision_cluster.sh` does it once.
2. **Pin the environment.** venv built once from a pinned `requirements.txt`.
   Jobs never `pip install`.
3. **Keep `HF_HUB_OFFLINE=1` in job scripts** — not because the network is
   absent, but because it turns "silently fetched a different revision" into a
   loud failure. Provisioning runs without it; jobs run with it.

What the network unlocks is web-backed agent tools. If the agent uses any:
cache every response to disk keyed on the query (otherwise n=4 and n=128 may
answer against different data and the study is not reproducible), rate-limit
and budget the calls, and record failures rather than retrying forever. Prefer
a local library (RDKit, SymPy) when one exists.

---

## Non-negotiables

1. **The n=1 agent is the anchor.** A full tool-using agent, not a bare prompt.
   Evaluated standalone before any orchestration exists. Every larger n is this
   agent replicated.
2. **Instrument from the first run.** Tokens, call counts, wall-clock per node
   and per run, retries, failures, tool latencies — recorded from run one.
3. **One model family across the sweep**, identical for all three people.
4. **Artifact-only propagation.** Use `SlotPrediction.as_artifact()` at every
   edge. Reasoning never crosses an edge.
5. **Hard turn cap.** 3 critic/actor exchanges per edge, enforced in code.
6. **Aggregation is rule-based.** No LLM call, or the aggregator's capability
   confounds the scaling signal.
7. **Dev/final split.** 10 dev papers for iteration; the other 87 stay sealed
   until the pipeline is frozen.

## Three phases

1. **Inference** (compute node, job array) — agents read `dataset/context/`,
   write `prediction.json` per cell. **The answer key is not on the cluster
   during this phase.** The leakage guarantee is physical, not conventional.
2. **Judging** (compute node, separate job) — keys uploaded only now; judge
   model scores existing predictions at temperature 0. Separate so rescoring
   never costs re-inference.
3. **Analysis** (laptop) — merge all three people's results, fit, plot.

## Storage

- **Home** (75 GB, persistent): code and `dataset/context/` only, a few MB.
- **Scratch** (purged after 30 days inactive): venv, weights, tool cache,
  `runs/`. All rebuildable by `provision_cluster.sh`.
- **Laptop**: everything, including keys and analysis.

Never write anything large to home. Never assume scratch still exists.

## Repo layout

```
core/types.py   THE SHARED CONTRACT -- all types and protocols live here
agents/         loader, anchor agent, prompt, schema, tools
topologies/     one file per topology; you own exactly one
orchestration/  DAG execution, critic/actor edges, retries, cache, aggregation
scoring/        slot comparison, judge
metrics/        manifest, token and latency accounting
config/         experiment.yaml (shared) + owner.yaml (yours, gitignored)
scripts/        entry points, preflight, core_hash, provisioning, SLURM
analysis/       fits and plots (laptop only, never synced)
runs/ dataset/  gitignored
tests/          unit tests, especially the leakage guard
```

## Conventions

- Python 3.11+, async throughout, one vLLM server per array task
- Import every shared type from `core.types`; never redefine one locally
- Every LLM call cached on `(model, prompt_hash, temperature, seed)`
- Runs resumable: per-node checkpoints as they complete
- No hardcoded model names, paths, or n values — all from `config/`

## How to work with this user

One step at a time. Finish a step, show what changed, say what to run and
where, then stop. Do not run ahead unprompted. When a decision could reasonably
go either way, ask rather than pick — flag the tradeoff in two sentences, not
an essay.
