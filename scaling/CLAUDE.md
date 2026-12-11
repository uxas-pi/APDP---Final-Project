# Project context

Read this first, then `HPC_WORKFLOW.md` (the runbook: how runs are actually
done), then `TEAM.md`, then `PIPELINE_SPEC.md`.

## CURRENT STATE — read before anything else (2026-12-11)

The code is built and tested; the first person (Uzayr) has provisioned Explorer
and found what the scaffold's original instructions got wrong. **`HPC_WORKFLOW.md`
is the runbook. Follow it exactly; where it and anything else in this repo
disagree (including `kickoff/`, which is the original day-one brief), the
runbook wins.** If a step does not work on this user's account, stop and say so
rather than improvising another route: comparability across the three of us
depends on everyone running the same way.

Decided, not open:
- Stack: vLLM 0.19.1 / torch 2.10.0 (CUDA 12.8, Explorer's H200 driver), from
  the committed `requirements.lock`. Every job verifies it.
- Models: agent Mistral-Small-3.2-24B, judge Gemma-3-27B, at pinned revisions,
  served under the logical names in `config/experiment.yaml`.
- Dev papers: `config/dev_papers.txt` (shared set). Cell lists only from
  `scripts/build_cell_list.py`.
- Cell answer = aggregate of every node. Edges carry both artifacts. Tree
  free-text behaviour accepted.
- **Uzayr judges everyone's predictions.** Vrishab and Banu set
  `runs_judge: false`, skip the judge model, and hand their `runs/` to Uzayr.
- **Judge calibration runs on Uzayr's account, and is `probe` +
  `consistency` only** (`scripts/calibrate_judge.py`). Uzayr posts the numbers
  to the group before Phase B. Banu wrote the script; nobody else runs it.
- **No human labels in this study.** The `export-labels` and `agreement` modes
  (judge vs hand labels) are deliberately skipped by all three of us: part of
  the question is whether the Gemma judge can score on its own, without human
  verification. This is a scope decision, not an oversight. Do not run those
  modes, do not ask anyone to label, and do not list human agreement as a gate
  or a missing step. The code stays for a possible later re-run with human
  labels. Report judge scores as unverified by humans.
- Vrishab and Banu work in the Open OnDemand terminal (git on the cluster, the
  context files built by `scripts/slurm/build_context.sbatch`); Uzayr works
  from a laptop over SSH. Both routes are in the runbook.
- Explorer: no heavy work on login nodes; `module purge` drops the web proxy;
  SLURM does not create `logs/`.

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
object. 97 papers. Ground truth is an answer key with the same slots
(currently a model draft, marked as such; see the dataset README).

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
- **Scratch** (purged after 30 days inactive): venv, weights, LLM cache,
  `runs/`. All rebuildable by the provisioning job
  (`scripts/filled/provision.sbatch`, on a CPU compute node — never on a
  login node). Copy finished `runs/` somewhere safe.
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
