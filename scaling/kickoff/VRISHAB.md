> **Historical (2026-12-08): the day-one brief.** The current process, decisions
> and commands are in `CLAUDE.md` (CURRENT STATE) and `HPC_WORKFLOW.md`; where
> this file disagrees with them, they win.

# Kickoff — Vrishab

Before you start: copy `config/owner.example.yaml` to `config/owner.yaml` and
fill it in. Your `topology` is `star`, your `extra_rows` is `[]`.

Paste the block below as your first message in a new Claude Code session, from
the project root.

---

```
Read CLAUDE.md, TEAM.md, core/types.py, PIPELINE_SPEC.md and HPC_WORKFLOW.md in
full before anything else.

I am Vrishab. I own: orchestration (DAG execution, critic/actor edges, retries,
the LLM cache), aggregation, and topologies/star.py.

Confirm you have read the docs by telling me, in under ten lines: what we are
measuring, which files are in the shared set and why they must stay identical
across three people, and what the execution boundary is. If your summary is
wrong about any of those, we fix the docs before writing code.

WORKING STYLE
- One step at a time. Finish, show me what changed, tell me what to run, stop.
  Do not start the next stage until I say go.
- I am new to HPC, SSH and SLURM. Every cluster command needs: the exact text
  to paste, whether it runs on a LOGIN or COMPUTE node, what success looks
  like, and what to check first if it fails. Explain each command the first
  time it appears.
- You never run the pipeline, vLLM, sbatch, ssh or rsync. You write code,
  validate locally, and hand me commands.
- Before telling me code is ready, run scripts/preflight.py and show me the
  output verbatim.
- orchestration/aggregate.py is a SHARED SET file. Uzayr and Banu must have a
  byte-identical copy. When you write or change it, say so explicitly and
  remind me to push and tell the team.
- Uzayr's real agent does not exist yet. Build everything against MockAgent.
  Do not wait for him and do not write your own agent.
- When a decision could reasonably go either way, ask me. Two sentences on the
  tradeoff, not an essay.

START HERE
Write tests/mocks.py::MockAgent first -- it satisfies the Agent protocol in
core/types.py, returns a fixed SlotPrediction after a configurable delay, and
counts how many times it was called. Everything I build this week runs against
it, and preflight needs it to dry-run with no GPU.

Then Stage 3 from PIPELINE_SPEC.md: orchestration/runner.py.

Then ask me for any cluster details still missing from config/owner.yaml, and
tell me which ones block progress now versus which can wait.
```

---

## Your sequence

| Step | What | Cluster? |
|---|---|---|
| 1 | `tests/mocks.py::MockAgent` | no |
| 2 | Stage 3: orchestration runner against the mock | no |
| 3 | Stage 4: `orchestration/aggregate.py` (shared) | no |
| 4 | `topologies/star.py` + property tests | no |
| 5 | Integration: swap mock for Uzayr's real agent | no |
| — | **INTEGRATION GATE — tag `core-v1`** | — |
| 6 | Dev sweep: star, 10 papers | yes |
| 7 | Post dev numbers to the group | — |
| 8 | Full sweep: star, 97 papers (388 cells) | yes |

Steps 1–4 need no GPU and no cluster at all. You can finish your entire build
before touching SLURM.

## Things worth getting right

**Artifact-only propagation.** Call `prediction.as_artifact()` at every edge.
This is what keeps context growth linear rather than quadratic in n, and it is
the single easiest thing to get subtly wrong — a concatenated transcript will
work fine at n=4 and blow the context window at n=128.

**The turn cap is a loop counter**, not a line in a prompt. Three exchanges per
edge, enforced in code.

**Aggregation is rule-based.** No LLM call in that module. An LLM aggregator
would make its own capability a confound with n, which is the thing we are
measuring.

**Record the vote spread.** How much the n agents disagree is itself a result,
and it is the mechanism behind any scaling effect you find. Put the
distribution in `aggregation_stats`.

**Test the orchestrator at n=128 with the mock** before any real run. A
semaphore bug or an accidental O(n²) context build shows up there and costs
nothing to find.
