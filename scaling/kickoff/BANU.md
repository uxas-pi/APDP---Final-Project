> **Historical (2026-12-08): the day-one brief.** The current process, decisions
> and commands are in `CLAUDE.md` (CURRENT STATE) and `HPC_WORKFLOW.md`; where
> this file disagrees with them, they win.
>
> **Changed since (2026-12-11):** step 6, judge calibration, now runs on
> Uzayr's account (Uzayr judges everyone and holds the only judge model), and
> is `probe` + `consistency` only. The hand-label check below ("score the judge
> against hand labels") is out of scope: the study tests the judge without
> human verification. You have no calibration task. Do not download the judge
> model; keep `runs_judge: false`.

# Kickoff — Banu

Before you start: copy `config/owner.example.yaml` to `config/owner.yaml` and
fill it in. Your `topology` is `tree`, your `extra_rows` is `[]`.

Paste the block below as your first message in a new Claude Code session, from
the project root.

---

```
Read CLAUDE.md, TEAM.md, core/types.py, PIPELINE_SPEC.md and HPC_WORKFLOW.md in
full before anything else.

I am Banu. I own: metrics and the run manifest, the judge and scoring, the
merge script, and topologies/tree.py.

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
- Nothing I own is in the shared set, but everything I write reads the shared
  types. Import from core.types; never redefine a type locally.
- Neither Uzayr's agent nor Vrishab's orchestrator exists yet. Build against
  mock predictions. Do not wait for them.
- When a decision could reasonably go either way, ask me. Two sentences on the
  tradeoff, not an essay.

START HERE
Write tests/mocks.py::mock_predictions(n) first -- a list of n SlotPrediction
objects with controllable agreement, so I can test aggregation and scoring
behaviour at different levels of consensus.

Then Stage 5 from PIPELINE_SPEC.md: metrics/manifest.py. Pay particular
attention to atomic writes -- a cell is complete if and only if its
manifest.json exists, so a half-written manifest would make an incomplete cell
look finished and it would never be recomputed.

Then ask me for any cluster details still missing from config/owner.yaml, and
tell me which ones block progress now versus which can wait.
```

---

## Your sequence

| Step | What | Cluster? |
|---|---|---|
| 1 | `tests/mocks.py::mock_predictions(n)` | no |
| 2 | Stage 5: metrics and manifest | no |
| 3 | Stage 6: judge and scoring | no |
| 4 | Stage 7: `scripts/merge_results.py` | no |
| 5 | `topologies/tree.py` + property tests | no |
| 6 | **Judge calibration on the dev set** | yes |
| — | **INTEGRATION GATE — tag `core-v1`** | — |
| 7 | Dev sweep: tree, 10 papers | yes |
| 8 | Post dev numbers to the group | — |
| 9 | Full sweep: tree, 97 papers (388 cells) | yes |

## Your two load-bearing pieces

**The manifest is the study's evidence.** The course brief requires success,
total cost and wall-clock latency at every scale — those live in your file and
they must be written from the very first run, not added later. Keep
`critical_path_s` separate from `wall_clock_s`: the first is the floor implied
by the DAG's depth, the second is what was actually paid, and their ratio is
how we show orchestration overhead growing with n.

**Judge calibration gates the whole project.** Before anyone trusts a number:

- score 10 dev papers 3× each → judge self-consistency
- score the judge against hand labels → agreement with a human
- run the judge with no agent output at all → can it recover the answer from
  context alone?

If judge variance exceeds the gap we expect between n=16 and n=64, the
experiment cannot resolve the effect, and we need to know that before three
people spend GPU hours. Report these numbers to the group before Phase B.

**The merge is the safety net.** `merge_results.py` must refuse to combine runs
whose `core_sha256`, `config_sha256` or `dataset_sha256` disagree, and print
which runs differ. Three people working in parallel will drift at some point;
this is what catches it instead of the drift quietly becoming a finding.
