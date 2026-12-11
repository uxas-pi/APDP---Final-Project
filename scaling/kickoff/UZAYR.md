> **Historical (2026-12-08): the day-one brief.** The current process, decisions
> and commands are in `CLAUDE.md` (CURRENT STATE) and `HPC_WORKFLOW.md`; where
> this file disagrees with them, they win.

# Kickoff — Uzayr

Before you start: copy `config/owner.example.yaml` to `config/owner.yaml` and
fill it in. Your `topology` is `chain`, your `extra_rows` is `[independent]`.

Paste the block below as your first message in a new Claude Code session, from
the project root.

---

```
Read CLAUDE.md, TEAM.md, core/types.py, PIPELINE_SPEC.md and HPC_WORKFLOW.md in
full before anything else.

I am Uzayr. I own: the loader and leakage guard, the n=1 anchor agent with its
prompt and schema, and topologies/chain.py. I also run the shared n=1 row and
the independent control row that my two teammates' analyses depend on.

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
- agents/prompt.py and agents/schema.py are SHARED SET files. Vrishab and Banu
  must have byte-identical copies. When you write or change them, say so
  explicitly and remind me to push and tell the team.
- When a decision could reasonably go either way, ask me. Two sentences on the
  tradeoff, not an essay.

START HERE
Stage 0 from PIPELINE_SPEC.md: the leakage guard. Build agents/loader.py using
the allowlist approach the spec describes, plus tests/test_leakage_guard.py
with both the behavioural and static layers. Also write tests/mocks.py with
mock_context(), since Vrishab and Banu need it to work in parallel with me --
that comes first, before my own agent code.

Then ask me for any cluster details still missing from config/owner.yaml, and
tell me which ones block progress now versus which can wait.
```

---

## Your sequence

| Step | What | Cluster? |
|---|---|---|
| 1 | `tests/mocks.py::mock_context()` — unblocks the others | no |
| 2 | Stage 0: loader + leakage guard | no |
| 3 | Stage 1: prompt, schema, agent | no |
| 4 | Interactive smoke test, then one cell | yes |
| 5 | Evaluate the anchor agent on 10 dev papers | yes |
| 6 | `topologies/chain.py` + property tests | no |
| — | **INTEGRATION GATE — tag `core-v1`** | — |
| 7 | Dev sweep: chain + independent, 10 papers | yes |
| 8 | Post dev numbers to the group | — |
| 9 | Full sweep: chain, independent, n=1 row | yes |

Steps 1–3 are the critical path for the whole team. Vrishab and Banu can build
against mocks, but nothing integrates until your agent lands.

Your step 5 number — the anchor agent's standalone score on 10 dev papers — is
the baseline every other result in the project is measured against. Post it.

## Your run volume

Larger than the others, because you carry the shared rows:

- chain: 388 cells
- independent: 388 cells
- shared n=1: 97 cells

Run `python scripts/estimate_budget.py --topologies chain,independent` for the
call and GPU-hour estimate.
