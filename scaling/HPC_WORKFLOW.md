# HPC workflow

Code is written on your laptop. Inference and judging run on the cluster.
Analysis happens back on a laptop, once, on the merged results.

Each of the three of us has our own cluster account, scratch directory and
sweeps. Nothing here needs coordinating during Phase B.

Cluster-specific values are placeholders in `<BRACKETS>` — fill them in
`config/owner.yaml`. Your cluster's docs are authoritative over anything here.

---

## 1. Login nodes vs compute nodes

This distinction causes most first-time HPC mistakes.

**Login node** — what you get when you `ssh` in. Shared by everyone, no GPU,
strict CPU limits, and jobs that hog it get killed by an admin. Use it for:
editing, `rsync`, submitting jobs, downloading weights, building the venv.

**Compute node** — allocated by SLURM, has the GPU, runs your actual work.
Reached by `sbatch` (submit a script, runs when resources free up) or
`srun --pty bash` (interactive shell, good for debugging).

Both have outbound internet here, but that does not make the login node a
place to run jobs. The rule is about CPU and courtesy, not network.

---

## 2. Where things live

**Laptop** — everything: code, full dataset, keys, analysis, results.

**Home on the cluster (75 GB, persistent)** — a few MB:

```
~/glp1r-scaling/
    core/ agents/ topologies/ orchestration/ scoring/ metrics/ scripts/ config/
    requirements.txt
    dataset/context/*.json          97 files, ~1 MB
```

**Scratch (purged after 30 days inactive)** — everything large:

```
<SCRATCH>/glp1r/
    venv/                           ~10 GB
    models/<AGENT_MODEL>/           ~15 GB
    models/<JUDGE_MODEL>/           ~15 GB
    tool_cache/                     agent tool responses, for reproducibility
    runs/<experiment_id>/           your output
    hf_cache/
```

All of scratch is rebuildable by one script. None of it is precious.

**Never uploaded during Phase 1:** `dataset/answers/`, `dataset/keys/`,
`dataset/raw/`, `analysis/`.

---

## 3. Resource specifications per run

Check against your cluster's actual partitions. Reasoning given so you can adapt.

| Step | Node | GPU | CPU | RAM | Time | Array |
|---|---|---|---|---|---|---|
| Provisioning | login | none | default | default | ~40 min | — |
| Interactive smoke test | compute | 1 | 8 | 64 GB | 30 min | — |
| Single cell (n=1, 1 paper) | compute | 1 | 8 | 64 GB | 30 min | — |
| Dev sweep (10 papers) | compute | 1 | 8 | 64 GB | 2 h | 0–3 |
| Full sweep (97 papers) | compute | 1 | 8 | 64 GB | 8 h | 0–15 |
| Judging | compute | 1 | 8 | 64 GB | 2 h | — |

**GPU memory.** A 7–8B model in bf16 needs ~16 GB for weights plus KV cache.
On a 40 GB card this is comfortable at `concurrency: 32`. On 24 GB it is tight
— drop `concurrency` to 8–12 and add `--gpu-memory-utilization 0.90`. A 14B
model needs 40 GB as a floor.

**Why 1 GPU per task.** A 7–8B model fits on one card, and vLLM batches
concurrent requests on a single GPU far better than splitting a model across
several. More array tasks is the right way to use more GPUs.

**Why generous time limits.** A timeout costs nothing — completed cells are
skipped on resubmission. Overestimate.

**Array size.** `K=16` gives each task ~25 cells of your 388 and pays vLLM
startup (1–3 min) once per task. Lower it if your site caps concurrent tasks;
the work redistributes automatically.

---

## 4. Verify before anything else

```bash
srun --partition=<PARTITION> --gres=gpu:1 --time=00:30:00 --cpus-per-task=8 \
     --mem=64G --pty bash

hostname                          # you are on a compute node now
nvidia-smi                        # which GPU, how much memory
ls ~/glp1r-scaling                # is home mounted here?
ls <SCRATCH>/glp1r                # is scratch?
curl -sI https://huggingface.co | head -1   # internet from compute?
exit
```

If home is **not** mounted on compute nodes, code must move to scratch too and
the layout changes. Find this out now.

---

## 5. Provisioning

On a **login node**:

```bash
bash scripts/provision_cluster.sh
```

Builds the venv from the pinned `requirements.txt` and downloads both models
into scratch. 30–40 minutes, mostly weights. Idempotent — skips what is already
there, so re-running after a purge is safe.

Jobs never download anything. They set `HF_HUB_OFFLINE=1` so a missing or
changed file fails loudly instead of silently pulling a different revision
mid-sweep.

Most clusters purge on access time, so scratch used weekly is never collected.
If you expect a gap over three weeks, re-run this afterwards.

---

## 6. Syncing

### Code, every time it changes

```bash
rsync -avz --delete \
  --exclude 'runs/' --exclude 'dataset/' --exclude '.git/' \
  --exclude '__pycache__/' --exclude '.venv/' --exclude 'analysis/' \
  ./ <USER>@<LOGIN_HOST>:~/glp1r-scaling/
```

`-a` preserves permissions, `-v` lists what moved, `-z` compresses in transit,
`--delete` makes the cluster an exact mirror. `runs/` is excluded in this
direction so a stale local copy can never clobber results.

### Context files, once

```bash
rsync -avz ./dataset/context/ <USER>@<LOGIN_HOST>:~/glp1r-scaling/dataset/context/
```

Verify 97 files arrived. A silent partial transfer is a corpus mismatch you
would not otherwise notice, and `dataset_sha256` would then differ from your
teammates' and block the merge.

### Keys, only before Phase 2

```bash
rsync -avz ./dataset/keys/ <USER>@<LOGIN_HOST>:~/glp1r-scaling/dataset/keys/
```

Not earlier. `sweep.sbatch` refuses to start if keys are present.

### Results, back to the laptop, after every job

```bash
rsync -avz <USER>@<LOGIN_HOST>:<SCRATCH>/glp1r/runs/ ./runs/
rsync -avz <USER>@<LOGIN_HOST>:<SCRATCH>/glp1r/tool_cache/ ./tool_cache/
```

Never with `--delete`. These live in scratch; anything not copied is what a
purge would cost you. The tool cache matters for reproducibility too.

---

## 7. The resumability contract

A completed cell is never recomputed.

**A cell is one `(topology, n, paper_id, repeat)` tuple.** Your share is 388
(97 papers × 4 agent counts); Uzayr additionally has the shared n=1 row and the
independent control row.

```
<SCRATCH>/glp1r/runs/<experiment_id>/<topology>/n<N>/<paper_id>/r<repeat>/
    nodes/*.json        per-node checkpoints, written as each node finishes
    prediction.json     the aggregated slot object
    manifest.json       written LAST, atomically, only on success
```

**A cell is complete if and only if `manifest.json` exists.** It is written to
`.tmp` then `os.replace`d as the final action of a successful cell. A cell that
died mid-way keeps its node checkpoints and reuses them next time.

So resubmitting the whole sweep is free and safe. A job that hits its
wall-clock limit at cell 300 resumes at 301 when you resubmit the identical
script.

Phase 2 uses the same contract with its own manifest, so judging is separately
resumable and rerunnable without touching inference.

---

## 8. Watching a job

```bash
squeue -u <USER>                     # queued and running
tail -f logs/sweep_<JOBID>_0.out     # live output from array task 0
sacct -j <JOBID> --format=JobID,State,Elapsed,MaxRSS,ExitCode   # after
scancel <JOBID>                      # cancel the whole array
scancel <JOBID>_3                    # cancel one task
```

Cancelling or timing out loses nothing. Resubmit the same script.

---

## 9. First run, in order

1. Section 4's interactive check. Confirm GPU, home, scratch, internet.
2. `provision_cluster.sh` on a login node.
3. Sync code and context. Verify 97 files arrived.
4. Interactive session: start vLLM by hand, `curl` its `/health`. Catches
   driver, CUDA and memory problems that a batch job reports opaquely.
5. One cell as a single job. Read its manifest.
6. Dev sweep: your topology, 10 papers. **Post the numbers to the group.**
7. Full sweep: your topology, 97 papers.
8. Pull results down and push them to shared storage for the merge.

Step 5 takes two minutes and catches nearly every configuration error that
would otherwise waste a full array.
