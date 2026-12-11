# HPC workflow — the runbook

This is how the study is run on Northeastern's **Explorer** cluster, as
established on 2026-12-09/11 by Uzayr's first full setup. Every number the
three of us compare depends on running it exactly this way. If a step here
does not work on your account, **stop and tell the team** rather than
improvising a different route: a "small" deviation (another vLLM, another GPU,
a hand-written cell list) silently becomes a difference between topologies.

Claude Code: this file wins over your own judgment on anything it covers.
Say clearly when something is not covered, and ask.

---

## 0. What must be identical for all three of us — and what enforces it

| Must match | Enforced by |
|---|---|
| The code that reaches the numbers (7 shared files) | `core_sha256` in every manifest; merge refuses a mismatch. Compare `python scripts/core_hash.py` with each other before any sweep |
| `config/experiment.yaml` | `config_sha256`; merge refuses |
| The 97 context files | `dataset_sha256` = `54f7809be451e1d09f747aab7f5c5c289410696fda3455102a9e1a1286d7c203`; every sweep job checks it before starting |
| Package versions (vLLM 0.19.1, torch 2.10.0 CUDA 12.8, …) | `requirements.lock` (committed); provisioning installs exactly it; every job checks it (`scripts/check_environment.py`) |
| Model weights | Pinned revisions in `scripts/provision_cluster.sh`; every job checks `.pinned_revision` |
| GPU | H200 (`--gres=gpu:h200:1`), driver supporting CUDA ≥ 12.8; every job checks |
| Model names | Served under the LOGICAL names in `experiment.yaml` (`mistral-small-3.2-24b-instruct`, judge `gemma-3-27b-it`) — never a local path |
| Dev papers | `config/dev_papers.txt` (shared set). `build_cell_list.py` uses it for `split: dev` |
| Cells | Always written by `scripts/build_cell_list.py`, never by hand |
| Judging | **Uzayr judges everyone's predictions and runs the judge calibration** (`probe` + `consistency` only; one judge server, one calibration, one account). Vrishab and Banu do not download the judge. **No human labels** (see section 5) |

Team decisions behind this (2026-12-09/11): the cell's answer is the aggregate
of every node; edges carry both artifacts; the tree's free-text behaviour at
convergent nodes is accepted; the dev papers are a seeded stratified draw;
judging is centralised with Uzayr; no shared first-prediction cache.

Who runs what: Uzayr `chain` + `independent` + the shared `n=1` row
(`--with-n1`); Vrishab `star`; Banu `tree`.

---

## 1. Explorer facts that shaped everything below

- **Login nodes must not run heavy work** (their login banner). On a login node
  only: `git`, editing, `sbatch`/`squeue`/`sacct`/`scontrol`, reading logs,
  the filler, `hf auth login`, building the cell list. Installs, downloads of
  models, tests, vLLM and sweeps run on compute nodes — as `sbatch` jobs, or
  inside `srun --pty bash`.
- **Partitions:** `gpu` (8 h max; 4 running / 8 submitted jobs per user) for
  sweeps and judging; `gpu-short` (2 h, higher priority) and `gpu-interactive`
  (2 h, `srun`) for tests; `short` (CPU, 48 h) for provisioning and the
  context build.
- **H200 nodes:** driver 570.86.15 = **CUDA 12.8**. That is why the stack is
  vLLM 0.19.1 / torch 2.10.0: every newer vLLM on PyPI needs CUDA 13. Ask for
  H200 explicitly; without a type SLURM may hand out a V100 or T4.
- **Modules:** `python/3.13.5` (the only Python) and `cuda/12.8.0`. Load the
  Python module **before** activating the venv, or its python fails with
  `libpython3.13.so.1.0: cannot open shared object file`.
- **Web proxy:** set at login by a module, so **`module purge` deletes it**.
  Provisioning and the context build keep it (they download); sweep and judge
  jobs clear it on purpose (they talk to vLLM on `localhost`). Already handled
  in the scripts — do not add `module purge` to anything that downloads.
- **SLURM does not create `logs/`.** A job whose log folder is missing dies with
  no log at all. The filler creates it; `mkdir -p logs` if in doubt.
- **Scratch** is purged after ~30 days unused. Models and venv are rebuildable
  by provisioning; copy finished `runs/` somewhere safe.
- **Course account:** set `cluster.account` in your `owner.yaml` (or delete
  the key if you have none).

---

## 2. Two ways in — pick yours

**A. Open OnDemand terminal (Vrishab, Banu).** The terminal is already on a
login node. The code comes from git, on the cluster:

```bash
git clone -b scaffold-metrics-scoring https://github.com/uxas-pi/APDP---Final-Project.git ~/APDP---Final-Project
```

Your working folder is `~/APDP---Final-Project/scaling` (set
`cluster.home_root: ~/APDP---Final-Project/scaling`). Update with `git pull`.
The context files are built on the cluster by a job (§4 step 6).

**B. Laptop + SSH (Uzayr).** Code is edited on the laptop and synced with the
`rsync` command `scripts/preflight.py` prints (it excludes and protects the
right things: never `dataset/`, never `CLAUDE.md`; it keeps `logs/` and
`requirements.lock` on the cluster). Needs an `~/.ssh/config` entry naming the
SSH key (`IdentityFile`), or rsync fails with `Permission denied (publickey)`.

Either way, **never commit** `config/owner.yaml`, `scripts/filled/`, `logs/` or
`dataset/` (all gitignored).

---

## 3. Where things live

```
<home_root>/                       code (A: ~/APDP---Final-Project/scaling, B: ~/glp1r-scaling)
    config/owner.yaml              yours, gitignored
    scripts/filled/                your filled job scripts, gitignored
    dataset/context/*.json         the 97 context files, gitignored (~1 MB)
    logs/                          job logs

/scratch/<you>/glp1r/              everything large (cluster.scratch)
    venv/                          ~10 GB, built from requirements.lock
    models/Mistral-Small-3.2-24B-Instruct-2506/   ~45 GB, the agent (everyone)
    models/gemma-3-27b-it/         ~52 GB, the judge (Uzayr only)
    runs/<experiment_id>/          cells.jsonl, results, environment/ records
    llm_cache/                     LLM responses, per person
```

**Never on the cluster during inference:** `dataset/answers/`, `dataset/keys/`.
The sweep job refuses to start if either exists. Only the judge needs keys,
and only Uzayr judges.

---

## 4. One-time setup (each person)

1. **Get the code** (§2).
2. **`config/owner.yaml`** from `config/owner.example.yaml`: `owner`,
   `topology`, `extra_rows: []` (Uzayr: `[independent]`), `runs_judge: false`
   (Uzayr: `true`), and the `cluster:` block — `user`,
   `scratch: /scratch/<you>/glp1r`, `home_root`, `partition: gpu`,
   `account`, `python_module: python/3.13.5`, `cuda_module: cuda/12.8.0`,
   `gpu_type: h200`, `cpu_partition: short`, `max_array_tasks: 8`,
   `max_running_tasks: 4`. Only `user`, `scratch`, `home_root` and `account`
   should differ between the three of us.
3. **Fill the scripts** (login node, light):
   ```bash
   module load python/3.13.5 && python3 scripts/fill_cluster_scripts.py
   ```
   If it says `No module named 'yaml'`: `python3 -m pip install --user pyyaml==6.0.4`.
   Re-run it after every `git pull` (preflight fails if a filled copy is stale).
4. **GPU check before anything big** (5 minutes):
   ```bash
   srun --partition=gpu-interactive --gres=gpu:h200:1 --cpus-per-task=4 --mem=16G --time=00:30:00 --pty bash
   nvidia-smi        # must show an H200 and "CUDA Version: 12.8" or higher
   exit
   ```
   If the CUDA version is lower or there is no H200: **stop, tell the team.**
5. **Provision** (CPU job; ~1.5 h the first time):
   ```bash
   sbatch scripts/filled/provision.sbatch
   ```
   Installs `requirements.lock` exactly (if the lock is missing, it was not
   committed yet — wait for it rather than building from `requirements.txt`),
   and downloads the agent at its pinned revision. With `runs_judge: true` it
   also downloads Gemma and stops once to ask for a Hugging Face login.
   Success: the log ends with `=== done ===` and `ok` lines for each model.
6. **Context files.** A (OnDemand):
   ```bash
   sbatch scripts/filled/build_context.sbatch
   ```
   (~5–15 min; rebuilds the 36 restricted-licence papers from Europe PMC in a
   throwaway clone, copies only `dataset/context/`, and refuses to finish
   unless `dataset_sha256` is the team's). B (laptop): rsync
   `dataset/context/` up, then
   `python3 scripts/dataset_digest.py dataset/context --expect` must say it
   matches.
7. **Preflight, on a compute node** (it runs the test suite):
   ```bash
   srun --partition=short --cpus-per-task=4 --mem=8G --time=00:20:00 --pty bash
   module load python/3.13.5 && source /scratch/<you>/glp1r/venv/bin/activate
   python scripts/preflight.py      # must print READY
   python scripts/core_hash.py      # post this digest to the group
   exit
   ```

---

## 5. Running

Every sweep and judge job first runs `scripts/check_environment.py`: wrong
packages, weights, GPU, driver or context files and it stops before vLLM
starts, saying what differs, and keeps a record in
`runs/<experiment_id>/environment/`.

1. **Cell list** (login node, seconds; uses the venv for its imports):
   ```bash
   module load python/3.13.5 && source /scratch/<you>/glp1r/venv/bin/activate
   python scripts/build_cell_list.py --runs-root /scratch/<you>/glp1r/runs/scaling_v1
   ```
   The split comes from `experiment.yaml` (`dev` = the 10 in
   `config/dev_papers.txt`; `final` = all 97, after the team switches it).
   Topologies come from your `owner.yaml`. Uzayr adds `--with-n1`. `--limit`
   is for smoke tests only — never merge its results.
2. **Submit** from your `home_root`:
   ```bash
   sbatch scripts/filled/sweep.sbatch
   ```
   8 array tasks, at most 4 running, each serving the agent on one H200 and
   running up to 64 cells at once. A timed-out task loses nothing:
   **resubmit the identical command** and finished cells are skipped.
3. **Order:** smoke test (one cell) → dev sweep → **post your dev numbers to
   the group** → `core-v1` tag → (team switches `experiment.split` to `final`
   by PR, everyone pulls and re-fills) → full sweep. The 87 sealed papers stay
   untouched until all three dev sweeps are done.

**Hand your results to Uzayr for judging.** After a sweep:
```bash
tar czf ~/runs_<owner>_<split>.tgz -C /scratch/<you>/glp1r/runs/scaling_v1 <topology>
```
and send the file to Uzayr privately (e.g. download it with the OnDemand Files
app). Never through the public repository. Uzayr unpacks it into Uzayr's
`runs/scaling_v1/`, judges everything with `judge.sbatch`, and merges with
`scripts/merge_results.py`. Keep your own copy.

**Judge calibration runs on Uzayr's account too** (decided 2026-12-11), because
the judge model and the keys exist only there. It is two checks:
- `probe` (GPU node, judge served): fake predictions -- empty, vague, another
  paper's -- must score about 0.
- `consistency` (laptop, on dev scores judged with 3 repeats): how noisy the
  judge is, and the smallest score gap it can still resolve.

Uzayr posts both to the group before Phase B. Banu wrote the script and does
not run it; Vrishab and Banu have no calibration task.

**No human labels in this study** (decided 2026-12-11, applies to all three of
us). The `export-labels` and `agreement` modes, which compare the judge with
hand-labelled scores, are skipped on purpose: part of what the project tests is
whether the Gemma judge can score predictions on its own, without human
verification. Do not run them, do not ask anyone to label, and do not treat
human agreement as a gate. The code is kept for a possible later re-run with
human labels. Wherever judge scores are reported, say they are not
human-verified.

---

## 6. Watching jobs

```bash
squeue -u <you>                                     # PD waiting, R running
squeue -u <you> --start                             # estimated start
tail -F logs/<name>_<jobid>.out logs/<name>_<jobid>.err
sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed
scancel <jobid>                                     # cancel (nothing is lost)
```

| Symptom | Cause | Fix |
|---|---|---|
| Job vanishes, no log at all | `logs/` missing | `mkdir -p logs`, resubmit |
| `Connection to pypi.org timed out` in provisioning | web proxy lost | use the current `provision_cluster.sh` (keeps it) |
| `libpython3.13.so.1.0: cannot open shared object file` | venv used without the module | `module load python/3.13.5` first |
| `ENVIRONMENT CHECK FAILED` | your setup differs from the team's | read the listed reasons; re-provision / `git pull` + re-fill / rebuild context — never edit the check |
| `FATAL: vLLM died during startup` | see `logs/vllm_*.log` | post the log to the group |
| `Permission denied (publickey)` (laptop route) | SSH key not configured | `~/.ssh/config` with `IdentityFile` |
| `(Priority)` for a long time | busy queue | wait; a shorter `--time` can start sooner |

---

## 7. Never

- Heavy work on a login node.
- Edit a shared-set file (`scripts/core_hash.py` lists them) or `experiment.yaml`
  on your own: PR, review, re-tag, everyone re-runs.
- Put the answer key on the cluster during inference, or results/context into
  the public repository.
- Use another GPU type, another vLLM/torch, other weights, a hand-made cell
  list, or `--limit` results in a merge.
- Mix results from different `core_sha256` values.
