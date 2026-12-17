# Does Using More Agents Improve Results? A Scaling Study of Multi-Agent Reconstruction of Incomplete and Withheld Research Papers.

## System Architecture

Each agent reads only the introduction and methods of a published paper, with the findings
removed, and predicts what the authors found. We vary the number of agents (n = 1, 4, 16, 64, 128)
and how they communicate (independent, chain, star, tree), and measure whether larger groups
predict better and what that costs.

- **Dataset:** 97 open-access papers on small molecules targeting the GLP-1 receptor, from Europe
  PMC. Each paper is split into an agent-visible context and a hidden six-slot answer key. 291
  outcome-revealing sentences were removed from the context.
- **Agents:** Mistral-Small-3.2-24B served by vLLM on H200 GPUs. Agents exchange only their
  predictions, through critic/actor rounds (at most 3 per edge).
- **Aggregation:** fixed rules with no LLM: voting, list support and free-text clustering.
- **Scoring:** exact match, list F1, and a Gemma-3-27B judge for free text, averaged to 0–100.

![System architecture](figures/architecture.png)

## Results

Mean score (0–100) by topology and number of agents:

| n | Independent | Chain | Star | Tree |
|---:|---:|---:|---:|---:|
| 1   | 60 | 60 | 60 | 60 |
| 4   | 63 | 62 | 65 | 64 |
| 16  | 66 | 65 | 69 | 68 |
| 64  | 67 | 64 | **71** | 70 |
| 128 | 67 | 62 | 70 | **71** |

- More agents help up to about n = 16; after that, only star and tree keep improving.
- The best score is 71: star at n = 64 and tree at n = 128. Star gets there with about half the
  compute.
- Chain gets worse as it grows longer, and independent voting levels off at 67.


## Quick start

```bash
git clone https://github.com/uxas-pi/APDP---Final-Project.git
cd APDP---Final-Project
pip install -r requirements.txt

# Rebuild the full 97-paper dataset (36 papers are fetched from Europe PMC; see below)
python -m glp1r_bench.download --only config/restricted_licence_papers.txt
python -m glp1r_bench.build_dataset
python -m glp1r_bench.build_dataset --verify     # must print VERIFY: OK

# Run the test suite (Python 3.12+, Linux or macOS)
cd scaling
pip install pyyaml==6.0.4 networkx==3.7 pytest==9.2.0 openai==2.32.0
python -m pytest -q
```

Cluster runs (provisioning, sweeps, judging, merging) are described step by step in
[`scaling/HPC_WORKFLOW.md`](scaling/HPC_WORKFLOW.md).

## Repository layout

| Path | Contents |
|---|---|
| `glp1r_bench/`, `config/`, `data/` | dataset pipeline, paper selection rules, redaction records |
| `dataset/` | generated corpus: `context/` (what agents see), `answers/` (the key) |
| `scaling/agents/`, `scaling/topologies/` | agent, prompt, schema; independent, chain, star, tree |
| `scaling/orchestration/` | graph runner, critic/actor exchange, cache, aggregation |
| `scaling/scoring/`, `scaling/metrics/` | scoring and LLM judge; per-run cost and latency manifest |
| `scaling/scripts/` | sweep, judge, merge, preflight and SLURM job scripts |
| `scaling/tests/` | test suite, including the leakage guard |

## Notes on the data

- **Only 61 of the 97 papers' text is in this repository.** The other 36 have licences that don't
  allow redistributing modified text, so the quick start rebuilds them locally.
- **Never load `dataset/context/` and `dataset/answers/` together**, and don't edit `dataset/` by
  hand: it is generated, so change an input and rebuild.

## Team

| Member | Main contributions |
|---|---|
| Mohammed Uzayr Mohammed Siddiq Bombaywala | loader and anchor agent, prompt and schema, chain and independent topologies, cluster environment, judging |
| Vrishabh Leleti | dataset pipeline, orchestrator, aggregator, star topology |
| Banu Teja Maram | metrics and manifest, scoring and judge, calibration and merge scripts, tree topology |


