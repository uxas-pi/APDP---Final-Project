# GLP-1R small-molecule prediction benchmark

A dataset for testing whether **more AI agents predict a paper's findings more accurately**
(group sizes 1, 4, 16, 64, 128).

Each paper is split in two. Agents see the **setup** — what the researchers set out to do and
how they did it. The **findings** are held back and used to score the prediction.

**Read this file before changing anything in the dataset.** Two rules matter most:
`dataset/context/` and `dataset/answers/` must never be loaded together, and nothing under
`dataset/` is edited by hand — it is all generated, so you change an input and rebuild.

## First time setup

```
git clone https://github.com/uxas-pi/APDP---Final-Project.git
cd APDP---Final-Project
pip install -r requirements.txt
```

Run every command below from the repository root (the folder containing `README.md`).

**This repository holds the text of 61 of the 97 papers.** That is expected — see
[Why 61 papers of text, not 97](#why-61-papers-of-text-not-97). To get all 97:

```
python -m glp1r_bench.download --only config/restricted_licence_papers.txt
python -m glp1r_bench.build_dataset
python -m glp1r_bench.build_dataset --verify        # must print VERIFY: OK
```

The download takes a few minutes and needs no account. After it, `dataset/context/` holds
97 files instead of 61.

## Contents

```
dataset/
  corpus_frozen.json        all 97 papers: IDs, title, category, tier, licence,
                            pull date, sha256 of the raw file, selection reason
  corpus_frozen.sha256
  raw/<PMCID>.xml           original article, untouched
  context/<PMCID>.json      AGENTS READ THIS  — introduction + methods, redacted
  answers/<PMCID>.json      SCORING READS THIS — results + discussion + conclusions
  audit/<PMCID>.log         what was cut from that paper, and why

glp1r_bench/                the pipeline that produced all of the above
config/                     selection rules and the reason each paper is included
data/paper_records.jsonl    one line per paper: the three context fields and
                            every leaking sentence that was removed
data/manifest_dataset.jsonl where each paper came from (needed to re-download)
```

`context/` and `answers/` are separate directories on purpose. **Never load both into the same
script, prompt or data structure.** Give the agent code a loader that can reach `context/`
only, and scoring a separate one. If the two ever meet, every run is contaminated and nothing
in the output will look wrong — you will not catch it later.

## The corpus

**97 papers** on small molecules acting on the GLP-1 receptor, from Europe PMC.
63 act at the receptor itself; 34 act elsewhere in the GLP-1 system.
By evidence type: 36 animal, 31 cell/biochemical, 25 clinical, 5 structural. Published 2008–2026.

291 sentences that revealed a paper's own findings were removed from the agent-visible text
after an independent review of all 97 papers. Every removal is listed in
`data/paper_records.jsonl` and in that paper's `audit/` log.

**The answer slots are filled — by a model, not a human.** All 97 keys now carry the six
structured fields (`primary_finding`, `direction_of_effect`, `primary_outcome_met`,
`mechanism_proposed`, `null_or_negative_results`, `authors_stated_limitation`), written from
each paper's own results, discussion and conclusions. Every record records this plainly:

```
"annotator": "claude-opus-5 (MODEL DRAFT, not human-verified; see CLAUDE.md rule 5)",
"agreement_checked": false
```

Treat the draft as a head start on annotation, not as ground truth. Scoring model predictions
against a model-written key measures a model against itself. Two independent human annotators
still need to review it so that inter-annotator agreement can be measured; until then
`agreement_checked` stays `false`.

The slots live in `data/annotations.jsonl` and the build copies them into `answers/`. To
correct one, edit that file and rebuild — never edit `answers/` directly.

## Why 61 papers of text, not 97

Article text is published here for the **61 papers licensed CC BY**. The other 36 are
CC BY-NC-ND, CC BY-NC, or have no licence recorded. `context/` and `answers/` are derivative
works, and a no-derivatives licence does not permit redistributing those. Their IDs are in
`config/restricted_licence_papers.txt`; all 97 are listed in `corpus_frozen.json`.

To rebuild the complete 97-paper dataset locally:

```
python -m glp1r_bench.download --only config/restricted_licence_papers.txt
python -m glp1r_bench.build_dataset
python -m glp1r_bench.build_dataset --verify      # must print VERIFY: OK
```

The result is identical to the full dataset: every derived file is regenerated
deterministically from the raw XML plus the configs and review records in this repository.

Requirements: Python 3.12, `requests`, `lxml`. Optional `tiktoken` for exact token counts;
without it `token_count` is an estimate (characters ÷ 4) and says so.

## Verifying what you have

```
python -m glp1r_bench.build_dataset --verify
```

Checks file hashes against `corpus_frozen.json`, that the file sets match, that the JSON keys
are exactly right, and that no answer content has leaked into a context file.
