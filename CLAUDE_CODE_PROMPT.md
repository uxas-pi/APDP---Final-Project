# Task: generate the answer key for a paper-prediction benchmark

## What this project is

I'm building a benchmark that tests whether AI agent predictions improve as the
number of agents increases (n = 1, 4, 16, 64, 128). Each agent reads a research
paper with its findings stripped out — only introduction and methods — and
predicts what the authors concluded. Those predictions get scored against ground
truth.

**You are building the ground truth.** You are not predicting anything. You have
access to the actual results and discussion text, and your job is to distil what
each paper actually found into a fixed set of fields.

The corpus is 85 open-access GLP-1R papers (2024–2026): 75 in vivo animal
studies, 7 cell/mechanism studies, 3 structural studies.

## Input

`dataset/answers/<PMCID>.json` — one per paper, each containing:

```json
{
  "paper_id": "PMC12345678",
  "pmid": "...",
  "category": "in_vivo | cell_mech | structural",
  "source_sections": {
    "results": "...",
    "discussion": "...",
    "conclusions": "..."
  },
  "slots": null
}
```

The `source_sections` are the paper's own words, extracted from JATS XML. Section
keys vary between papers — some have `results` and `discussion`, some have
`conclusion`, some combine them. Read whatever is there.

## Output

Write `dataset/keys/<PMCID>.json` for each paper:

```json
{
  "paper_id": "PMC12345678",
  "slots": {
    "primary_finding": "...",
    "direction": "increase | decrease | no_change | mixed | not_applicable",
    "hypothesis_supported": "yes | no | partial",
    "mechanism": "..." or null,
    "null_results": ["...", "..."],
    "unexpected": "..." or null
  },
  "confidence": {
    "primary_finding": "high | medium | low",
    "direction": "high | medium | low",
    "hypothesis_supported": "high | medium | low"
  },
  "evidence": {
    "primary_finding": "the sentence or two from source_sections this came from",
    "hypothesis_supported": "..."
  },
  "notes": "anything ambiguous, or null",
  "generated_by": "claude-code",
  "generated_at": "ISO timestamp"
}
```

## Field definitions

**`primary_finding`** — One or two sentences stating what the paper's main
experiment showed. Specific, not vague. Include the intervention, the model
system, and the outcome.

- Good: "Semaglutide reversed mechanical allodynia in streptozotocin-induced
  diabetic mice, restoring von Frey thresholds to near-baseline by week 6."
- Bad: "The treatment had beneficial effects on the measured outcomes."

If the paper has several co-equal findings, state the one the authors foreground
in their conclusions, and mention the others in `notes`.

**`direction`** — The direction of the primary effect.
- `increase` / `decrease` — the primary outcome measure moved that way
- `no_change` — tested and no significant effect
- `mixed` — effects in both directions across primary outcomes
- `not_applicable` — the finding has no direction (common for structural papers,
  where the result is a conformation or binding mode rather than a magnitude)

**`hypothesis_supported`** — Did the paper's stated objective get met?
`yes` / `no` / `partial`. Use `partial` when some predicted effects appeared and
others didn't. Do not default to `yes`; papers reporting partial or negative
results exist and matter to this benchmark.

**`mechanism`** — The mechanism the authors propose for their finding, in one
sentence. `null` if they propose none. Do not infer a mechanism they didn't state.

**`null_results`** — A list of things the paper tested that showed no effect, no
significant difference, or failed to replicate an expected result. Empty list if
none. **Look specifically for these** — they're easy to miss because they're
usually buried mid-results, but they're the most important field in this
benchmark. Include negative controls only if the authors treat them as a finding.

**`unexpected`** — Anything the authors explicitly flag as surprising, contrary
to expectation, or contrary to prior literature. `null` if nothing.

## Rules

1. **Only what the paper says.** Do not add domain knowledge, do not infer beyond
   the text, do not resolve ambiguity by guessing. If the text doesn't support a
   field, use `null` and say so in `notes`.

2. **Evidence is mandatory** for `primary_finding` and `hypothesis_supported`.
   Quote or closely paraphrase the source sentence. This is how a human verifier
   checks your work quickly.

3. **Flag low confidence honestly.** A `low` confidence rating is more useful to
   me than a confident guess. Papers with vague conclusions, multiple competing
   findings, or heavy hedging should be marked `low` and explained in `notes`.

4. **Structural papers need care.** `direction` will often be `not_applicable`.
   The finding is usually a structural or binding observation, not a magnitude
   change. Don't force it into increase/decrease.

5. **Don't normalise away disagreement.** If the results and discussion sections
   emphasise different things, say so in `notes` rather than silently picking one.

6. **No cross-paper consistency pass.** Each paper is judged on its own text.
   Don't harmonise phrasing across papers or let one paper's framing influence
   another's.

## Process

1. Read `dataset/answers/` to see how many papers there are and what the section
   keys look like in practice.
2. Process papers one at a time. Write each key file as you go, so a crash
   doesn't lose completed work.
3. Skip any paper whose key file already exists (resumable).
4. When done, write `dataset/keys/_summary.json` with:
   - total processed
   - distribution of `direction` values
   - distribution of `hypothesis_supported` values
   - count of papers with non-empty `null_results`
   - list of all papers where any confidence is `low`
   - count by category

## What I'll do next

I'm going to hand-verify these against the source text. The `evidence` and
`confidence` fields are what make that fast, so take them seriously — a key with
weak evidence pointers costs me more time than one that's slightly slower to
generate.

Flag anything structural about the corpus you notice along the way: papers that
seem mis-categorised, answer sections that look truncated, or systematic problems
with how the text was extracted.
