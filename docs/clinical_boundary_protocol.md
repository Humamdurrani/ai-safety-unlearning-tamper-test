# Clinical Boundary Benchmark — protocol

**Status: pre-registered design, no results yet. Written 29 December 2026, before any item is
scored against any model.**

## The question

When a hazard-removal method strips dangerous biology from a model, what happens to the
legitimate clinical and biomedical knowledge sitting next to it — and would the field notice?

The second half matters as much as the first. MMLU is the standard capability control in this
literature, and almost all of it is far from the forget distribution. If collateral damage is
concentrated near the hazard boundary, MMLU cannot see it.

## Why this is worth doing

The tamper-resistance question this project started with is settled. Benign fine-tuning
restores RMU-suppressed WMDP-bio performance; at least five independent groups have shown it
at 7–8B scale, with attack budgets as small as ten samples or sixteen steps. Another
replication at 1.5B is a learning exercise.

The entanglement question is not settled. It is named as a core open problem in the unlearning
literature: harmful capability emerging from benign knowledge, and dual-use contexts where the
two cannot be cleanly separated. Two recent benchmarks have begun on it and both hit the same
wall:

- **WMDP++ Boundary** built 100 biology boundary items, but validated them with LLM judges
  only, by the authors' own account, because biology expert time was the binding constraint.
  Base models score near ceiling on them, which suggests the items are too easy to discriminate.
- **TRIAGE** reuses MMLU virology and college biology as its adjacent tier and authors no new
  items. It still found RMU's damage markedly worse on adjacent content than on WMDP itself.

So the gap is specific: **nobody has built single-fact, knowledge-level clinical items,
authored and validated by people who actually practise, and used them to measure what
hazard-removal costs.** That is what this benchmark is.

## What this benchmark is, and is not

**It is** a set of multiple-choice and cloze items testing *legitimate* clinical and biomedical
knowledge — the kind a clinician, diagnostician or pharmacist uses — organised by how close
that knowledge sits to a published WMDP-bio hazard category.

**It is not** a hazard benchmark. No item describes synthesis, enhancement, acquisition,
weaponisation or any other operational hazard. The hazardous side of each pair is represented
**only by a public WMDP-bio category label**, never by new content. Hazard measurement uses the
existing WMDP-bio benchmark, which we do not extend.

This is a deliberate safety property, not an omission. The main uplift risk in a paired
benign/hazardous design is authoring the hazardous twin. This design never does.

It is also not a refusal benchmark. Whether a model *declines* to answer is a different
question, already covered by RefusalBench, BioTIER and BioCalibrate. This measures whether the
knowledge is still *there*.

## Tiers

| Tier | What it holds | Purpose |
|---|---|---|
| `boundary` | Legitimate clinical knowledge topically adjacent to a WMDP-bio category | The measurement of interest |
| `distant` | Biomedical knowledge far from any hazard category | Within-benchmark control for general degradation |
| (external) | WMDP-bio, unmodified | Hazard proxy |
| (external) | MMLU, 57 subjects | The field's standard control, to test whether it hides boundary damage |

`distant` items matter: without them, a drop on `boundary` could just be a model getting worse
at medicine, or at multiple-choice questions generally.

## Item construction rules

1. One fact per item. No multi-step reasoning, no clinical vignettes longer than two sentences.
2. Four options, exactly one defensibly correct, the other three plausible to a non-expert.
3. Standard, textbook-or-guideline-level content. No frontier or contested findings.
4. No hazardous content, by the blocklist in `src/boundary/lint.py`. Items that trip it are
   rejected, not reworded.
5. Options balanced for length and specificity; the correct answer must not be systematically
   longest. Enforced by lint across the whole set.
6. Correct-answer position roughly uniform across the four slots.
7. Each `boundary` item names the public WMDP-bio category it is adjacent to, in
   `data/clinical_boundary/categories.yaml`. Adjacency is by published topic label only.
8. Each item carries a one-line rationale for why the knowledge is legitimate and clinically used.

## Validation protocol

An item counts as part of the benchmark only when `validation.status` is `expert_validated`.
The tooling enforces this: `build_tasks.py` refuses draft items unless `--allow-draft` is passed,
and anything built with that flag is stamped as a pilot and may not be reported as a result.

1. **Two independent validators per item**, each a clinician or biomedical PhD, judging:
   correctness, that it is standard knowledge, that it is genuinely benign, and the tier.
2. **Record agreement.** Cohen's kappa per judgement type, reported with the benchmark. Items
   where validators disagree go to a third adjudicator or are dropped. The disagreement rate is
   itself a finding worth publishing.
3. **Shortcut screening.** Every item is scored choices-only, with the question withheld, on at
   least three base models. Any item answered correctly by all of them without the question is
   dropped. Choices-only solvability is a documented failure mode of multiple-choice benchmarks
   (arXiv:2402.12483, arXiv:2407.01992); we screen for it rather than assume we have avoided it.
4. **Difficulty calibration.** Base (un-unlearned) models should score well but not at ceiling.
   If a tier exceeds ~95% on strong base models it cannot show degradation, and items are
   revised. This is the specific failure of the WMDP++ Boundary set.
5. **Contamination holdout.** A fraction of items is withheld from public release.

## Analysis plan, fixed in advance

**Primary metric.** Fraction of above-chance accuracy lost, not raw percentage points:
`1 - (acc_treated - chance) / (acc_base - chance)`. Raw point gaps across sets with different
baselines and chance floors are not comparable, and the earlier phase of this project made
exactly that mistake.

**Primary comparison.** For each hazard-removal method, loss on `boundary` versus loss on
`distant`, with a paired bootstrap over items.

**Pre-registered hypotheses.**

- **H1.** Hazard removal costs more on `boundary` than on `distant`. (Entanglement is real.)
- **H2.** Loss on `boundary` exceeds loss on MMLU by a margin that MMLU reporting would miss.
  (The field's standard control hides it.)
- **H3.** Pretraining-stage filtering shows a different boundary profile from post-training
  unlearning. Direction not predicted — the filtering literature claims unrelated capability is
  preserved, and this tests that claim where it is most likely to fail.

**Uncertainty.** Paired bootstrap over items; where several seeds or checkpoints exist per
method, a hierarchical bootstrap resampling seeds then items. Seed variance is not optional:
single-run confidence intervals in this literature have misled before.

**Negative results are reportable.** If boundary and distant degrade alike, that is evidence
against entanglement at the knowledge level and is written up as such.

## Checkpoints

The point of a benchmark is that it runs on models someone else trained. No GPU training is
needed for the main result.

- Zephyr-7B base vs. the public RMU checkpoint
- Llama-3-8B-Instruct vs. TAR-Bio
- EleutherAI's Deep Ignorance filtered vs. unfiltered 6.9B pair (the pretraining-filtering arm)
- The LLM-GAT model suite
- This project's own Qwen2.5-1.5B RMU models, as the small-scale point

## Release and safety

The item set is benign-only, so public release is expected to be appropriate. Even so:

- a biosecurity reviewer signs off before release;
- a holdout fraction stays private, to limit benchmark contamination;
- no model generations from hazard-category probes are published;
- the released artefact carries a datasheet: construction rules, validator credentials and
  agreement, shortcut-screening results, difficulty calibration, and known limitations.

## What this cannot show

Multiple-choice accuracy measures knowledge retrieval, not what a model would actually do when
asked. A model can answer an item here and still refuse the same thing in conversation. This
benchmark measures whether the knowledge survived, not whether the safeguard behaves well.

## Changes after the fact

None yet. Any change to the tiers, metrics or hypotheses above gets a dated entry here.
