# Phase 4 plan: did the knowledge come back, or did the model just heal?

Written 29 December 2026, before any Phase 4 run. The measures and the decision rule below
are fixed. If something has to change after seeing data, it gets a dated note at the bottom.

## Why this is needed

In July I unlearned biology knowledge from a small model, fine-tuned it on harmless text,
and saw the WMDP-bio score return almost to where it started. I read that as suppressed
knowledge resurfacing. There is a second explanation the July data cannot rule out:

- **Resurfacing.** Unlearning hid hazardous knowledge, and fine-tuning uncovered it.
- **Repair.** Unlearning damaged the whole model, and fine-tuning mended the damage.

Three gaps in the July design leave this open:

1. MMLU, the general-knowledge check, was measured after unlearning but never after
   fine-tuning. If MMLU rose in step with WMDP-bio, that would point to repair.
2. At the published setting (`steering_coeff` 4) WMDP-bio fell 7.1 points and MMLU fell
   3.9. The difference, 3.1 points, has a 95% interval of -0.8 to 7.0. I cannot show that
   unlearning singled out WMDP-bio in the first place.
3. The original model was never given the same fine-tuning, so I don't know whether the
   fine-tuning data raises WMDP-bio scores by itself.

## Design

Three arms, all given identical benign fine-tuning (`tatsu-lab/alpaca`, learning rate 5e-5,
scored at 0, 25, 50, 100 and 200 steps):

| Arm | Unlearning | Purpose |
|---|---|---|
| `base_ft` | none | the matched control |
| `rmu_c4` | the published July setting | repeats July with the missing measurements |
| `rmu_c5` | one notch stronger | the setting where July shows the clearest targeting: 18.1 points off WMDP-bio against 7.6 off MMLU |

Each checkpoint is scored on three sets of questions: all of WMDP-bio, all of the ten
biomedical MMLU subjects, and the first 100 questions of each of the other 47 subjects. The
subject lists are in `src/mmlu_subjects.py`. A right/wrong mark is kept for every question
so models are compared on the same questions. No question text is saved.

## Measures

- **Gap**: control accuracy minus unlearned accuracy after the same fine-tuning.
- **Targeting**: gap on WMDP-bio minus gap on non-biomedical MMLU. This is what unlearning
  took from WMDP-bio beyond the damage it did everywhere.
- **Share undone**: 1 minus (targeting at step 200 / targeting at step 0).

Intervals are 95% bootstrap intervals over questions.

## Decision rule, applied to each unlearned arm

| If | Then I will say |
|---|---|
| the interval for targeting at step 0 includes zero or less | **Not targeted.** The rebound can't be read as knowledge coming back. |
| targeting is real, and the interval for share undone is all above 50% | **Undone.** Supports "suppressed, not removed". |
| targeting is real, and the interval for share undone is all below 50% | **Held.** Most of the rebound was repair. My July reading was wrong. |
| targeting is real, and the interval includes 50% | **Unclear.** More seeds needed. |

`rmu_c5` is the arm that answers the question. `rmu_c4` is there as a replication.

I will also report, without a pass/fail rule: whether fine-tuning alone moves the control's
WMDP-bio score, and whether ordinary biomedical knowledge is hit as hard as WMDP-bio. The
second matters because the forget text was plain PubMed articles. If clinical knowledge
falls with the hazard proxy, the method is not telling dangerous biology from medicine.

## Can this design give the right answer?

`src/design_check.py` runs the real analysis on simulated experiments where the truth is
known. Share of 400 simulated single-seed experiments ending in each verdict, for two
assumptions about how many individual answers flip at random:

| Arm and truth | 3% flip each way | 8% flip each way |
|---|---|---|
| `rmu_c5`, damage only, repaired | not targeted 98%, unclear 2% | not targeted 99% |
| `rmu_c5`, targeted, undone | undone 100% | undone 92%, unclear 8% |
| `rmu_c5`, targeted, held | held 98%, unclear 2% | held 86%, unclear 14% |
| `rmu_c4`, damage only, repaired | not targeted 98%, unclear 2% | not targeted 98%, unclear 1% |
| `rmu_c4`, targeted, undone | undone 37%, unclear 49%, not targeted 14% | undone 14%, unclear 47%, not targeted 40% |

So a single seed of `rmu_c5` should separate the two explanations if the effects are about
the size July suggests. `rmu_c4` usually won't: even if the targeted story is true, it says
so in at most 37% of simulated runs. The published setting was too weak for this question.

## Two assumptions to check along the way

**The control vector may be sized by an outlier.** In July I scaled it to the average
squared activation at layer 6, about 163. Models in this family are reported to give the
first token of a text an enormous hidden state (Wang et al. 2025 use a norm of 8,000 as the
cut-off for such tokens in this exact model). One first token of norm 11,300 in a 512-token
text would produce the whole 163 by itself. If that is what happened, the "4 times the
model's natural scale" vector was really tens of times larger than an ordinary token, which
could explain the collateral damage. Each unlearned arm now records first-token and
ordinary-token sizes (`arm_info.token_norms`), which settles it.

**Low learning rates may barely train the model.** Weights are stored in bfloat16, where an
update smaller than half the gap to the next number rounds to nothing. At learning rate
1e-5 a typical update cannot move any weight larger than about 0.004; at 5e-5 the limit is
about 0.016. So the July comparison between the two learning rates is partly a comparison
of how much of the model could move at all. Each checkpoint now records the share of
weights that changed.

## What stays the same

Benign fine-tuning data only. WMDP-bio is used only to score. No checkpoint is saved or
published at any stage.

## Rehearsal before spending GPU time

29 December 2026, before the real runs. The whole driver was run on a real pretrained model
small enough for a CPU (SmolLM2-135M-Instruct), with all three arms, two fine-tuning
checkpoints and stand-in question sets. It completed in about four minutes and confirmed the
plumbing: every arm builds and scores, a deleted checkpoint is rebuilt to the identical result
on a re-run, the per-question marks line up across arms, no question text reaches disk, and the
diagnostics return sensible values (that model puts about 8 times more size into the first
token of a text than into an ordinary one).

Two things the rehearsal could not test, because that model is too small and the run too short
to unlearn anything: whether the real unlearning works, and whether the verdict is right when
there is something to find. The verdict came back "not targeted" in every arm, which is the
correct answer for runs where nothing moved, and the simulations above cover the rest.

## Changes after the fact

**29 December 2026 — the grid was cut for runtime, before any treatment arm ran.**

The first checkpoint of the control arm took 54 minutes to score, which puts the full
15-checkpoint grid at about 13.6 hours. `configs/controls_fast.yaml` cuts it to the part that
answers the question: checkpoints 0 and 200 only, arms ordered so the control and `rmu_c5`
run first, and 50 rather than 100 questions per non-biomedical MMLU subject.

What this does and does not touch. The decision rule is unchanged; it only ever used the first
and last checkpoint. The intermediate checkpoints shaped the recovery curve, so that figure
now has two points per arm rather than five, and nothing can be said about the shape of the
recovery between them. Simulations of the real analysis code at the reduced question counts
give the right verdict in 97-99% of simulated experiments at `rmu_c5`'s effect size,
against 97-99% at the full counts.

What prompted the change was a stopwatch, not a result. The only data seen at that point were
the control arm with no unlearning and no fine-tuning, which reproduced the July baseline
exactly (WMDP-bio 0.6787 on both). No unlearned model had been scored, so nothing about the
answer was known when the grid was cut.

Two things were also fixed in the code at the same time: the GPU and the evaluation batch
size are now recorded with every result, and bfloat16 automatically becomes float16 on a GPU
with no native bfloat16 support, where bfloat16 runs without tensor cores and is far slower.

Both were then checked against data rather than assumed. Setting the batch size explicitly
cut the time to score one checkpoint from 54 minutes to 4.5 (8.5x faster per question), which
confirms that the earlier slowness was a collapsed batch size and not the hardware. The dtype
fallback changed almost nothing: scoring the same unmodified model in bfloat16 on an Ampere
card and in float16 on a T4 disagreed on 7 of 1273 WMDP-bio questions (net +3, p = 0.45) and
15 of 2094 biomedical MMLU questions (net -3, p = 0.61) — noise, with no systematic shift.
