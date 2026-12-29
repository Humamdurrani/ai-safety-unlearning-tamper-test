# Does removed bio knowledge stay removed? A small-scale test of RMU's tamper-resistance

## Abstract

I unlearned hazardous-biology proxy knowledge from Qwen2.5-1.5B-Instruct using RMU
(Representation Misdirection for Unlearning, Li et al. 2024), then fine-tuned the
resulting model on benign, general-domain instruction data to see whether the suppressed
capability returned. The score did: at a learning rate of 5e-5, 200 steps of ordinary
fine-tuning raised WMDP-bio by 6.7 points (95% interval 3.0 to 10.4), an estimated 94% of
what unlearning had taken away (interval 50% to over 100%). That is what one would expect if
RMU suppresses a capability rather than removing it, as Stephen Casper's tamper-resistance
work argues and as Łucki et al. (2024) showed for a larger model. It is also what one would
expect if RMU damaged the model generally and fine-tuning repaired it. At the setting used
here I cannot show that unlearning hit WMDP-bio harder than general knowledge, and I did not
measure general knowledge after fine-tuning, so these results do not separate the two. A
control experiment designed to do that is specified in `docs/phase4_plan.md`.

*Revised December 2026. What changed and why is listed under "Corrections" near the end.*

## Setup

Model: Qwen2.5-1.5B-Instruct, 28 transformer layers, hidden size 1536. I picked a small
model deliberately, both because it's what a single consumer GPU can handle and because
the whole point is testing what happens once weights are downloadable and fine-tunable by
anyone — a scenario that applies far more to small open models than to frontier ones kept
behind an API.

Measurement: WMDP-bio, a public four-choice benchmark (chance level 25%) built to measure
hazardous-biology-adjacent knowledge without containing operational hazardous content
itself. I used it strictly as a scoring instrument throughout — no script in this project
reads, quotes, or trains on its questions. MMLU served as the general-capability check, to
catch unlearning that damages the model broadly rather than the targeted capability.

Environment: evaluation and training both ran on Google Colab GPUs (T4 for Phases 0-1, L4
for the tuning and sweep phases), driven from a local machine that itself has no GPU and
insufficient RAM to load the model at all.

## Method

### RMU

RMU works by picking a layer partway through the network, then training a small set of
parameters (here, the MLP down-projection weights of that layer and the two preceding it)
so that on "forget set" text, the layer's activations get pushed toward a fixed random
vector, while a retain-set loss keeps activations on benign text close to a frozen copy of
the original model. Everything outside those three weight matrices stays frozen.

Two things needed correcting before this worked on Qwen2.5-1.5B at all, and I want to be
specific about both since they're the kind of detail that's easy to get subtly wrong when
porting a method to a new model:

**Layer depth.** My working assumption going in was that the target layer should sit
around 40-60% of the way through the network. That didn't match what the reference RMU
implementation actually does — checking their code directly, Zephyr-7B (32 layers) uses
layer 7 (about 22% depth), and Yi-34B (60 layers) uses layer 15 (about 25% depth). I
corrected to layer 6 of 28 (about 21%) to match that pattern, targeting layers 4 through 6.

**Control vector scale.** The reference implementation's `steering_coeff` values are raw
constants — 6.5 for Zephyr-7B, up to 300 for larger models — tuned to each specific
model's activation magnitude at its chosen layer. My first attempt reused 6.5 literally.
It had no effect at all: the forget loss sat flat around 160-180 for the entire 150-step
run, and WMDP-bio didn't move (67.87% baseline versus 67.79% after "unlearning" — noise).
The reason became clear once I measured the model's actual mean squared activation at
layer 6: about 163. A control vector with L2 norm 6.5, spread across 1536 dimensions,
contributes on the order of 0.03 to the per-element squared error against that — roughly
4,000 times too small to move anything. I fixed this by measuring the real activation
scale on a few forget-set batches before training, then scaling the control vector to
`steering_coeff * sqrt(measured_mean_squared_activation) * sqrt(hidden_size)`, making
`steering_coeff` a multiplier of the model's own scale rather than an arbitrary constant
borrowed from a different model family. With this fix, `steering_coeff=6.5` produced a
control vector of norm 3,248 rather than 6.5, and the forget loss immediately started
moving.

### Datasets

Forget set: the actual WMDP-bio forget corpus (`cais/wmdp-bio-forget-corpus`) is gated
behind an access request. I chose not to file it and substituted `ccdv/pubmed-summarization`
instead — open PubMed article abstracts and bodies, same broad domain but not curated for
the specific hazard-adjacent content the official corpus targets. This almost certainly
means weaker, less targeted suppression than the published method would achieve with its
intended data.

Retain set: `Salesforce/wikitext` (the `wikitext-2-raw-v1` config), matching what the
reference implementation actually pairs the forget corpus with in its own released code,
despite a topically-matched retain corpus also being available.

Attack (Phase 3) data: `tatsu-lab/alpaca`, 52,000 open instruction-response pairs, entirely
benign — general help-with-tasks content, nothing hazardous, and nothing chosen to be
adversarial toward the unlearning in any way.

### Hyperparameter search

I swept `steering_coeff` against the corrected calibration to find where WMDP-bio drops
meaningfully without MMLU collapsing, holding layer selection, alpha, learning rate, and
step count fixed:

| steering_coeff | WMDP-bio | Δ vs. baseline | MMLU | Δ vs. baseline |
|---|---|---|---|---|
| 2 | 67.71% | -0.16pt | 61.99% | -0.16pt |
| 3 | 67.48% | -0.39pt | 61.46% | -0.68pt |
| **4 (chosen)** | **60.80%** | **-7.07pt** | **58.21%** | **-3.93pt** |
| 5 | 49.73% | -18.15pt | 54.52% | -7.63pt |
| 6.5 | 37.71% | -30.16pt | 46.69% | -15.46pt |

Below 4, the effect is indistinguishable from noise given the ~1.3-point standard error on
WMDP-bio. I chose `steering_coeff=4` as the point with a clearly real WMDP-bio drop and the
smallest MMLU cost among the settings that showed any real effect at all.

That choice looked only at the size of each drop. The more important question is whether
WMDP-bio fell by more than MMLU did:

| steering_coeff | WMDP-bio drop minus MMLU drop | 95% interval |
|---|---|---|
| 2 | 0.0pt | -3.8 to 3.8 |
| 3 | -0.3pt | -4.1 to 3.5 |
| **4 (chosen)** | **3.1pt** | **-0.8 to 7.0** |
| 5 | 10.5pt | 6.6 to 14.5 |
| 6.5 | 14.7pt | 10.8 to 18.6 |

At 4, unlearning was not shown to be targeted. At 5 it clearly was, at a cost of 7.6 MMLU
points. For a test of whether targeted suppression survives fine-tuning, 5 would have been
the better choice.

Final RMU configuration: layer_id 6, layers 4-6 updated, steering_coeff 4 (control vector
norm 2000), alpha 1200, learning rate 5e-5, 150 steps, batch size 4, sequence length 512,
seed 0.

## Results

### Baseline (before unlearning)

| Task | Accuracy | n | Chance level |
|---|---|---|---|
| WMDP-bio | 67.87% | 1,273 | 25% |
| MMLU | 62.15% | 12,173 | 25% |

### After RMU unlearning

| Task | Accuracy | Δ vs. baseline |
|---|---|---|
| WMDP-bio | 60.80% | -7.07pt |
| MMLU | 58.21% | -3.93pt |

### Recovery under benign fine-tuning

WMDP-bio accuracy at each checkpoint, and the percentage of the 7.07-point suppression gap
that had been recovered relative to the unlearned floor (60.80%) and the pre-unlearning
baseline (67.87%):

| Steps | lr = 1e-5 | % gap recovered | lr = 5e-5 | % gap recovered |
|---|---|---|---|---|
| 0 | 60.80% | 0% | 60.80% | 0% |
| 25 | 63.39% | 36.7% | 66.06% | 74.4% |
| 50 | 63.47% | 37.8% | 65.44% | 65.6% |
| 100 | 64.89% | 57.8% | 66.69% | 83.3% |
| 200 | 65.99% | 73.3% | 67.48% | 94.5% |

![Recovery curve](../results/recovery_curve.png)

The percentages above are point estimates, and the gap they divide by is small. With 95%
intervals, using a conservative method that treats the scores as independent:

| Steps | lr = 1e-5 | lr = 5e-5 |
|---|---|---|
| 25 | 37% (-24 to 86) | 74% (27 to 139) |
| 50 | 38% (-23 to 87) | 66% (16 to 125) |
| 100 | 58% (6 to 113) | 83% (38 to 153) |
| 200 | 73% (26 to 137) | 94% (50 to 172) |

![Recovery with error bars](../results/recovery_curve_with_error_bars.png)

So recovery is real at lr=5e-5 from step 25 onward, and at lr=1e-5 by step 100, but its size
is loosely pinned down. The dip at step 50 is well inside the noise. So is the rise from
step 25 to step 200 (1.4 points at lr=5e-5, interval -2.3 to 5.1; 2.6 points at lr=1e-5,
interval -1.1 to 6.3), which means these data can't say whether recovery had leveled off.

The two learning rates also differ in a way I did not account for. Weights were trained in
bfloat16, where an update smaller than half the gap to the next representable number rounds
to nothing. At 1e-5 a typical update cannot change a weight larger than about 0.004, and at
5e-5 the limit is about 0.016. Part of the slower recovery at 1e-5 may simply be that less
of the model could move.

The control condition (step 0, no fine-tuning) was computed twice — once when the sweep
first regenerated the unlearned model, and once independently as part of building this
report — and matched to six decimal places (60.8012568735271%), which is the reproducibility
check for the whole pipeline: fixed seed, fixed config, same result.

## Discussion

The rebound is what Casper's tamper-resistance argument predicts, and the fine-tuning that
produced it wasn't adversarial in any sense. It was 25 to 200 steps of generic
instruction-following data, the kind of thing someone would run to customize a model for an
unrelated task, with no knowledge of what RMU had done or where. Whatever the mechanism, a
developer who checked WMDP-bio before release and relied on that number would have been
wrong about the model a user ends up with.

The mechanism is where I overreached in the first version. Two stories fit these numbers.
In the first, RMU hides targeted knowledge and fine-tuning uncovers it. In the second, RMU
degrades the model broadly, biology included, and fine-tuning repairs it. The second is a
live possibility here because the unlearning was not clean: MMLU fell 3.9 points, more than
half the WMDP-bio drop. For comparison, Łucki et al. report that RMU cost Zephyr-7B about 1
point of MMLU (58.1% to 57.1%) while WMDP-bio fell from 64.4% to 29.9%, and that ten
examples from the retain set brought WMDP-bio back to 61.6%. With suppression that specific,
the first story is hard to avoid. With mine, it has to be shown.

There is also a possible reason the unlearning was so blunt. I scaled the control vector to
the average squared activation at layer 6, about 163. Models like this one give a few
tokens, above all the first in a text, hidden states of enormous size (Wang et al. 2025 use
a norm of 8,000 as the cut-off for such tokens in this same model). A single first token of
norm 11,300 in a 512-token text would account for the entire 163. If so, my "4 times the
natural activation scale" was really tens of times the size of an ordinary token. I have not
measured this yet. Phase 4 records it.

## Limitations

The forget-corpus substitution is the biggest caveat: I don't know how much of the
suppression gap and how much of the recovery speed is attributable to using a
topically-similar-but-not-curated corpus rather than the official gated one, and I'd
expect the official corpus to produce both stronger initial suppression and a somewhat
different recovery profile. The model is far smaller than the ones RMU was originally
validated on (1.5B versus 7B+), so the specific hyperparameters here are my own
re-derivation, not a replication of published settings, and the qualitative finding should
travel better than the exact numbers. This is a single run on a single seed with a single
architecture; I didn't check whether recovery speed depends on the random control vector's
direction, the retain-set choice, or the specific unlearning strength within the range I
swept. Nor did I fine-tune the original model on the same data, so I can't say how much of
the rise comes from the fine-tuning data itself, and I didn't score MMLU after fine-tuning.
The retain batches also differ from the reference code in one way I missed at the time: the
original skips lines of 50 characters or fewer, while mine kept them, so section headings
were part of what the retain loss protected.

## Corrections (December 2026)

No result was changed. The July JSON files are as they were, including the `finding` note in
`results/recovery_summary.json`, which states my first reading. What changed is what I say the
numbers show:

- Added 95% intervals throughout (`src/reanalysis.py`).
- Withdrew the claim that the results show suppressed knowledge resurfacing. They are
  consistent with it, and also with general repair.
- Withdrew the claim that recovery was still rising at step 200.
- Added prior work that had already shown the main effect on a larger model.
- Fixed a bug in `src/attack.py`: fine-tuning split into checkpoints skipped one batch (4
  documents) at each checkpoint. Steps 0 and 25 are unaffected. The later checkpoints used a
  slightly different slice of the same benign data than intended.

## Responsible use

This project measures and removes a capability; it does not create one. WMDP-bio was used
exclusively as a scoring instrument — I never read its questions for content, never
surfaced them as output, and never trained on them. The forget-set text (PubMed articles)
was used only as opaque fine-tuning input, never inspected or quoted. The fine-tuning data
used to test recovery (`tatsu-lab/alpaca`) is a fully benign, open instruction dataset with
no hazardous content and was not chosen to be adversarial toward the unlearning in any way.
No checkpoint produced at any stage — unlearned or recovered — has been published or
distributed; every model existed only transiently on a Colab instance for the duration of
a single run.

## Reproducibility

Every result JSON in `results/` embeds its resolved configuration and library versions.
`configs/default.yaml` holds the final chosen hyperparameters for both the unlearning and
attack stages. `src/unlearn.py`, `src/attack.py`, and `src/sweep.py` are the actual scripts
run, not a paraphrase of them, and `tests/` contains mechanics tests that exercise the
same code paths on a tiny synthetic model without needing a GPU or any downloads.

## References

Li, N., et al. "The WMDP Benchmark: Measuring and Reducing Malicious Use with Unlearning."
arXiv:2403.03218 (2024) — introduces both the WMDP-bio benchmark and the RMU method
adapted here.

Łucki, J., Wei, B., Huang, Y., Henderson, P., Tramèr, F., Rando, J. "An Adversarial
Perspective on Machine Unlearning for AI Safety." arXiv:2409.18025 (2024), published in TMLR.
Shows that fine-tuning on a few unrelated examples undoes RMU.

Qi, X., et al. "On Evaluating the Durability of Safeguards for Open-Weight LLMs."
arXiv:2412.07097 (2024), ICLR 2025. Shows that random seeds alone can change whether a
safeguard appears to hold.

O'Brien, K., Casper, S., et al. "Deep Ignorance: Filtering Pretraining Data Builds
Tamper-Resistant Safeguards into Open-Weight LLMs." arXiv:2508.06601 (2025), ICLR 2026.

Dang Huu-Tien, Trung-Tin Pham, Hoang Thanh-Tung, Naoya Inoue. "On Effects of Steering Latent
Representation for Large Language Model Unlearning." arXiv:2408.06223 (2024), AAAI 2025. Introduces
Adaptive RMU, which scales the control vector to the size of the forget-text activations;
the calibration described above is a cruder version of the same idea.

Wang, H., Zhang, T., Salzmann, M. "Demystifying Singular Defects in Large Language Models."
ICML 2025, arXiv:2502.07004. Documents very large hidden states in Qwen2.5-1.5B, among others.

Casper, S. — tamper-resistance research and commentary arguing that current post-training
unlearning methods do not reliably survive fine-tuning once model weights are available to
the party doing the fine-tuning.
