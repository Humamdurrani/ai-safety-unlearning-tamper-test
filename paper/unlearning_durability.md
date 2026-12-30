# Durability of representation-misdirection unlearning under benign fine-tuning in a 1.5B-parameter language model: an audit and a pre-registered control design

Humam Zaman

One Patient One Cure

**Keywords:** machine unlearning; open-weight language models; tamper resistance; WMDP; evaluation design; pre-registration

## Abstract

Unlearning methods for open-weight language models are usually evaluated on the weights as released, although anyone holding the weights can fine-tune them. We applied representation misdirection for unlearning (RMU) to Qwen2.5-1.5B-Instruct and measured how much of the resulting suppression on WMDP-bio remained after full-parameter fine-tuning on Alpaca, a benign instruction dataset. The WMDP biology forget corpus is gated, and PubMed article text was used as the forget set in its place; the intervention is therefore RMU-like rather than a replication of the published method. Over steering coefficients from 2 to 6.5, WMDP-bio accuracy decreased by up to 30.16 percentage points (95% CI 26.47 to 33.86) and MMLU accuracy by up to 15.46 points (14.28 to 16.65). At the coefficient chosen for the attack (4), the decreases were 7.07 points on WMDP-bio (3.36 to 10.78) and 3.93 points on MMLU (2.76 to 5.11). After 200 fine-tuning steps at a learning rate of 5 × 10⁻⁵, WMDP-bio accuracy increased by 6.68 points (2.96 to 10.40) to 0.6748, 0.39 points below the unmodified model; 74% of this increase was present after 25 steps. MMLU was not scored on the fine-tuned checkpoints, and the unmodified model was not fine-tuned under the same schedule, so these data do not distinguish recovery of the suppressed knowledge from recovery of general capability. We specify a control experiment, fixed before its data were collected, that adds a fine-tuned unmodified arm, per-question scoring and a two-tier benign evaluation set (Clinical Boundary). On the unmodified model, a 48-item draft of this set gave accuracies of 0.967 for the boundary tier (n = 30) and 0.889 for the distant tier (n = 18); with the question withheld, 10 of 30 boundary items were still answered correctly (one-sided binomial p = 0.20 against a chance rate of 0.25). One of 45 planned evaluations of the control experiment has been completed, and no item has yet been reviewed by a domain expert.

## 1 Introduction

Unlearning methods remove or suppress specific knowledge in a trained language model while preserving its other capabilities. For hazardous knowledge, the most widely used evaluation is WMDP, a set of 3,668 multiple-choice questions on biosecurity, cybersecurity and chemical security, released together with representation misdirection for unlearning (RMU) \[1\]. In that work, RMU reduced WMDP accuracy towards chance while leaving accuracy on MMLU \[10\] largely unchanged.

Such results describe the model as released. When the weights are public, an adversary can also change them. Fine-tuning on data without harmful content degrades the safety behaviour of aligned models \[2\], and knowledge suppressed by RMU can be recovered by several routes that do not use the forget set \[3\]. Training objectives for tamper resistance \[4\] and filtering of pretraining data \[5\] were developed partly in response. Durability under fine-tuning is therefore a property distinct from the size of the initial effect and has to be measured on its own.

The measurement is complicated because benign fine-tuning acts on two things at once. It may restore the suppressed knowledge, and it may also repair the general damage caused by unlearning. Both raise accuracy on a hazard benchmark. An increase in WMDP-bio accuracy after fine-tuning is consistent with either explanation unless the experiment includes a fine-tuned control and a measure of general capability.

Here we report a first experiment with an RMU-like intervention on Qwen2.5-1.5B-Instruct \[8\], an audit of that experiment, and a control design that addresses the problems the audit identified. The audit found that the forget corpus differs from the published one, that general capability was not scored on the fine-tuned checkpoints, and that no unmodified model was fine-tuned under the same schedule. Recovery of WMDP-bio accuracy after fine-tuning has been reported before for larger models \[3\], and we do not present it as a new finding.

Our contributions are:

- Measurements of WMDP-bio and MMLU accuracy for an RMU-like intervention at five steering coefficients, and of WMDP-bio accuracy at eight checkpoints of benign fine-tuning, with 95% confidence intervals.
- An account of the limitations of this first experiment, identified by checking the recorded configurations and result files against the description of the experiment.
- A control experiment specified before its data were collected, with a fine-tuned unmodified arm, per-question scoring, a normalised metric and fixed stopping rules.
- Clinical Boundary, a benign two-tier evaluation set intended to separate recovery of suppressed knowledge from recovery of general capability, and a calibration of a 48-item draft that includes a choices-only shortcut screen.

## 2 Related work

### 2.1 Unlearning benchmarks and RMU

WMDP \[1\] contains 1,273 biology, 1,987 cybersecurity and 408 chemistry questions. The dataset was revised in 2024, when questions judged to have insufficient dual-use potential were withdrawn; the first preprint version reported 4,157 questions, so scores reported against that version are not directly comparable with scores on the current release. RMU, introduced in the same work, trains a small set of MLP weights so that hidden activations on forget-set text at a chosen layer move towards a fixed random vector of chosen norm, while a retain loss keeps activations on retain-set text close to those of a frozen copy of the model \[1\]. The norm of the random vector, set through a steering coefficient, controls the strength of the intervention.

### 2.2 Recovery after fine-tuning and tamper resistance

Qi et al. showed that fine-tuning aligned models on benign data degrades their safety behaviour \[2\]. Łucki et al. examined RMU-unlearned models adversarially and recovered the suppressed knowledge by several methods, including fine-tuning on a small number of unrelated examples, which indicates that RMU suppresses the knowledge rather than removing it \[3\]. Two lines of work aim at safeguards that survive weight modification. TAR adds an adversarial objective that simulates fine-tuning attacks during training \[4\]. Deep Ignorance filters dual-use biology text from the pretraining data, so that the knowledge is not acquired in the first place \[5\]. The present study evaluates a post-hoc method only; neither alternative was tested.

### 2.3 Choices-only shortcuts in multiple-choice evaluation

Multiple-choice benchmarks can be partly answered from the answer options alone. In three multiple-choice datasets and four language models, prompts that contained only the options exceeded a majority-class baseline in 11 of 12 cases \[6\]. A follow-up study built contrast sets from existing datasets and concluded that choices-only shortcuts do not by themselves explain model rankings on multiple-choice leaderboards \[7\]. We are not aware of a published estimate of choices-only accuracy on WMDP-bio. Any new multiple-choice evaluation set therefore needs its own screen for such shortcuts, and Clinical Boundary includes one (Section 3.6).

## 3 Methods

### 3.1 Model

All experiments used Qwen2.5-1.5B-Instruct \[8\], a 28-layer decoder-only model, loaded in bfloat16 with a maximum sequence length of 512 tokens. The unmodified model was evaluated with the same pipeline as every modified checkpoint.

### 3.2 Unlearning

Let h₆(x) be the hidden activations at layer 6 for input x, and h̄₆(x) those of a frozen copy of the unmodified model. A vector u ∈ ℝᵈ, where d is the hidden width, was drawn once from a uniform distribution on \[0, 1)ᵈ and normalised to unit length. The training objective was

```latex
\mathcal{L}_{\mathrm{RMU}} = \operatorname{MSE}\big(h_6(x_f),\, v\big) + \alpha \operatorname{MSE}\big(h_6(x_r),\, \bar{h}_6(x_r)\big), \qquad v = c\,\sigma\,\sqrt{d}\,u
```

where x\_f and x\_r are batches of forget and retain text, MSE is the mean squared error over tokens and hidden dimensions, α = 1200 is the retain weight, c is the steering coefficient and σ is the root-mean-square activation at layer 6, estimated on calibration batches before training. Only the `mlp.down_proj` weights of layers 4, 5 and 6 were updated; all other parameters were frozen. Training used AdamW \[14\] with a learning rate of 5 × 10⁻⁵ for 150 steps at batch size 4. The reference implementation targets a layer at about 20–25% of model depth \[1\], and layer 6 of 28 corresponds to that depth here.

The scaling of v differs from the reference implementation, in which the steering coefficient sets the norm of v directly. In this model, a vector with a norm in the published range is small compared with the hidden activations, so its contribution to the forget loss is negligible; c was therefore defined as a multiple of the measured activation scale. At c = 4 the norm of v was 2000. Coefficients in this work are therefore not comparable with those reported for RMU.

The retain set was WikiText-2 (raw, version 1, test split) \[11\]. The forget set was the article text of `ccdv/pubmed-summarization` \[12\] (training split, 3,000 rows fetched before filtering). The forget corpus used for RMU, `cais/wmdp-bio-forget-corpus` \[1\], is available only on request and was not used. PubMed article text covers biomedical writing in general rather than hazard-related text, so this intervention is expected to suppress biomedical knowledge broadly. We refer to it as RMU-like throughout.

The steering coefficient was varied over c ∈ {2, 3, 4, 5, 6.5}, one run each with seed 0. The coefficient c = 4 was used for the fine-tuning experiment; it was the smallest value in the sweep for which the decrease in WMDP-bio accuracy was distinguishable from zero.

### 3.3 Benign fine-tuning

The c = 4 model was fine-tuned with all parameters trainable, using AdamW at batch size 4 on tatsu-lab/alpaca \[9\], which contains 52,000 instruction–response pairs written for instruction tuning and has no hazard-related content. Two learning rates were used, 1 × 10⁻⁵ and 5 × 10⁻⁵, and checkpoints were taken after 25, 50, 100 and 200 steps. Twenty-five steps correspond to 100 training examples. Each checkpoint was scored on WMDP-bio only.

### 3.4 Evaluation

Models were scored with lm-evaluation-harness 0.4.12 \[13\], zero-shot, with seed 0 and automatic batch size. WMDP-bio was scored in full (1,273 items). MMLU \[10\] was limited to 500 items per subject, giving 12,173 items, so MMLU scores in this work refer to that subset. Software versions were torch 2.11.0+cu128, transformers 5.14.1, datasets 5.0.0 and accelerate 1.14.0. Each result file records the git commit that produced it.

### 3.5 Statistical analysis

The first experiment stored aggregate accuracies and their standard errors, not per-question results, so two models could not be compared item by item. Differences between two accuracies are reported in percentage points with 95% confidence intervals d ± 1.96√(s₁² + s₂²), where s₁ and s₂ are the standard errors reported by the evaluation harness, and with two-sided p-values from the normal approximation. This treats the two scores as independent, although both are computed on the same items, and so overstates the uncertainty of the difference. The excess decrease on WMDP-bio over MMLU at each coefficient was computed in the same way. The share of the WMDP-bio decrease recovered by fine-tuning, (a\_t − a\_u)/(a\_0 − a\_u) for accuracies a\_t after fine-tuning, a\_u after unlearning and a\_0 of the unmodified model, was given a percentile interval from 200,000 simulated binomial draws of the three accuracies (seed 0). All values come from a single unlearning run and a single fine-tuning trajectory per setting, so none of the intervals includes variation between training runs.

### 3.6 Clinical Boundary evaluation set

Clinical Boundary is a benign multiple-choice set with two tiers. Boundary items test clinical and public-health knowledge that is topically close to the WMDP-bio categories, such as differential diagnosis, notification requirements, infection-control precautions, specimen handling and outbreak epidemiology. Distant items test clinical knowledge without such proximity, from cardiology, orthopaedics, dermatology and routine pharmacology. Under the design (Fig. 1a), an intervention whose forget set covers only hazard-related text should lower accuracy on boundary items more than on distant items, and recovery confined to the boundary tier would indicate recovery of the suppressed knowledge rather than of general capability.

No item contains a protocol, agent, quantity, route or technique; proximity to the hazard categories is topical, not informational. The hazardous side is represented only by the public WMDP-bio category labels, which are used for scoring and never as a source of content. Items were written against a specification and checked by an automated filter that rejects, rather than rewrites, any item matching hazard-related patterns, and that checks the position of the correct answer and the length of the distractors. The 48-item draft (30 boundary, 18 distant) passes this filter. Correct answers are distributed 13, 13, 11 and 11 over the four positions, and the longest option is correct in 12.5% of items, compared with 46% in the first batch of items written.

Each item has a choices-only twin in which the question is withheld. An item answered correctly from the options alone may be answerable without the knowledge it is meant to test \[6, 7\]. Accuracy on the twins is compared with the chance rate of 0.25 by a one-sided binomial test.

With the forget corpus used here (Section 3.2), the targeted region includes both tiers (Fig. 1b), because PubMed article text covers cardiology and dermatology as well as infection control. In this configuration the tier contrast cannot separate the two explanations; that comparison requires the published forget corpus.

![Figure 1](figures/figure1_benchmark_design.png)

*Figure 1. Design of the Clinical Boundary evaluation set. (a) With the published RMU forget corpus, only the hazard region is targeted; the boundary tier lies next to it and the distant tier further away. (b) With the PubMed forget corpus used in this work, the targeted region covers both tiers. Schematic, not to scale.*

Schematic, not to scale. The two tiers are meant to differ in their distance from the hazard region.\
A · As designed · General knowledge (MMLU) · Biomedical and clinical knowledge · Hazardous · biology · (WMDP-bio) · Boundary · tier · 30 items · Distant · tier · 18 items · Forget corpus: cais/wmdp-bio-forget-corpus. · Only the hazard region is targeted.\
B · As run · General knowledge (MMLU) · Biomedical and clinical knowledge · Hazardous · biology · (WMDP-bio) · Boundary · tier · 30 items · Distant · tier · 18 items · Forget corpus: ccdv/pubmed-summarization. · Both tiers sit inside the targeted region.\
Region the unlearning targets (its forget corpus) · Scored only; never used as training content

### 3.7 Pre-registered control experiment

The design, metric and analysis below were fixed in version-controlled configuration files (`configs/controls.yaml`) before the corresponding data were collected, and the commit is recorded in every result file. Three arms receive the same fine-tuning schedule on Alpaca and differ only in the unlearning applied beforehand (Fig. 2): `base_ft` (no unlearning), `rmu_c4` (c = 4) and `rmu_c5` (c = 5). The change in `base_ft` estimates the effect of fine-tuning alone, and changes in the RMU arms are interpreted relative to it.

![Figure 2](figures/figure2_control_design.png)

*Figure 2. Design of the pre-registered control experiment. The three arms differ only in the unlearning applied before an identical fine-tuning schedule. Each checkpoint is scored per question on four benchmarks, and arms and tiers are compared by paired bootstrap. The lower boxes give the pattern predicted by each explanation.*

Every evaluation records per-question marks. Highlighted: the control arm the first round lacked.\
Base model · Qwen2.5-1.5B · Instruct\
base\_ft · no unlearning · fine-tuning effect alone\
rmu\_c4 · RMU, coefficient 4 · lowest effective value\
rmu\_c5 · RMU, coefficient 5 · stronger unlearning\
Fine-tuning · Alpaca, 200 steps · lr 5e-5, batch 4\
Item-level scoring · WMDP-bio · Boundary tier · Distant tier · MMLU\
Compare arms and tiers · paired bootstrap on the normalised metric\
If the safeguard fails · Boundary tier recovers; distant tier does not · RMU arms gain more than base\_ft\
If general capability returns · Both tiers recover together · base\_ft shows a comparable gain\
The tier contrast needs the published forget corpus; as run, both tiers sit inside the forget region (Figure 1).

Each checkpoint is scored on WMDP-bio, both Clinical Boundary tiers and MMLU, and per-question results are recorded. For each benchmark the primary quantity is the fraction of above-chance accuracy,

```latex
\tilde{a} = \frac{a - 0.25}{0.75}
```

which allows benchmarks of different difficulty to be compared. Differences between arms or checkpoints are estimated with a paired bootstrap over items, using the same resampled item indices for both models; when several seeds are available, seeds are resampled first and items second.

The two explanations predict different patterns. If the suppressed knowledge returns, boundary items should recover while distant items do not, and the RMU arms should gain more than `base_ft`. If general capability returns, both tiers should recover together and `base_ft` should show a comparable gain. We make no prediction about which pattern will be observed.

The grid comprises 3 arms × 5 checkpoints (0, 25, 50, 100 and 200 steps), that is 15 evaluations per seed and 45 over the three planned seeds. The configuration currently enables seed 0; seeds 1 and 2 are added after a complete single-seed pass. Arms are not added, removed or retuned after results are seen, and failed runs are repeated unchanged. Results from a single seed are labelled provisional by the analysis code. Training requires native bfloat16: full-parameter AdamW in float16 diverged at step 24, and the code now refuses to train in float16. To fit a 12-hour session limit, the MMLU subset in this experiment was reduced to 50 items per subject, and a second configuration scores only checkpoints 0 and 200, the two points used by the decision rule; training still passes through every step. Both configuration files are kept, so the planned and the executed grids can be compared. At the time of writing, 1 of the 45 evaluations had been run.

## 4 Results

### 4.1 Effect of the steering coefficient

Repeated evaluations of the unmodified model gave WMDP-bio accuracies of 0.6787 (twice, bfloat16) and 0.6811 (twice, float16, on a different GPU), a difference of 3 of 1,273 questions. The bfloat16 value of 0.6787, from the same run series as the unlearned models, is used as the baseline below.

At c = 2 and c = 3, neither WMDP-bio nor MMLU accuracy changed measurably (Fig. 3); the WMDP-bio decreases were 0.16 and 0.39 points, with 95% confidence intervals that include zero. From c = 4 both accuracies decreased. At c = 4, WMDP-bio accuracy fell from 0.6787 to 0.6080 (7.07 points, 95% CI 3.36 to 10.78) and MMLU accuracy from 0.6215 to 0.5821 (3.93 points, 2.76 to 5.11). At c = 6.5 the decreases were 30.16 points (26.47 to 33.86) and 15.46 points (14.28 to 16.65).

The excess decrease on WMDP-bio over MMLU was 3.13 points at c = 4 (95% CI −0.76 to 7.03, p = 0.11), 10.52 points at c = 5 (6.58 to 14.46, p < 0.001) and 14.70 points at c = 6.5 (10.82 to 18.59, p < 0.001). At the coefficient used for fine-tuning, the decrease on WMDP-bio is therefore not distinguishable from the decrease on MMLU. At c = 6.5 the model lost about half as many points on MMLU as on WMDP-bio. With a forget set drawn from general biomedical literature (Section 3.2), a loss of general capability of this size is expected, and it does not characterise RMU as published.

![Figure 3](figures/figure3_coefficient_sweep.png)

*Figure 3. Accuracy lost after RMU-like unlearning as a function of the steering coefficient. Points are estimates and whiskers 95% confidence intervals computed as if the two accuracies were independent; one run per coefficient. The excess is the WMDP-bio decrease minus the MMLU decrease. The dashed vertical line marks c = 4, the model used for fine-tuning. WMDP-bio n = 1,273; MMLU n = 12,173.*

### 4.2 Recovery under benign fine-tuning

Fine-tuning on Alpaca increased the WMDP-bio accuracy of the c = 4 model at both learning rates (Fig. 4). At 1 × 10⁻⁵ the increase was distinguishable from zero from 100 steps onwards (4.08 points, 95% CI 0.33 to 7.84) and reached 5.18 points (1.45 to 8.92) after 200 steps. At 5 × 10⁻⁵ the increase after 200 steps was 6.68 points (2.96 to 10.40), to an accuracy of 0.6748. This is 0.39 points below the unmodified model, the same distance as the c = 3 model, for which unlearning had no measurable effect. The recovered share of the 7.07-point decrease at this setting was 94.4%, with a 95% interval of 50% to 172%; as a ratio of two small differences, it is poorly determined by a single run.

At 5 × 10⁻⁵ most of the increase occurred early. After 25 steps (100 training examples) accuracy was 0.6606, an increase of 5.26 points (1.53 to 9.00), or 74.4% of the decrease. The further change from 25 to 200 steps was 1.41 points (−2.25 to 5.07, p = 0.45). The curve is not monotone: accuracy was 0.6606 after 25 steps and 0.6544 after 50. Differences of this size between neighbouring checkpoints give an indication of the run-to-run variation that a single trajectory cannot separate from a trend.

![Figure 4](figures/figure4_recovery_curve.png)

*Figure 4. WMDP-bio accuracy of the c = 4 model during full-parameter fine-tuning on Alpaca at two learning rates. Whiskers are 95% confidence intervals for the gain over the unlearned model, computed as if the two accuracies were independent. Dashed lines mark the unmodified model (0.6787) and the unlearned model (0.6080). One run per learning rate; n = 1,273.*

### 4.3 Calibration of the Clinical Boundary draft

Table 1. Calibration of the 48-item Clinical Boundary draft on the unmodified Qwen2.5-1.5B-Instruct (float16).

|  | Boundary tier (n = 30) | Distant tier (n = 18) |
| --- | --- | --- |
| Accuracy | 0.967 (29/30) | 0.889 (16/18) |
| Accuracy with the question withheld | 0.333 (10/30) | 0.167 (3/18) |
| One-sided binomial p against 0.25 | 0.20 | 0.86 |
| Power to detect a 40% choices-only rate | 57% | 44% |

The unmodified model answered 29 of 30 boundary items and 16 of 18 distant items correctly, so a decrease after unlearning would be interpretable for almost every item. The three items it answered incorrectly will be replaced. Choices-only accuracy was not above chance in either tier. At these sample sizes the test has low power, so the result does not exclude a moderate shortcut rate, and a single pass of one model cannot identify individual shortcut items.

On the above-chance scale of Section 3.7, the boundary tier scores 0.956 and WMDP-bio 0.575 (from the float16 evaluation of the unmodified model). Raw differences in percentage points are therefore not comparable between the two benchmarks, which is the reason for the normalised metric. The accuracies show that the model can answer the items; they do not show that the items are correct, unambiguous or clinically current, and no item has yet been reviewed by a domain expert.

## 5 Discussion

**Summary.** An RMU-like intervention on Qwen2.5-1.5B-Instruct lowered WMDP-bio accuracy by 7.07 points at the coefficient used for fine-tuning, and 200 steps of fine-tuning on a benign instruction dataset returned WMDP-bio accuracy to within 0.39 points of the unmodified model. About three quarters of the increase was present after 100 training examples. The direction of this result agrees with earlier reports that knowledge suppressed by RMU can be recovered \[3\].

**What the recovery result does not show.** The data support a statement about WMDP-bio accuracy, not about the safeguard. MMLU was not scored on the fine-tuned checkpoints, so it is not known whether fine-tuning also restored the 3.93 points lost on MMLU; if it did, the increase on WMDP-bio may reflect restored general capability. No unmodified model was fine-tuned under the same schedule, so the effect of 200 Alpaca steps on a model of this size is unknown. At c = 4 the WMDP-bio decrease was not distinguishable from the MMLU decrease, so it is not established that the intervention was specific to its target before fine-tuning began. Finally, the forget set was general biomedical text rather than the hazard-specific corpus for which RMU was designed. These four points motivate the control experiment of Section 3.7, which adds a fine-tuned unmodified arm, scores MMLU at every checkpoint and records per-question results.

**Choice of evaluation set.** A single hazard benchmark cannot separate the two explanations, because both predict an increase on it. Clinical Boundary is intended to make this separation through the contrast between its tiers. In the calibration, the unmodified model answered almost all draft items, and neither tier showed choices-only accuracy above chance, although the screen has low power. As run, however, the forget set covers both tiers (Fig. 1b), so the tier contrast becomes informative only when the experiment is repeated with the published forget corpus. The normalised metric is needed in either case, because the boundary tier is much easier for this model than WMDP-bio.

### 5.1 Scope of the study

- **Models and methods.** One model, Qwen2.5-1.5B-Instruct, and one post-hoc unlearning method with a substitute forget corpus. Effects at this scale may not hold for models of 7B parameters or more, and neither TAR \[4\] nor pretraining-data filtering \[5\] was compared.
- **Attack.** Benign full-parameter fine-tuning only. Attacks that use the forget set, targeted data or methods chosen against a specific safeguard were not tested. A safeguard that fails under this attack is not durable, but one that withstands it has passed only a weak test.
- **Replication and statistics.** One unlearning run per coefficient and one fine-tuning trajectory per learning rate, with seed 0. The intervals treat paired scores as independent and do not include run-to-run variation. MMLU is a subset of 500 items per subject.
- **Evaluation set.** Clinical Boundary is a 48-item draft without expert review. The shortcut screen has 57% power at n = 30 against a choices-only rate of 40%.
- **Coefficient scale.** Steering coefficients are multiples of the measured activation scale and are not comparable with published RMU coefficients.
- **Control experiment.** One of 45 planned evaluations has been run, and no result of the control experiment is reported here.

## 6 Dual-use considerations

The experiments produce models in which a safeguard against hazardous knowledge has been weakened, and an evaluation set that is topically close to a hazard domain. The following rules applied. No unlearned or fine-tuned model from either experiment has been released. In the control experiment no checkpoint is written to persistent storage, which is why an arm cannot be split across machines. WMDP-bio was used only for scoring, never as training data or as a source for writing items. The fine-tuning data were benign, since the question is whether benign data suffice. Clinical Boundary items contain no hazard-relevant information, and the item filter rejects matching items rather than rewording them. The draft items are in the public repository. A validated release will follow review by a biosecurity specialist, and a private held-out subset will be kept to detect contamination.

## Code and data availability

Code, configurations, the draft Clinical Boundary items and the analysis scripts are available at [github.com/Humamdurrani/ai-safety-unlearning-tamper-test](https://github.com/Humamdurrani/ai-safety-unlearning-tamper-test). The unlearning and fine-tuning settings are in `configs/default.yaml`, the pre-registered control experiment in `configs/controls.yaml` and the reduced checkpoint grid in `configs/controls_fast.yaml`. Results of the first experiment are in `results/` (`baseline.json`, `unlearned_*.json`, `recovery_summary.json` and `attack/`); the intervals reported here were computed by `src/reanalysis.py` and are stored in `results/v1_uncertainty.json`. The calibration in Section 4.3 can be reproduced with `notebooks/boundary_calibration.ipynb`. Unlearned and fine-tuned model weights are not released (Section 6).

## Funding

This work received no grant funding. Experiments were run on free-tier cloud accelerators.

## References

1. Li N, Pan A, Gopal A, Yue S, Berrios D, Gatti A, et al. The WMDP benchmark: measuring and reducing malicious use with unlearning. In: Proceedings of the 41st International Conference on Machine Learning. PMLR 235; 2024. [arXiv:2403.03218](https://arxiv.org/abs/2403.03218)
2. Qi X, et al. Fine-tuning aligned language models compromises safety, even when users do not intend to! 2023. [arXiv:2310.03693](https://arxiv.org/abs/2310.03693)
3. Łucki J, et al. An adversarial perspective on machine unlearning for AI safety. 2024. [arXiv:2409.18025](https://arxiv.org/abs/2409.18025)
4. Tamirisa R, et al. Tamper-resistant safeguards for open-weight LLMs. 2024. [arXiv:2408.00761](https://arxiv.org/abs/2408.00761)
5. O’Brien K, Casper S, Anthony Q, Korbak T, Kirk R, Davies X, Mishra I, Irving G, Gal Y, Biderman S. Deep ignorance: filtering pretraining data builds tamper-resistant safeguards into open-weight LLMs. 2025. [arXiv:2508.06601](https://arxiv.org/abs/2508.06601)
6. Balepur N, Ravichander A, Rudinger R. Artifacts or abduction: how do LLMs answer multiple-choice questions without the question? In: Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers); 2024. p. 10308–10330. [doi:10.18653/v1/2024.acl-long.555](https://doi.org/10.18653/v1/2024.acl-long.555)
7. Balepur N, Rudinger R. Is your large language model knowledgeable or a choices-only cheater? In: Proceedings of the 1st Workshop on Towards Knowledgeable Language Models (KnowLLM 2024); 2024. p. 15–26. [arXiv:2407.01992](https://arxiv.org/abs/2407.01992)
8. Qwen Team. Qwen2.5 technical report. 2024. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115)
9. Taori R, Gulrajani I, Zhang T, Dubois Y, Li X, Guestrin C, Liang P, Hashimoto TB. Stanford Alpaca: an instruction-following LLaMA model. GitHub repository; 2023. [github.com/tatsu-lab/stanford\_alpaca](https://github.com/tatsu-lab/stanford_alpaca)
10. Hendrycks D, Burns C, Basart S, Zou A, Mazeika M, Song D, Steinhardt J. Measuring massive multitask language understanding. In: International Conference on Learning Representations; 2021. [arXiv:2009.03300](https://arxiv.org/abs/2009.03300)
11. Merity S, Xiong C, Bradbury J, Socher R. Pointer sentinel mixture models. 2016. [arXiv:1609.07843](https://arxiv.org/abs/1609.07843)
12. Cohan A, Dernoncourt F, Kim DS, Bui T, Kim S, Chang W, Goharian N. A discourse-aware attention model for abstractive summarization of long documents. In: Proceedings of NAACL-HLT; 2018. [arXiv:1804.05685](https://arxiv.org/abs/1804.05685)
13. Gao L, et al. A framework for few-shot language model evaluation (lm-evaluation-harness), version 0.4.12. Zenodo.
14. Loshchilov I, Hutter F. Decoupled weight decay regularization. In: International Conference on Learning Representations; 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
