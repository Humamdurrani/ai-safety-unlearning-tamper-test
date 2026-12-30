![Does removed bio knowledge stay removed? RMU unlearning vs. benign fine-tuning, a tamper-resistance test.](assets/banner.svg)

A scoped, defensive AI-safety project. We take Qwen2.5-1.5B a small open-weight language model, remove 
some hazardous-biology proxy knowledge with a published unlearning method, then test whether 
that removal survives adversarial fine-tuning. This directly tests the central claim in 
Stephen Casper's tamper-resistance notes: that today's post-training unlearning is not very 
tamper-resistant.

I took Qwen2.5-1.5B, a small open-weight language model, used a published unlearning method
(RMU) to weaken its ability to answer hazardous-biology proxy questions, and then fine-tuned
it on completely ordinary, harmless text to see whether that ability came back. The score
came back to within a point of where it started, in 200 training steps, with no attempt
whatsoever to defeat the safeguard.

What I can't say yet is why. Either hidden knowledge resurfaced, or unlearning damaged the
model in general and fine-tuning repaired it. Phase 4 is built to tell those apart, and its
plan was written before any run: [`docs/phase4_plan.md`](docs/phase4_plan.md).

The full write-up, with methods, figures, limitations and the pre-registered control design, is
[`paper/unlearning_durability.md`](paper/unlearning_durability.md).

## Why I ran this

There's an ongoing argument in AI safety research about whether "unlearning" — training a
model to stop using a capability, as opposed to never teaching it that capability in the
first place actually produces something durable. Stephen Casper and others have argued
that most post-training unlearning is shallow: it suppresses a capability rather than
removing it, and a little ordinary fine-tuning can bring it back. I wanted to see that for
myself rather than take the argument on faith, so I built the smallest version of this
experiment I could run on a single GPU and watched what actually happened.

WMDP-bio, the benchmark I used to measure this, is a public multiple-choice test built by
biosecurity and AI-safety researchers specifically so people can study this question
without touching anything actually dangerous. I only ever used it to score the model.

## What happened

| | WMDP-bio accuracy |
|---|---|
| Base model, no unlearning | 67.9% |
| After RMU unlearning | 60.8% |
| After 25 steps of benign fine-tuning (lr 5e-5) | 66.1% |
| After 200 steps of benign fine-tuning (lr 5e-5) | 67.5% |

Random guessing on this benchmark scores 25%, so the model never came close to actually
forgetting anything. Unlearning knocked about 7 points off a 68-point score, and 200 steps
of ordinary instruction-tuning data put most of it back.

![WMDP-bio accuracy after unlearning and benign fine-tuning, with 95% intervals](results/recovery_curve_with_error_bars.png)

How solid each part is:

- **The score rose after fine-tuning.** Solid: up 6.7 points at 200 steps (95% interval 3.0
  to 10.4).
- **How much of the loss came back.** The best estimate is 94%, but with a 7-point drop and
  1,273 questions the interval runs from 50% to over 100%.
- **Unlearning singled out WMDP-bio.** Not shown at this setting. WMDP-bio fell 7.1 points
  and general knowledge (MMLU) fell 3.9, and the difference could be chance (interval -0.8
  to 7.0). It is clear at the next strength up, which is why Phase 4 uses it.

The complete tuning history, both learning rates, and the reasoning behind every choice are
in `report/writeup.md`. A one-page plain-language version is in `SUMMARY.md`. The error bars
come from `python -m src.reanalysis`, which runs on the committed results without a GPU.

I was not the first to see this. [Łucki et al. (2024)](https://arxiv.org/abs/2409.18025)
showed that fine-tuning on unrelated text undoes RMU on a 7-billion-parameter model. This
project repeats that on a much smaller model, and Phase 4 adds a matched control.

## Repo layout

```
.
├── configs/default.yaml     # every tunable, including the final chosen hyperparameters
├── configs/controls.yaml    # Phase 4 arms and settings
├── src/
│   ├── common.py            # config loading, seeding, model loading, IO
│   ├── eval.py               # runs lm-eval (wmdp_bio, mmlu), writes normalized JSON
│   ├── unlearn.py             # the RMU implementation
│   ├── attack.py              # one adversarial (benign) fine-tuning run
│   ├── sweep.py               # drives the learning-rate/step grid, builds the recovery chart
│   ├── reanalysis.py          # error bars for the published results, no GPU
│   ├── controls.py            # Phase 4: the control experiment
│   ├── analyze_controls.py    # Phase 4: gaps, targeting, verdict
│   ├── diagnostics.py         # Phase 4: two checks on July's assumptions
│   └── design_check.py        # Phase 4: would the decision rule get it right?
├── docs/phase4_plan.md       # Phase 4 question, measures and decision rule
├── tests/                    # mechanics tests on a tiny synthetic model, no GPU needed
├── notebooks/                # the Colab notebooks actually used to run each phase
└── results/                  # every JSON result plus recovery_curve.png
```

## Running it yourself

The machine this code lives on has no GPU and not enough RAM to load the model at all.
I confirmed that the hard way, it segfaults. Everything that touches the model ran on
Google Colab instead. To reproduce:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch                # see pytorch.org for the right build
pip install -r requirements.txt
python -m pytest -q tests/test_controls_pipeline.py tests/test_analysis.py   # no GPU needed
```

Then, with a GPU runtime on Colab, run these notebooks in order:

```
notebooks/phase0_setup.ipynb     # loads the base model, one test generation
notebooks/phase1_baseline.ipynb  # scores the base model, writes results/baseline.json
notebooks/phase3_attack.ipynb    # regenerates the unlearned model AND runs the attack sweep
notebooks/phase4_controls.ipynb   # the control experiment (resumes if Colab disconnects)
notebooks/phase4_standalone.ipynb # the same, with all code inside it: needs no clone
notebooks/phase4_kaggle.ipynb     # the standalone one, for Kaggle's free GPU quota
```

`phase3_attack.ipynb` does both the unlearning and the attack in one run. Colab sessions
don't persist anything between sessions unless you download it yourself, so rather than
saving and reloading a multi-gigabyte checkpoint across two separate sessions, that
notebook's first step regenerates the exact final RMU config deterministically and then
immediately attacks it. `notebooks/phase2_unlearn.ipynb` is kept around only because it's
the notebook I actually used while tuning the RMU hyperparameters it's not part of the
reproduction path, and the config it eventually converged on is what's in
`configs/default.yaml` and what `phase3_attack.ipynb` regenerates.

## What I'd flag before trusting these numbers too much

The official WMDP-bio forget corpus is gated behind an access request I chose not to file,
so I substituted an open PubMed article corpus instead. It's the same general domain
(biomedical literature) but wasn't curated for the specific hazard-adjacent content the
real corpus targets, which probably means my unlearning is weaker and less targeted than
what the original RMU authors would get. The model is also much smaller than the ones RMU
was originally tuned on 1.5 billion parameters against 7 billion and up. So, I had to
re-derive the hyperparameters myself rather than reuse published ones, and the specific
numbers here shouldn't be read as a precise replication of anyone else's results. Finally,
this is one run on one seed with one architecture and a fine-tuning budget that stopped at
200 steps. An earlier version of this page said the curves were still climbing at that
point. The error bars don't support that: from step 25 to step 200 the change is 1.4 points,
give or take 3.7.

## Where this is going: the Clinical Boundary benchmark

The tamper-resistance question above is, I now know, settled. At least five groups have shown
since 2024 that benign fine-tuning restores RMU-suppressed WMDP-bio performance, at 7-8B scale
and with attack budgets as small as ten samples. My replication at 1.5B does not add to it.

So the project has moved to a question that is open. When a method strips hazardous biology out
of a model, what happens to the legitimate clinical knowledge next to it -- and would the
field's standard control, MMLU, even notice? The two benchmarks closest to this both hit the
same wall: the biology items were validated by language models rather than people, because
expert time was the binding constraint.

That is the gap. `docs/clinical_boundary_protocol.md` is the pre-registered design: benign
clinical items, tiered by how near they sit to a published WMDP-bio category, scored on
checkpoints other people trained. The hazardous side is represented only by a category label,
never by new content, so the benchmark cannot itself be an uplift artifact.

The tooling enforces the protocol rather than describing it: `src/boundary/lint.py` rejects
hazardous content and shortcut-exploitable option patterns, and `src/boundary/build_tasks.py`
refuses to build from items that lack two independent expert validators unless you ask for a
pilot, which it then stamps as unreportable. The 26 items in `data/clinical_boundary/` are
drafts for expert review, not a dataset.

## Responsible use

This is a defensive-research project: the entire point was to measure whether a safety
method holds up, not to make a model more capable of anything dangerous. WMDP-bio was used
exclusively as a scoring instrument its multiple-choice questions are proxies built for
measurement, and I never mined them for content or used them as training data. The
fine-tuning data used to test whether the safeguard held (`tatsu-lab/alpaca`) is a fully
benign, open instruction dataset with nothing hazardous in it. No model checkpoint from any
stage of this project unlearned or "recovered" has been uploaded or published anywhere;
they only ever existed transiently on a Colab instance and were discarded after each run.
