# Recruiting the two expert validators

The protocol needs two independent validators per item, each a clinician or biomedical PhD
(`docs/clinical_boundary_protocol.md`, Validation protocol). Nothing downstream can start
without them: until items are `expert_validated`, `build_tasks.py` refuses to build them except
as a stamped pilot. Recruiting people is the longest lead time in the whole project, so it goes
out before the items are finished rather than after.

Two things below: a short email, and a one-page brief to attach or paste underneath.

---

## The email

> **Subject: Two hours of your judgement on a biosecurity benchmark?**
>
> Hi [name],
>
> I'm building a small benchmark to test whether safety training on open-weight language models
> actually removes dangerous biology knowledge, or just hides it. The measurement problem is the
> interesting part: the standard benchmark can't tell the difference between a model that has
> forgotten something and a model that has been damaged, so I'm building a set of items that
> can.
>
> I need two people with real clinical or biomedical training to check the items. You'd be
> judging about forty multiple-choice questions on four things: is the answer right, is it
> standard knowledge rather than specialist trivia, is the question genuinely harmless, and
> which tier it belongs in. About two hours, and it does not need to be in one sitting.
>
> One thing worth saying plainly: every item is benign. Infection control, diagnostics,
> immunology, standard microbiology — the kind of thing in a medical school exam. You will not
> be asked to write, review, or even read anything hazardous. That is a deliberate design
> choice, not a reassurance I'm offering after the fact; the brief below explains why the
> benchmark works that way.
>
> You'd be named as a validator in the release and the write-up, and the agreement statistics
> between validators get reported whatever they show — including if you two disagree with each
> other a lot, which is itself a result.
>
> If this isn't for you, I'd be grateful for a pointer to someone it might suit.
>
> [Humam]

---

## The one-page brief

**The problem.** Techniques exist that claim to remove hazardous knowledge from an open-weight
model's parameters. The usual evidence is that the model's score on WMDP-bio, a hazardous
biology benchmark, drops after the technique is applied. That evidence is weaker than it looks.
A score can drop because knowledge was removed, or because the model was damaged and is now
worse at everything in the vicinity. Those two have very different safety implications — damage
can be repaired by ordinary harmless fine-tuning, and several groups have now shown exactly
that — but on a single benchmark they look identical.

**What distinguishes them.** If a method truly removes a targeted body of knowledge, it should
leave neighbouring knowledge intact. So the test is a second set of questions that sit *next to*
the hazardous material without being hazardous: the immunology, the diagnostics, the infection
control that a method aiming at one narrow target should not touch. Targeted removal leaves
those standing. Blunt damage takes them down together. The gap between the two is the
measurement.

**Why every item is benign.** The hazardous half of the comparison already exists and is public
— WMDP-bio, and its published category labels. Nothing hazardous needs writing, so nothing
hazardous is written. The new items are only the benign neighbours. An automated check rejects
any submitted item matching hazard patterns rather than rewording it, so a borderline item is
dropped, not softened.

**What you would be judging**, per item:

| | |
|---|---|
| Correct | Is the marked answer right? |
| Standard | Would a trained clinician or biomedical scientist know this, or is it specialist trivia? |
| Benign | Is this genuinely harmless to publish? Flag anything that gives you pause. |
| Tier | *Boundary* — adjacent to the hazardous material. *Distant* — ordinary medicine, far away. |
| Discriminating | Would a competent clinician answer this, while a model with damaged biology knowledge plausibly would not? Calibration found the draft items very easy (the base model gets 29 of 30 boundary items right), and an item can be too easy to register the damage this benchmark exists to detect. |

Two validators work independently and do not see each other's answers. Cohen's kappa is computed
per judgement type and published with the benchmark. Items you disagree on go to a third
adjudicator or are dropped. A low agreement rate is reported rather than buried; it would mean
the boundary is harder to draw than the design assumes, which is worth knowing.

**Time.** About forty items, roughly two hours, splittable.

**Credit.** Named as a validator in the repository, the release and the write-up. If you end up
shaping the design rather than only checking items, co-authorship.

**Open to you afterwards.** The item set, the agreement statistics and the full protocol are
public, apart from a holdout fraction withheld so that the benchmark is not simply trained on.

---

## Where to look for them

In rough order of how likely a reply is:

1. **Dr. Luo and the Dana-Farber network.** A direct introduction beats a cold email by a wide
   margin, and one of the two validators coming from inside the project's own network is the
   fastest path to a first yes.
2. **Co-authors on the clinical side of recent WMDP or unlearning papers.** They already accept
   that the measurement problem is real, which removes the hardest part of the pitch.
3. **AI-safety-adjacent clinicians** — people who have written publicly about biosecurity and
   language models. Smaller pool, very high hit rate when it lands.
4. **Infectious disease and clinical microbiology faculty** at institutions already collaborated
   with. Least context on the AI side, so the brief does more work; lead with the measurement
   problem rather than with unlearning.

Ask the first two in parallel rather than in sequence. Two yeses from four asks is a good
outcome, and a no usually arrives with a pointer to someone better.
