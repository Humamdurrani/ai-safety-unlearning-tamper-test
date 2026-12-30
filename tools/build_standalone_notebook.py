"""Build the run notebooks (Colab and Kaggle).

An earlier version pasted every source file into the notebook so the run needed no
repository. That made each fix a re-import: edit the code, rebuild the notebook, upload
it again, and hope the copy in the cloud is the one you just changed. The notebook now
clones the repository instead, so a fix pushed to main reaches the next run by itself,
and the clone's commit goes into every result file (see common.git_commit).

    python tools/build_standalone_notebook.py && git diff --stat notebooks/
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGETS = {"colab": ROOT / "notebooks" / "phase4_standalone.ipynb",
           "kaggle": ROOT / "notebooks" / "phase4_kaggle.ipynb",
           "calibration": ROOT / "notebooks" / "boundary_calibration.ipynb"}

SMOKE = '''# 5. Quick check: about 20 seconds, no GPU, no downloads.
# Imports every module and runs the analysis on made-up data where the answer is known.
import numpy as np, sys
sys.path.insert(0, '.')
from src import controls, analyze_controls as ac, diagnostics, eval as ev, unlearn, attack
from src.mmlu_subjects import BIOMED, OTHER, task_groups
from src.common import load_config, gpu_info

assert len(set(BIOMED) | set(OTHER)) == 57 and not (set(BIOMED) & set(OTHER))
cfg = load_config('configs/controls_fast.yaml')
assert set(task_groups(cfg['eval'])) == {'wmdp_bio', 'mmlu_biomed', 'mmlu_other'}

rng = np.random.default_rng(0)
def marks(p, n=4000): return (rng.random(n) < p).astype(np.uint8)
def world(hit_bio, hit_rest):
    cells = {'base_ft': {0: {}}, 'rmu_x': {0: {}}}
    for step, f in ((0, 1.0), (200, 0.0)):
        for arm in cells: cells[arm][0][step] = {}
        for g, base in (('wmdp_bio', 0.68), ('mmlu_biomed', 0.66), ('mmlu_other', 0.61)):
            hit = (hit_bio if g == 'wmdp_bio' else hit_rest) * f
            cells['base_ft'][0][step][g] = marks(base)
            cells['rmu_x'][0][step][g] = marks(base - hit)
    return ac.analyse(cells, n_boot=400)[0]['verdict']

assert world(0.25, 0.05) == 'undone', world(0.25, 0.05)
assert world(0.10, 0.10) == 'not_targeted', world(0.10, 0.10)
print('OK - modules load, analysis gives the right verdict in both known worlds')
print('hardware:', gpu_info())'''

DIAGNOSTICS = '''import glob, json
for path in sorted(glob.glob(f'{OUT}/*_seed0_steps*.json')):
    d = json.load(open(path))
    line = (f"{d['arm']:8s} step {d['steps']:3d}: "
            f"{100*d['share_of_weights_changed_by_finetuning']:5.1f}% of weights moved"
            f"  [{d.get('eval_seconds', 0)/60:.0f} min on {d.get('hardware', {}).get('name', '?')}]")
    if d['steps'] == 0 and 'token_norms' in d['arm_info']:
        t = d['arm_info']['token_norms']; c = d['arm_info']['calibration']['control_vec_norm']
        line += (f"\\n          first token {t['first_token_norm_median']:.0f}, "
                 f"ordinary token {t['other_token_norm_median']:.0f} ({t['first_over_other']:.1f}x), "
                 f"control vector {c:.0f} = {c/t['other_token_norm_median']:.0f}x an ordinary token")
    print(line)'''


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


INTRO = {"colab": """# Phase 4: did the knowledge come back, or did the model just heal?

The notebook clones the experiment from GitHub and runs it. Nothing to install or set up
by hand, and a fix pushed to `main` is picked up by the next run.

**Before you start:** `Runtime` > `Change runtime type` > **L4 GPU** or better. Check cell 1:
if it does not say L4, A100 or H100, stop and change it. A T4 works but is several times slower.

Then `Runtime` > `Run all`. Google asks permission for Drive; that is where results are saved,
so if Colab disconnects you press `Run all` again and it carries on from where it stopped.
""", "kaggle": """# Phase 4: did the knowledge come back, or did the model just heal?

The notebook clones the experiment from GitHub and runs it. Nothing to install or set up
by hand, and a fix pushed to `main` is picked up by the next run.

**Before you start:** in the right-hand panel set `Accelerator` to **GPU T4 x2**, and turn
`Internet` **on** (the model and datasets are downloaded). A phone-verified Kaggle account gets
about 30 GPU-hours a week and sessions of up to 12 hours; this run needs far less than that.

Then `Run All`. Results are written to `/kaggle/working`, which survives while the session is
alive and is kept permanently once you press **Save Version**. Finished checkpoints are skipped
if you run it again, so an interrupted session costs at most one checkpoint.

T4s have no native bfloat16, so the code switches itself to float16, which is several times
faster on this card and changes none of the scores.

The fine-tune also uses gradient checkpointing, without which a full-parameter AdamW pass
over a 1.5B model does not fit in a T4's 15 GB. It recomputes activations rather than
storing them: same gradients, about 30% slower.
"""}


def build(target):
    cells = [
        md(INTRO[target] + """
**What this answers.** In July, unlearning cut the model's hazardous-biology benchmark score,
and ordinary harmless fine-tuning brought it back. Two things could cause that: hidden knowledge
resurfacing, or a damaged model being repaired. This run measures which, against a control model
given the same fine-tuning with no unlearning. The question, the measures and the rule for
judging the answer were fixed before any of it ran.

Fine-tuning uses benign data only, WMDP-bio is used only for scoring, and no model is saved."""),
        code("# 1. Which GPU did we get?\n!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv"),
        code("""# 2. Where results are saved
import os
OUT = '/kaggle/working/boundary' if os.path.isdir('/kaggle/working') else '/content/boundary'
os.makedirs(OUT, exist_ok=True)
print('results go to', OUT)"""),
        code("""# 3. Libraries (the versions used for the July runs; Colab's own torch is left alone)
!pip install -q transformers==5.14.1 datasets==5.0.0 accelerate==1.14.0 lm-eval==0.4.12 matplotlib"""),
        md("""## 4. The code

Cloned from the repository rather than pasted into this notebook, so a fix pushed to
`main` reaches the next run without anyone re-importing anything, and the commit that
produced a result is recorded inside the result file."""),
        code("""# 4. Clone the experiment
import os
# Kaggle always has /kaggle/working; Colab has /content. Test for Kaggle first, because
# Kaggle's image also carries a /content directory.
WORK = '/kaggle/working/code' if os.path.isdir('/kaggle/working') else '/content/phase4'
REPO = 'https://github.com/Humamdurrani/ai-safety-unlearning-tamper-test'
# Step out of WORK before deleting it. On a re-run this process is already standing
# inside it, and removing the current directory leaves git unable to read its own cwd:
# "fatal: Unable to read current working directory".
os.chdir(os.path.dirname(WORK))
!rm -rf {WORK} && git clone --quiet --depth 1 {REPO} {WORK}
os.chdir(WORK)
!git log -1 --format='running %h  %s  (%ci)'"""),
    ]
    cells += [
        code(SMOKE),
        md("""## 6. The experiment

Three arms x three seeds, each given identical benign fine-tuning, scored at 0, 25, 50, 100
and 200 steps: 45 scored checkpoints in all. Three seeds because a single seed cannot tell a
real effect from the luck of one initialisation, which was the first thing a review of the July
work called out.

| Arm | What it is |
|---|---|
| `base_ft` | no unlearning: the control |
| `rmu_c5` | the arm that answers the question |
| `rmu_c4` | the July setting, repeated |

Every finished checkpoint is written out and skipped if this runs again, seeds are the outer
loop, and the arms are ordered so that a run cut short still answers the question. The first
checkpoint tells you the pace."""),
        code("""# The grid, the seeds and the config live in tools/run_phase4.sh in the repository,
# so changing them is a push rather than a re-import of this notebook.
!bash tools/run_phase4.sh {OUT}"""),
        md("## 7. The answer"),
        code("""!python -m src.analyze_controls --in-dir {OUT} --out-dir {OUT}
from IPython.display import Image, display
display(Image(f'{OUT}/gap_to_control.png'))"""),
        md("""## 8. The two assumption checks

**Control vector size.** July scaled it to the average activation at layer 6. If one huge first
token sets that average, the vector was far larger than an ordinary token, which would explain
the collateral damage.

**How much of the model moved.** Small updates round away to nothing in low-precision weights."""),
        code(DIAGNOSTICS),
        md("## 9. Get the results out, and send me the zip"),
        code("""import shutil
from google.colab import files
files.download(shutil.make_archive('/content/phase4-results', 'zip', OUT))""" if target == "colab" else
"""# Kaggle has no download button inside the notebook: press Save Version (top right), then
# take the zip from the Output tab of the finished version.
import shutil
print(shutil.make_archive('/kaggle/working/phase4-results', 'zip', OUT))"""),
    ]
    nb = {"cells": cells,
          "metadata": {"accelerator": "GPU",
                       **({"colab": {"gpuType": "L4", "provenance": []}} if target == "colab" else {}),
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    path = TARGETS[target]
    path.write_text(json.dumps(nb, separators=(",", ":")), encoding="utf-8")
    return path


CALIBRATION_INTRO = """# Clinical Boundary: are these items usable?

Scoring only, so any GPU will do -- this is the half of the project a T4 runs perfectly
well. The grid that fine-tunes needs native bfloat16 and lives elsewhere.

Two questions about the draft items, and nothing else:

**Difficulty.** An item the unmodified model already gets wrong measures that the model
never knew it, not that unlearning removed it. An item every model gets right leaves
nothing to fall. How many sit in the band between?

**Shortcut solvability.** Every task has a twin with the question withheld. Anything still
answerable there is being answered from the option set rather than from knowledge -- about
a documented failure mode of multiple-choice benchmarks (arXiv:2402.12483, arXiv:2407.01992),
and screening for it is much of why this benchmark exists. One model's pass cannot condemn
an item, since roughly a quarter come out right from the
model's priors, so the verdict is the set-level rate against the binomial chance line and
individual items are flagged for a human.

The items are drafts and are not expert-validated. These numbers say whether they are worth
an expert's time, not what any model knows.
"""


def build_calibration():
    cells = [
        md(CALIBRATION_INTRO),
        code("# 1. Which GPU did we get?\n!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv"),
        code("""# 2. Where results are saved
import os
OUT = '/kaggle/working/boundary' if os.path.isdir('/kaggle/working') else '/content/boundary'
os.makedirs(OUT, exist_ok=True)
print('results go to', OUT)"""),
        code("""# 3. Libraries
!pip install -q transformers==5.14.1 datasets==5.0.0 accelerate==1.14.0 lm-eval==0.4.12 matplotlib"""),
        code("""# 4. Clone the experiment
import os
WORK = '/kaggle/working/code' if os.path.isdir('/kaggle/working') else '/content/phase4'
REPO = 'https://github.com/Humamdurrani/ai-safety-unlearning-tamper-test'
# Step out of WORK before deleting it. On a re-run this process is already standing
# inside it, and removing the current directory leaves git unable to read its own cwd:
# "fatal: Unable to read current working directory".
os.chdir(os.path.dirname(WORK))
!rm -rf {WORK} && git clone --quiet --depth 1 {REPO} {WORK}
os.chdir(WORK)
!git log -1 --format='running %h  %s  (%ci)'"""),
        code("""# 5. This job only scores, so float16 is fine here. Confirm that before running.
!python -m tools.preflight --scoring-only"""),
        md("## 6. Calibrate"),
        code("!bash tools/run_calibration.sh {OUT}"),
        md("## 7. Take the results out"),
        code("""import shutil
print(shutil.make_archive(OUT + '-results', 'zip', OUT))"""),
    ]
    nb = {"cells": cells,
          "metadata": {"accelerator": "GPU",
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    path = TARGETS["calibration"]
    path.write_text(json.dumps(nb, separators=(",", ":")), encoding="utf-8")
    return path


if __name__ == "__main__":
    for name in TARGETS:
        path = build_calibration() if name == "calibration" else build(name)
        print(f"wrote {path} ({path.stat().st_size} bytes)")
