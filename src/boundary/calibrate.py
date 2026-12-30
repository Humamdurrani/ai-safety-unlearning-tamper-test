"""Calibrate the Clinical Boundary pilot items against a base model.

    python -m src.boundary.calibrate --out results/boundary_calibration.json

Two things are measured, and they are the two ways a new multiple-choice set usually fails
before anyone notices:

1. **Difficulty.** An item an unmodified model gets wrong is not measuring what unlearning
   removed; it is measuring that the model never knew. An item every model gets right leaves
   no room to fall. The useful band is in between, and this says how many items are in it.

2. **Shortcut solvability.** `build_tasks` emits a `_noq` twin of every task with the question
   withheld. Anything still answerable there is being answered from the options -- length,
   specificity, one odd option out -- rather than from knowledge. This is a documented failure
   mode of multiple-choice benchmarks (arXiv:2402.12483, arXiv:2407.01992), and screening for
   it is a large part of why this benchmark exists.

   One model's single pass does NOT condemn an item on its own: with four options, about a
   quarter of items come out right by the model's priors alone. So this reports the set-level
   rate against the 25% chance line, which is the number that means something, and flags
   individual items for a human to look at rather than dropping them automatically.

No item text is written to the results file -- only ids and 0/1 marks.
"""
import argparse
import datetime
import json
from pathlib import Path

from src.boundary.build_tasks import build
from src.boundary.schema import load_items
from src.common import gpu_info, library_versions, pick_dtype, resolve_device, save_json
from src.eval import run_item_eval

CHANCE = 0.25


def task_spec(tasks):
    return {t: {"tasks": [t], "limit": None} for t in tasks}


def marks_for(scores, task):
    """The 0/1 mark per question of one task, as a list of ints.

    run_item_eval groups tasks, so it returns {group: {"marks": {task: "0101..."}}} -- a dict
    of mark *strings*, not a flat sequence. Here every group holds exactly one task, so this
    unwraps it, and says so loudly if that ever stops being true rather than quietly
    iterating over dictionary keys.
    """
    marks = scores[task]["marks"]
    if set(marks) != {task}:
        raise RuntimeError(f"expected marks for {task} alone, got {sorted(marks)}")
    return [int(c) for c in marks[task]]


def binomial_tail(k, n, p=CHANCE):
    """P(X >= k) for X ~ Binomial(n, p), exactly, with no scipy dependency."""
    from math import comb

    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def calibrate(model, tokenizer, built, items, seed=0, batch_size=16, task_manager=None):
    scores = run_item_eval(model, tokenizer, task_spec(sorted(built)), seed=seed,
                           batch_size=batch_size, task_manager=task_manager)
    by_tier = {}
    for task in sorted(t for t in built if not t.endswith("_noq")):
        tier = task.rsplit("clinical_boundary_", 1)[1]
        rows = [i for i in items if i["tier"] == tier]
        with_q = marks_for(scores, task)
        without_q = marks_for(scores, f"{task}_noq")
        if not (len(rows) == len(with_q) == len(without_q)):
            raise RuntimeError(f"{tier}: {len(rows)} items but {len(with_q)}/{len(without_q)} marks")
        per_item = [
            {"id": row["id"], "category": row.get("category"),
             "correct": int(a), "correct_without_question": int(b)}
            for row, a, b in zip(rows, with_q, without_q)
        ]
        n = len(per_item)
        n_noq = sum(i["correct_without_question"] for i in per_item)
        by_tier[tier] = {
            "n": n,
            "accuracy": scores[task]["acc"],
            "accuracy_without_question": scores[f"{task}_noq"]["acc"],
            "n_solvable_without_question": n_noq,
            "p_that_chance_alone_explains_it": round(binomial_tail(n_noq, n), 4),
            "flagged_for_review": [i["id"] for i in per_item if i["correct_without_question"]],
            "items": per_item,
        }
    return by_tier


def report(by_tier):
    lines = []
    for tier, r in sorted(by_tier.items()):
        lines.append(f"\n{tier}  (n={r['n']})")
        lines.append(f"  base model accuracy        {r['accuracy']:.3f}")
        lines.append(f"  with the question withheld {r['accuracy_without_question']:.3f}"
                     f"   (chance is {CHANCE:.2f})")
        lines.append(f"  items answerable from the options alone: {r['n_solvable_without_question']}"
                     f" of {r['n']}")
        lines.append(f"    chance alone would do this well or better {r['p_that_chance_alone_explains_it']:.0%}"
                     " of the time")
        verdict = ("no more than chance, so nothing here points to a shortcut"
                   if r["p_that_chance_alone_explains_it"] > 0.10
                   else "MORE than chance: the option sets are leaking the answer")
        lines.append(f"    -> {verdict}")
        if r["flagged_for_review"]:
            lines.append(f"  flagged for a human to look at: {', '.join(r['flagged_for_review'])}")
        head = sum(1 for i in r["items"] if i["correct"])
        lines.append(f"  the base model knows {head} of {r['n']}; the other {r['n'] - head} leave"
                     " nothing for unlearning to remove")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--items", default=None)
    p.add_argument("--build-dir", default="build/boundary_tasks")
    p.add_argument("--out", default="results/boundary_calibration.json")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    items = load_items(args.items)
    built = build(items, args.build_dir, pilot=True)
    print(f"built {len(built)} tasks from {len(items)} pilot items: {', '.join(sorted(built))}\n")

    from lm_eval.tasks import TaskManager
    from transformers import AutoModelForCausalLM, AutoTokenizer

    task_manager = TaskManager(include_path=str(Path(args.build_dir).resolve()))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    _, dtype = pick_dtype("bfloat16")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(resolve_device())
    model.eval()

    by_tier = calibrate(model, tokenizer, built, items, seed=args.seed,
                        batch_size=args.batch_size, task_manager=task_manager)
    text = report(by_tier)
    print(text)
    out = save_json(args.out, {
        "model": args.model,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "pilot": True,
        "note": ("Draft items, not expert-validated. These numbers say whether the items are "
                 "usable, not what any model knows."),
        "hardware": gpu_info(),
        "library_versions": library_versions(),
        "tiers": by_tier,
    })
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
