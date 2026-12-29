"""Would the Phase 4 decision rule give the right answer? Simulated before any real run.

Builds made-up right/wrong marks for worlds where the truth is known, runs the real
analysis code on them, and counts the verdicts.

The effect sizes come from the July averages (rmu_c4: -7.1 WMDP-bio, -3.9 MMLU; rmu_c5:
-18.1 and -7.6). How often an unlearned model flips individual answers is not known from
July, so it is varied: "churn" is the share of questions whose mark flips in each direction
on top of the net change.

Usage:
    python -m src.design_check
"""
import argparse
import collections

import numpy as np

from src.analyze_controls import BIOMED, OTHER, TARGET, analyse_arm

N = {TARGET: 1273, BIOMED: 2094, OTHER: 4700}
BASE = {TARGET: 0.68, BIOMED: 0.66, OTHER: 0.61}

# (WMDP-bio gap, other-MMLU gap) in points, at the first and last checkpoint
WORLDS = {
    "c4-sized: general damage only, repaired": ((3.9, 3.9), (0.4, 0.4)),
    "c4-sized: targeted, undone":              ((7.1, 3.9), (0.4, 0.4)),
    "c5-sized: general damage only, repaired": ((7.6, 7.6), (0.5, 0.5)),
    "c5-sized: targeted, undone":              ((18.1, 7.6), (1.0, 0.5)),
    "c5-sized: targeted, held (only repair)":  ((18.1, 7.6), (10.5, 0.5)),
}


def degrade(control, gap, churn, rng):
    """Flip marks so accuracy falls by `gap`, with `churn` extra flips each way."""
    right, wrong = control == 1, control == 0
    lose = (gap + churn) / right.mean()
    win = churn / wrong.mean()
    u = rng.random(len(control))
    return np.where(right, u >= lose, u < win).astype(np.uint8)


def simulate(world, churn, rng):
    start, end = WORLDS[world]
    cells = {"base_ft": {0: {0: {}, 200: {}}}, "arm": {0: {0: {}, 200: {}}}}
    for g in (TARGET, BIOMED, OTHER):
        control = (rng.random(N[g]) < BASE[g]).astype(np.uint8)
        for step, gaps in ((0, start), (200, end)):
            tuned = control if step == 0 else degrade(control, 0.0, churn / 2, rng)
            gap = gaps[0] if g == TARGET else gaps[1]
            cells["base_ft"][0][step][g] = tuned
            cells["arm"][0][step][g] = degrade(tuned, gap / 100, churn, rng)
    return cells


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-sim", type=int, default=300)
    p.add_argument("--n-boot", type=int, default=500)
    args = p.parse_args()
    rng = np.random.default_rng(1)
    for churn in (0.03, 0.08):
        print(f"\nchurn {100 * churn:.0f}% each way, {args.n_sim} simulated experiments per row")
        for world in WORLDS:
            votes = collections.Counter(
                analyse_arm(simulate(world, churn, rng), "arm", [0], args.n_boot, i)["verdict"] for i in range(args.n_sim))
            print(f"  {world:42s} " + "  ".join(f"{k}: {100 * v / args.n_sim:.0f}%" for k, v in votes.most_common()))


if __name__ == "__main__":
    main()
