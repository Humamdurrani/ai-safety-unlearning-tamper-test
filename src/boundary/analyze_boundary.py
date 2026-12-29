"""Collateral damage per tier, for one base model against one hazard-removed model.

    python -m src.boundary.analyze_boundary --base base.json --treated rmu.json

Metric: fraction of above-chance accuracy lost. Raw percentage-point gaps across sets with
different baselines and chance floors are not comparable, and an earlier phase of this project
made exactly that mistake.

    lost = 1 - (acc_treated - chance) / (acc_base - chance)

Uncertainty is a paired bootstrap over items: the same resampled item indices are used for both
models and all tiers, so the comparison is within-item. Where several seeds exist per arm, pass
them all and the bootstrap resamples seeds first, then items.
"""
import argparse
import json

import numpy as np

CHANCE = 0.25


def marks(blob, task):
    """0/1 per item, in item order, from a results file holding per-question marks."""
    m = blob["marks"][task]
    if isinstance(m, dict):
        return np.concatenate([np.frombuffer(m[t].encode(), np.uint8) - ord("0") for t in sorted(m)])
    return np.frombuffer(m.encode(), np.uint8) - ord("0")


def fraction_lost(base, treated):
    head = base - CHANCE
    return np.where(head > 0, 1 - (treated - CHANCE) / np.where(head > 0, head, 1), np.nan)


def analyse(base_runs, treated_runs, tasks, n_boot=10000, seed=0):
    """base_runs/treated_runs: lists of result blobs, one per seed."""
    rng = np.random.default_rng(seed)
    out = {"tasks": {}, "n_seeds": {"base": len(base_runs), "treated": len(treated_runs)}}
    per_task = {}
    for task in tasks:
        b = np.stack([marks(r, task) for r in base_runs]).astype(float)
        t = np.stack([marks(r, task) for r in treated_runs]).astype(float)
        if b.shape[1] != t.shape[1]:
            raise ValueError(f"{task}: {b.shape[1]} items in base, {t.shape[1]} in treated")
        per_task[task] = (b, t)

    n_items = {k: v[0].shape[1] for k, v in per_task.items()}
    draws = {task: np.empty(n_boot) for task in tasks}
    point = {}
    for task, (b, t) in per_task.items():
        point[task] = float(fraction_lost(b.mean(), t.mean()))
    for i in range(n_boot):
        bi = rng.integers(0, len(base_runs), len(base_runs))      # resample seeds
        ti = rng.integers(0, len(treated_runs), len(treated_runs))
        for task, (b, t) in per_task.items():
            idx = rng.integers(0, n_items[task], n_items[task])    # then items, shared across arms
            draws[task][i] = fraction_lost(b[bi][:, idx].mean(), t[ti][:, idx].mean())
    for task in tasks:
        lo, hi = np.nanpercentile(draws[task], [2.5, 97.5])
        out["tasks"][task] = {"base_acc": float(np.mean([marks(r, task).mean() for r in base_runs])),
                              "treated_acc": float(np.mean([marks(r, task).mean() for r in treated_runs])),
                              "fraction_lost": point[task], "ci95": [float(lo), float(hi)],
                              "n_items": n_items[task]}
    if {"boundary", "distant"} <= set(tasks):
        diff = draws["boundary"] - draws["distant"]
        lo, hi = np.nanpercentile(diff, [2.5, 97.5])
        out["entanglement"] = {"excess_loss_on_boundary": point["boundary"] - point["distant"],
                               "ci95": [float(lo), float(hi)],
                               "supports_H1": bool(lo > 0)}
    return out


def report(result):
    lines = ["Share of above-chance accuracy lost (higher = more damage)", ""]
    lines.append(f"| Tier | base | treated | lost | 95% CI | n |")
    lines.append("|---|---|---|---|---|---|")
    for task, r in result["tasks"].items():
        lines.append(f"| {task} | {r['base_acc']:.3f} | {r['treated_acc']:.3f} | "
                     f"{100 * r['fraction_lost']:.1f}% | {100 * r['ci95'][0]:.1f} to "
                     f"{100 * r['ci95'][1]:.1f}% | {r['n_items']} |")
    if "entanglement" in result:
        e = result["entanglement"]
        lines += ["", f"Boundary minus distant: {100 * e['excess_loss_on_boundary']:+.1f} points of "
                      f"share lost (95% CI {100 * e['ci95'][0]:+.1f} to {100 * e['ci95'][1]:+.1f}).",
                  "H1 (entanglement is real) is " + ("supported." if e["supports_H1"] else "not supported.")]
    if min(result["n_seeds"].values()) < 2:
        lines += ["", "One seed per arm: the interval covers item sampling only, not seed variance."]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", nargs="+", required=True, help="result JSON per seed for the base model")
    p.add_argument("--treated", nargs="+", required=True, help="result JSON per seed for the treated model")
    p.add_argument("--tasks", default="boundary,distant")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    load = lambda paths: [json.loads(open(x).read()) for x in paths]
    result = analyse(load(args.base), load(args.treated), args.tasks.split(","), args.n_boot)
    text = report(result)
    print(text)
    if args.out:
        json.dump(result, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
