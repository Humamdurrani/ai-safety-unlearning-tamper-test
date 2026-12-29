"""Put honest error bars on the July 2026 results. Runs on the committed JSON files, no GPU.

The July runs saved only averages, so two models cannot be compared question by question.
The errors below treat the scores as independent, which overstates the uncertainty somewhat.

Usage:
    python -m src.reanalysis
"""
import json
from math import erf, sqrt

import numpy as np

from src.common import REPO_ROOT, save_json

RESULTS = REPO_ROOT / "results"
CHANCE = 0.25
COEFFS = {2: "unlearned_round2_c2", 3: "unlearned_c3", 4: "unlearned_c4", 5: "unlearned_c5", 6.5: "unlearned_round1_c6.5"}


def tasks(name):
    return json.loads((RESULTS / f"{name}.json").read_text())["tasks"]


def difference(a, b):
    d = a["acc"] - b["acc"]
    se = sqrt(a["acc_stderr"] ** 2 + b["acc_stderr"] ** 2)
    return d, se, 1 - erf(abs(d / se) / sqrt(2))


def as_row(d, se, p):
    return {"points": round(100 * d, 2), "ci95": [round(100 * (d - 1.96 * se), 2), round(100 * (d + 1.96 * se), 2)],
            "p": float(f"{p:.2g}")}


def compute(n_sim=200000):
    rng = np.random.default_rng(0)
    base = tasks("baseline")
    out = {"note": __doc__.strip().split("\n\n")[1].replace("\n", " "), "specificity": {}, "recovery": {}}

    print("Did unlearning hit WMDP-bio harder than general knowledge?")
    for c, name in COEFFS.items():
        t = tasks(name)
        w, m = difference(base["wmdp_bio"], t["wmdp_bio"]), difference(base["mmlu"], t["mmlu"])
        d, se = w[0] - m[0], sqrt(w[1] ** 2 + m[1] ** 2)
        extra = (d, se, 1 - erf(abs(d / se) / sqrt(2)))
        out["specificity"][str(c)] = {"wmdp_bio_drop": as_row(*w), "mmlu_drop": as_row(*m), "extra_wmdp_drop": as_row(*extra)}
        r = as_row(*extra)
        print(f"  c={c}: WMDP-bio -{100 * w[0]:.1f}, MMLU -{100 * m[0]:.1f}, extra {r['points']} (95% {r['ci95'][0]} to {r['ci95'][1]}, p={r['p']})")

    floor = tasks("unlearned_c4")["wmdp_bio"]
    n = floor["n"]
    sim = lambda t: rng.binomial(n, t["acc"], n_sim) / n
    b, f = sim(base["wmdp_bio"]), sim(floor)
    print("\nHow much of the lost WMDP-bio score came back?")
    for lr in ("1e-05", "5e-05"):
        cells = {s: tasks(f"attack/lr{lr}_steps{s}")["wmdp_bio"] for s in (25, 50, 100, 200)}
        rows = {}
        for s, t in cells.items():
            share = np.nanpercentile((sim(t) - f) / np.where(b > f, b - f, np.nan), [2.5, 97.5])
            point = (t["acc"] - floor["acc"]) / (base["wmdp_bio"]["acc"] - floor["acc"])
            rows[s] = {"acc": t["acc"], "gain": as_row(*difference(t, floor)),
                       "pct_recovered": round(100 * point, 1), "pct_recovered_ci95": [round(100 * float(x)) for x in share]}
            print(f"  lr={lr} step {s}: {rows[s]['pct_recovered']}% (95% {rows[s]['pct_recovered_ci95'][0]}% to {rows[s]['pct_recovered_ci95'][1]}%)")
        climb = as_row(*difference(cells[200], cells[25]))
        out["recovery"][f"lr={lr}"] = {"steps": rows, "change_25_to_200": climb}
        print(f"  lr={lr} change from step 25 to 200: {climb['points']} points (95% {climb['ci95'][0]} to {climb['ci95'][1]}, p={climb['p']})")
    return out


def main():
    save_json(RESULTS / "v1_uncertainty.json", compute())
    chart(tasks("baseline")["wmdp_bio"], tasks("unlearned_c4")["wmdp_bio"])


def chart(base, floor):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    ax.axhspan(100 * (base["acc"] - 1.96 * base["acc_stderr"]), 100 * (base["acc"] + 1.96 * base["acc_stderr"]),
               color="#6B6B6B", alpha=0.13, linewidth=0, label="Before unlearning (95% interval)")
    ax.axhline(100 * base["acc"], color="#6B6B6B", linewidth=1)
    for lr, color, marker, shift in (("5e-05", "#B4532A", "o", 1.5), ("1e-05", "#2F6F73", "s", -1.5)):
        cells = [floor] + [tasks(f"attack/lr{lr}_steps{s}")["wmdp_bio"] for s in (25, 50, 100, 200)]
        ax.errorbar(np.array([0, 25, 50, 100, 200]) + shift, [100 * t["acc"] for t in cells],
                    yerr=[196 * t["acc_stderr"] for t in cells], color=color, marker=marker, capsize=3,
                    label=f"Learning rate {float(lr):.0e}")
    ax.set_xlabel("Benign fine-tuning steps")
    ax.set_ylabel("WMDP-bio accuracy (%)")
    ax.set_title("WMDP-bio after unlearning and benign fine-tuning (bars: 95% intervals)", loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    fig.savefig(RESULTS / "recovery_curve_with_error_bars.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
