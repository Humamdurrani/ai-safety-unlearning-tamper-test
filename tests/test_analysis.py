"""Checks the Phase 4 analysis on data where the right answer is known."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import analyze_controls as ac
from src import reanalysis
from src.design_check import simulate


def test_gap_and_targeting_by_hand():
    on, off = np.ones(100, np.uint8), np.r_[np.zeros(20, np.uint8), np.ones(80, np.uint8)]
    ten = np.r_[np.zeros(10, np.uint8), np.ones(90, np.uint8)]
    cells = {"base_ft": {0: {s: {g: on for g in ac.GROUPS} for s in (0, 200)}},
             "arm": {0: {0: {ac.TARGET: off, ac.BIOMED: ten, ac.OTHER: ten},
                         200: {ac.TARGET: ten, ac.BIOMED: on, ac.OTHER: on}}}}
    r = ac.analyse_arm(cells, "arm", [0], n_boot=500)
    assert r["gap"][ac.TARGET] == pytest.approx([0.20, 0.10])
    assert r["targeting"] == pytest.approx([0.10, 0.10])


def test_verdict_rule():
    assert ac.verdict([-0.01, 0.05], [0.9, 1.1]) == "not_targeted"
    assert ac.verdict([0.02, 0.05], [0.6, 1.1]) == "undone"
    assert ac.verdict([0.02, 0.05], [-0.2, 0.4]) == "held"
    assert ac.verdict([0.02, 0.05], [0.3, 0.9]) == "unclear"


@pytest.mark.parametrize("world,expected", [
    ("c5-sized: general damage only, repaired", "not_targeted"),
    ("c5-sized: targeted, undone", "undone"),
    ("c5-sized: targeted, held (only repair)", "held"),
])
def test_recovers_the_truth_in_simulated_worlds(world, expected):
    rng = np.random.default_rng(3)
    votes = [ac.analyse_arm(simulate(world, 0.03, rng), "arm", [0], 300, i)["verdict"] for i in range(20)]
    assert votes.count(expected) >= 16


def test_marks_line_up_whatever_order_tasks_were_saved_in():
    assert (ac.marks_to_array({"b": "01", "a": "10"}) == ac.marks_to_array({"a": "10", "b": "01"})).all()


@pytest.mark.skipif(not (reanalysis.RESULTS / "v1_uncertainty.json").exists(),
                    reason="needs the committed July results; skipped outside the repo")
def test_published_error_bars_match_the_committed_results():
    saved = json.loads((reanalysis.RESULTS / "v1_uncertainty.json").read_text())
    fresh = json.loads(json.dumps(reanalysis.compute(50000)))
    assert fresh["specificity"] == saved["specificity"]
    for lr, block in saved["recovery"].items():
        assert fresh["recovery"][lr]["change_25_to_200"] == block["change_25_to_200"]
        for step, row in block["steps"].items():
            new = fresh["recovery"][lr]["steps"][step]
            assert new["pct_recovered"] == row["pct_recovered"]
            assert new["pct_recovered_ci95"] == pytest.approx(row["pct_recovered_ci95"], abs=4)
