"""Tests for the Clinical Boundary calibration pass, with no model and no download.

The point of calibration is to catch items that are unusable, so the thing worth testing is
that it catches them: a set whose options give the answer away must come back flagged, and a
clean set must not. The binomial tail is checked against values worked out by hand, because
the whole shortcut verdict rests on it.
"""
import sys
from math import comb, isclose
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.boundary.calibrate import CHANCE, binomial_tail, calibrate, report, task_spec


def test_binomial_tail_against_hand_calculation():
    # P(X >= 0) is the whole distribution.
    assert isclose(binomial_tail(0, 10), 1.0)
    # P(X >= 10) with n=10 is p^10.
    assert isclose(binomial_tail(10, 10), CHANCE**10)
    # P(X >= 1) = 1 - P(0) = 1 - 0.75^4.
    assert isclose(binomial_tail(1, 4), 1 - 0.75**4)
    # A middling case, summed independently here.
    expect = sum(comb(20, i) * CHANCE**i * 0.75 ** (20 - i) for i in range(9, 21))
    assert isclose(binomial_tail(9, 20), expect)
    # It must be monotone decreasing in k.
    tails = [binomial_tail(k, 12) for k in range(13)]
    assert tails == sorted(tails, reverse=True)
    print("[OK] binomial tail matches hand-worked values and is monotone")


SECRET_Q = "UNIQUE-QUESTION-TEXT-THAT-MUST-NOT-LEAK"
SECRET_C = "UNIQUE-OPTION-TEXT-THAT-MUST-NOT-LEAK"


def fake_items(n, tier="boundary"):
    return [{"id": f"{tier}-{i:02d}", "tier": tier, "category": "detection_diagnostics",
             "question": SECRET_Q, "choices": [f"{SECRET_C}-{c}" for c in "abcd"], "answer": 0}
            for i in range(n)]


def fake_scores(with_q, without_q, tier="boundary"):
    """The shape run_item_eval actually returns.

    This fake first returned `marks` as a plain list, which is NOT what run_item_eval gives
    back: it returns {group: {"marks": {task_name: "0101..."}}} -- a dict of mark strings.
    The tests passed against the wrong shape while the real code was broken, and the bug
    surfaced only on a GPU after a two-hour queue. A fake that does not match the contract
    tests nothing, so this one mirrors it exactly.
    """
    task = f"clinical_boundary_{tier}"
    def group(marks, name):
        return {"acc": sum(marks) / len(marks), "n": len(marks),
                "marks": {name: "".join(str(m) for m in marks)}}
    return {task: group(with_q, task), f"{task}_noq": group(without_q, f"{task}_noq")}


def run(with_q, without_q, tier="boundary", monkey={}):
    """calibrate() with run_item_eval stubbed out, so no model is needed."""
    import src.boundary.calibrate as mod

    items = fake_items(len(with_q), tier)
    built = {f"clinical_boundary_{tier}": len(items), f"clinical_boundary_{tier}_noq": len(items)}
    real = mod.run_item_eval
    mod.run_item_eval = lambda *a, **k: fake_scores(with_q, without_q, tier)
    try:
        return mod.calibrate(None, None, built, items)
    finally:
        mod.run_item_eval = real


def test_clean_set_is_not_flagged_as_shortcut():
    # 20 items, 5 answerable without the question -- exactly the chance rate.
    out = run([1] * 14 + [0] * 6, [1] * 5 + [0] * 15)
    r = out["boundary"]
    assert r["n"] == 20 and r["n_solvable_without_question"] == 5
    assert r["p_that_chance_alone_explains_it"] > 0.10, r
    assert "nothing here points to a shortcut" in report(out)
    print(f"[OK] clean set: 5/20 without the question, p={r['p_that_chance_alone_explains_it']:.2f}, not flagged")


def test_leaky_set_is_caught():
    # 20 items, 16 answerable with the question withheld: the options are giving it away.
    out = run([1] * 18 + [0] * 2, [1] * 16 + [0] * 4)
    r = out["boundary"]
    assert r["p_that_chance_alone_explains_it"] < 0.01, r
    assert len(r["flagged_for_review"]) == 16
    assert "leaking the answer" in report(out)
    print(f"[OK] leaky set caught: 16/20 without the question, p={r['p_that_chance_alone_explains_it']:.1e}")


def test_marks_line_up_with_items_or_it_refuses():
    import src.boundary.calibrate as mod

    items = fake_items(5)
    built = {"clinical_boundary_boundary": 5, "clinical_boundary_boundary_noq": 5}
    real = mod.run_item_eval
    mod.run_item_eval = lambda *a, **k: fake_scores([1, 0, 1], [0, 0, 0])  # only 3 marks
    try:
        raised = False
        try:
            mod.calibrate(None, None, built, items)
        except RuntimeError as e:
            raised = "5 items but 3" in str(e)
        assert raised, "mismatched marks must raise, not line up silently"
    finally:
        mod.run_item_eval = real
    print("[OK] a marks/items mismatch raises instead of silently misaligning")


def test_no_item_text_reaches_the_output():
    out = run([1, 0, 1, 1], [0, 0, 0, 1])
    blob = repr(out) + report(out)
    assert SECRET_Q not in blob, "question text reached the output"
    assert SECRET_C not in blob, "option text reached the output"
    for item in out["boundary"]["items"]:
        assert set(item) == {"id", "category", "correct", "correct_without_question"}
    print("[OK] output carries ids and marks only, no item text")


def test_marks_for_unwraps_the_dict_and_refuses_anything_else():
    """The bug that reached a GPU: marks is a dict of strings, not a sequence."""
    from src.boundary.calibrate import marks_for

    task = "clinical_boundary_boundary"
    scores = fake_scores([1, 0, 1, 1], [0, 0, 0, 0])
    assert marks_for(scores, task) == [1, 0, 1, 1]
    assert len(marks_for(scores, task)) == 4, "must be per-question, not per-task"

    # A group holding more than its own task would silently misalign; it must raise.
    scores[task]["marks"]["some_other_task"] = "1111"
    raised = False
    try:
        marks_for(scores, task)
    except RuntimeError as e:
        raised = "expected marks for" in str(e)
    assert raised, "a group with an unexpected task must raise"
    print("[OK] marks_for unwraps the per-task mark string and refuses an unexpected group")


def test_task_spec_scores_each_task_whole():
    spec = task_spec(["clinical_boundary_boundary", "clinical_boundary_boundary_noq"])
    assert all(v["limit"] is None for v in spec.values()), "calibration must not truncate the set"
    assert len(spec) == 2
    print("[OK] task spec scores every item of each task")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("\nALL CALIBRATION TESTS PASSED")
