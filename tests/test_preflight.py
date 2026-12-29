"""The preflight must stop a T4 before the grid, and never stop a scoring-only job.

This is the check that would have saved an hour-and-three-quarter queue slot on
30 December 2026, so its two decisive cases are pinned here.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tools.preflight as pre

T4 = {"device": "cuda", "name": "Tesla T4", "capability": "7.5", "native_bfloat16": False}
A100 = {"device": "cuda", "name": "A100-SXM4", "capability": "8.0", "native_bfloat16": True}
CPU = {"device": "cpu"}
BF16 = {"model": {"dtype": "bfloat16"}}
BF16_FORCED = {"model": {"dtype": "bfloat16", "allow_fp16_training": True}}


def run(info, config, training):
    real = pre.gpu_info
    pre.gpu_info = lambda: info
    try:
        return pre.check(config, training=training)
    finally:
        pre.gpu_info = real


def test_t4_is_stopped_before_the_grid():
    ok, lines = run(T4, BF16, training=True)
    text = "\n".join(lines)
    assert not ok, "a T4 must not be allowed to fine-tune: it diverges"
    assert "STOP" in text and "8.0+" in text, text
    print("[OK] T4 + training -> stopped, with the card requirement named")


def test_t4_is_fine_for_scoring():
    ok, lines = run(T4, BF16, training=False)
    assert ok, "scoring on a T4 is measured-safe and must not be blocked"
    assert "Scoring only" in "\n".join(lines)
    print("[OK] T4 + scoring only -> allowed")


def test_ampere_passes():
    ok, lines = run(A100, BF16, training=True)
    assert ok and "native bfloat16" in "\n".join(lines)
    print("[OK] A100 + training -> allowed")


def test_the_override_is_allowed_but_says_what_it_costs():
    ok, lines = run(T4, BF16_FORCED, training=True)
    text = "\n".join(lines)
    assert ok, "an explicit override must be honoured"
    assert "not a reproduction" in text, "the override must say what it costs"
    print("[OK] explicit float16 override -> allowed, and records that it is not a reproduction")


def test_cpu_cannot_run_the_grid():
    assert not run(CPU, BF16, training=True)[0]
    assert run(CPU, BF16, training=False)[0], "scoring on CPU is slow, not wrong"
    print("[OK] CPU -> no grid, scoring not blocked")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("\nALL PREFLIGHT TESTS PASSED")
