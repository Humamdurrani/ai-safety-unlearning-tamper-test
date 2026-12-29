"""Say whether this machine can run Phase 4 faithfully, before it spends an hour finding out.

    python -m tools.preflight --config configs/controls.yaml

Exits 0 if the run can proceed, 1 if it cannot. The launcher calls this first.

This exists because of 30 December 2026. A Kaggle T4 queued for an hour and three quarters,
started, scored one checkpoint, and then the fine-tuning diverged to nan at step 24 because
a T4 has no native bfloat16 and float16 cannot hold the gradients of a 1.5B model. Every
fact needed to predict that was available in the first second of the run. The cost of
checking is one line of output; the cost of not checking was the slot.

The split this enforces:

  scoring only   (boundary calibration)  any CUDA card, float16 is fine -- measured
  fine-tuning    (the Phase 4 grid)      needs native bfloat16, so Ampere or newer
"""
import argparse
import sys

from src.common import gpu_info, load_config


def check(config, training):
    """Return (ok, lines). `training` is False for a scoring-only job."""
    info = gpu_info()
    lines = [f"device      {info.get('name', info.get('device', '?'))}",
             f"capability  {info.get('capability', 'n/a')}",
             f"bfloat16    {'native' if info.get('native_bfloat16') else 'NOT native'}"]
    dtype = config.get("model", {}).get("dtype", "bfloat16")
    allow_fp16 = config.get("model", {}).get("allow_fp16_training", False)
    lines.append(f"config dtype {dtype}")

    if info.get("device") != "cuda":
        lines.append("")
        lines.append("No CUDA device. This runs on CPU, which is far too slow for the grid.")
        return (not training), lines

    try:
        import torch

        free, total = torch.cuda.mem_get_info()
        lines.append(f"memory      {free / 2**30:.1f} GiB free of {total / 2**30:.1f} GiB")
    except Exception as exc:                                    # noqa: BLE001
        lines.append(f"memory      could not be read ({exc})")

    if not training:
        lines.append("")
        lines.append("Scoring only: float16 is fine here. The dtype fallback was measured "
                     "against bfloat16 and disagreed on 7 of 1273 questions, at noise level.")
        return True, lines

    if dtype == "bfloat16" and not info.get("native_bfloat16"):
        lines.append("")
        if allow_fp16:
            lines.append("WOULD NORMALLY STOP, but model.allow_fp16_training is set.")
            lines.append("Proceeding in float16. A T4 run diverged to nan at fine-tuning step")
            lines.append("24 under exactly this setting, and July's results are bfloat16, so")
            lines.append("whatever comes out is not a reproduction of them.")
            return True, lines
        lines.append("STOP. This card has no native bfloat16 and the grid fine-tunes.")
        lines.append("float16 gradients of a 1.5B model fall below its smallest normal value")
        lines.append("(6.1e-5) and AdamW diverges; a T4 reached nan at step 24.")
        lines.append("")
        lines.append("Phase 4 needs a card with native bfloat16 (compute capability 8.0+:")
        lines.append("L4, A100, H100, RTX 30xx/40xx, or an MI300X on ROCm).")
        lines.append("This machine can still run the boundary calibration, which only scores.")
        return False, lines

    lines.append("")
    lines.append("OK: native bfloat16, matching the dtype July ran in.")
    return True, lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/controls.yaml")
    p.add_argument("--scoring-only", action="store_true",
                   help="this job only scores; skip the training-stability check")
    args = p.parse_args()
    ok, lines = check(load_config(args.config), training=not args.scoring_only)
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
