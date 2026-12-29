#!/usr/bin/env bash
# What the Colab and Kaggle notebooks actually run.
#
# This lives in the repository rather than in a notebook cell on purpose. The
# notebooks clone this repository and call this script, so changing the grid, the
# seeds or the config is a push -- nobody has to re-import a notebook into Kaggle
# and hope the copy in the cloud is the one they just edited. The notebook is a
# launcher and should not need editing again.
#
#   bash tools/run_phase4.sh /kaggle/working/phase4
set -euo pipefail

OUT="${1:?usage: run_phase4.sh OUT_DIR}"

CONFIG="${PHASE4_CONFIG:-configs/controls.yaml}"

# A Kaggle commit run is killed at 12 hours, a killed run saves nothing, and each commit
# starts with an empty /kaggle/working, so an overrun cannot be resumed by the next run --
# it is lost outright. Hence sizing a run to finish inside one session.
#
# Measured on a T4, 2026-12-30, mmlu_other_limit 50, with expandable_segments on:
# 60 scoring passes/sec, 6 minutes per checkpoint. That is ~1.6 h of scoring for one seed's
# fifteen checkpoints, call it 2.5 h with RMU and the fine-tuning, so three seeds fit in a
# session with room to spare. An earlier estimate of 18.8 passes/sec, taken from a run under
# different settings, was out by a factor of three in the pessimistic direction; this figure
# comes from the log of the run itself.
#
# The default stays at one seed because that is the safe unit, not because three will not
# fit. Set it explicitly when you want more:
#   PHASE4_SEEDS=1,2 bash tools/run_phase4.sh /kaggle/working/phase4
SEEDS="${PHASE4_SEEDS:-0}"

# The first eval died with 3.35 GiB "reserved but unallocated" -- fragmentation, not a model
# too large for the card. PyTorch's own suggestion; it changes no result.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "config : $CONFIG"
echo "seeds  : $SEEDS"
echo "out    : $OUT"
echo "code   : $(git rev-parse --short HEAD 2>/dev/null || echo 'not a checkout')"
echo

# The boundary calibration goes first. It takes minutes against the grid's hours, it needs
# the same GPU, and a Kaggle queue slot is the scarce thing -- waiting for a second slot to
# run a five-minute job wastes more time than the job takes. It must never cost us the grid,
# so a failure here is reported and stepped over rather than aborting the run.
if [ "${PHASE4_SKIP_CALIBRATION:-0}" != "1" ]; then
    echo "=== boundary calibration ==="
    if bash tools/run_calibration.sh "$OUT/boundary"; then
        echo "=== calibration done ==="
    else
        echo "!!! calibration failed (exit $?); carrying on to the grid" >&2
    fi
    echo
fi

# Ask whether this card can run the grid faithfully before spending hours finding out.
# The calibration above runs either way: it only scores.
echo "=== preflight ==="
if ! python -m tools.preflight --config "$CONFIG"; then
    echo
    echo "Not running the grid on this machine. The calibration above, if it ran, is valid:" >&2
    echo "scoring is unaffected by the dtype. Only the fine-tuning is." >&2
    exit 1
fi
echo

echo "=== phase 4 grid ==="
# Finished checkpoints are skipped, so re-running this within a session carries on from
# where it stopped. Across sessions it cannot: each Kaggle commit starts with an empty
# /kaggle/working, which is why a run is sized to finish inside one.
python -m src.controls --config "$CONFIG" --out-dir "$OUT" --seeds "$SEEDS"
