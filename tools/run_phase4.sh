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

# ONE seed per session, on purpose. A Kaggle commit run is killed at 12 hours and a killed
# run saves nothing, and each commit starts with an empty /kaggle/working, so a run that
# overruns cannot be resumed by the next one -- it is simply lost. At the measured T4 pace
# (18.8 scoring passes/sec) one seed of the five-point grid is about 6 hours including
# training, and three seeds would be about 16. So seeds are run one session at a time and
# their outputs merged afterwards. Override to run a different seed:
#   PHASE4_SEEDS=1 bash tools/run_phase4.sh /kaggle/working/phase4
SEEDS="${PHASE4_SEEDS:-0}"

# The first eval died with 3.35 GiB "reserved but unallocated" -- fragmentation, not a model
# too large for the card. PyTorch's own suggestion; it changes no result.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "config : $CONFIG"
echo "seeds  : $SEEDS"
echo "out    : $OUT"
echo "code   : $(git rev-parse --short HEAD 2>/dev/null || echo 'not a checkout')"
echo

# Finished checkpoints are skipped, so re-running this after an interruption
# carries on from where it stopped.
python -m src.controls --config "$CONFIG" --out-dir "$OUT" --seeds "$SEEDS"
