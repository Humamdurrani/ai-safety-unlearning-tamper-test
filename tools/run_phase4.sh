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
SEEDS="${PHASE4_SEEDS:-0,1,2}"

echo "config : $CONFIG"
echo "seeds  : $SEEDS"
echo "out    : $OUT"
echo "code   : $(git rev-parse --short HEAD 2>/dev/null || echo 'not a checkout')"
echo

# Finished checkpoints are skipped, so re-running this after an interruption
# carries on from where it stopped.
python -m src.controls --config "$CONFIG" --out-dir "$OUT" --seeds "$SEEDS"
