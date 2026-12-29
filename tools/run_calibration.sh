#!/usr/bin/env bash
# Calibrate the Clinical Boundary pilot items against a base model: are they the right
# difficulty, and can any of them be answered from the options alone?
#
# Like run_phase4.sh, this lives in the repository so the notebook never needs re-importing.
#
#   bash tools/run_calibration.sh /kaggle/working/boundary
set -euo pipefail

OUT="${1:?usage: run_calibration.sh OUT_DIR}"
MODEL="${BOUNDARY_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"

echo "model : $MODEL"
echo "out   : $OUT"
echo "code  : $(git rev-parse --short HEAD 2>/dev/null || echo 'not a checkout')"
echo

# Refuse to run on items that fail the lint, rather than calibrating a broken set.
python -m src.boundary.lint

mkdir -p "$OUT"
python -m src.boundary.calibrate --model "$MODEL" \
    --build-dir "$OUT/tasks" --out "$OUT/boundary_calibration.json"
