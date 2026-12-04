#!/usr/bin/env bash
# Fit both predictors on the combined tables, then evaluate them.
#   bash scripts/train_all.sh
#   VS4D_MODELS_DIR=/tmp/models bash scripts/train_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/orbit_datasets.sh

TRAIN_ROOT="${VS4D_TRAIN_ROOT:-${COMPRESSED_ROOT}/train}"
MODELS_DIR="${VS4D_MODELS_DIR:-${VS4D_MODELS_ROOT:-${COMPRESSED_ROOT}/models}}"
EVAL_DIR="${VS4D_EVAL_DIR:-${MODELS_DIR}/eval}"

for f in quality_all.csv bitrate_all.csv; do
    [ -f "${TRAIN_ROOT}/${f}" ] || { echo "missing ${TRAIN_ROOT}/${f} - run scripts/prepare_data_all.sh first" >&2; exit 1; }
done

echo "▶ training -> ${MODELS_DIR}"
python -m vstream.models.train \
    --quality_csv "${TRAIN_ROOT}/quality_all.csv" \
    --bitrate_csv "${TRAIN_ROOT}/bitrate_all.csv" \
    --out_dir "${MODELS_DIR}"

echo
echo "▶ evaluating -> ${EVAL_DIR}"
python -m vstream.models.evaluate \
    --quality_csv "${TRAIN_ROOT}/quality_all.csv" \
    --bitrate_csv "${TRAIN_ROOT}/bitrate_all.csv" \
    --out_dir "${EVAL_DIR}"

echo
echo "Models:     ${MODELS_DIR}/{quality,bitrate}_model.joblib"
echo "Evaluation: ${EVAL_DIR}/evaluation.json + pred_vs_actual.png"
echo
echo "To serve them, point config.QUALITY_MODEL / BITRATE_MODEL at ${MODELS_DIR}"
