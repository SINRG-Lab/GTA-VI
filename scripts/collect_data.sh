#!/usr/bin/env bash
# Viewpoint-aware R-D collection for ONE dataset.
#
# Viewpoints are generated automatically by viewpoint_psnr_data (orbiting the
# object over a range of distances and off-axis framings), so there is no
# per-view loop and nothing to pick by hand.
#
#   bash scripts/collect_data.sh basketball
#   VS4D_NUM_VIEWS=48 bash scripts/collect_data.sh mitch
#   VS4D_FRAMES="0001 0031" bash scripts/collect_data.sh mitch   # more frames
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/orbit_datasets.sh

DATASET="${1:-${VS4D_DATASET:-basketball}}"
GT_DIR="$(ds_field "${DATASET}" 1)"
GT_PREFIX="$(ds_field "${DATASET}" 2)"
START_IDX="$(ds_field "${DATASET}" 3)"
GT_INFIX="$(ds_infix "${DATASET}")"
ID_FMT="$(ds_id_fmt "${DATASET}")"

# One frame by default: the sweep is per-frame and the R-D surface barely moves
# between adjacent frames, so views buy more than frames do. The id must be
# padded the way compress_geometry named its output dirs (4 vs 6 digits).
FRAMES="${VS4D_FRAMES:-$(printf "${ID_FMT}" "${START_IDX}")}"

NUM_VIEWS="${VS4D_NUM_VIEWS:-24}"
WIDTH="${VS4D_WIDTH:-1080}"
HEIGHT="${VS4D_HEIGHT:-1920}"
SEED="${VS4D_SEED:-0}"
MAX_OFFSET="${VS4D_MAX_OFFSET:-2.0}"   # see viewpoint_psnr_data --help for the measured table
OUT_ROOT="${VS4D_OUT_ROOT:-${COMPRESSED_ROOT}/rd/${DATASET}}"
mkdir -p "${OUT_ROOT}"

echo "dataset=${DATASET} gt=${BAKED_ROOT}/${GT_DIR} prefix=${GT_PREFIX} start=${START_IDX}"
echo "frames='${FRAMES}' views/frame=${NUM_VIEWS}"
echo "grid: res=${RD_RESOLUTIONS} crf=${RD_CRFS} qp=${RD_QPS}"
echo "out:  ${OUT_ROOT}"

for FRAME_ID in ${FRAMES}; do
    echo "▶ ${DATASET} frame ${FRAME_ID}"
    python -m vstream.features.viewpoint_psnr_data \
        --compressed-path "${COMPRESSED_ROOT}" \
        --gt-path "${BAKED_ROOT}/${GT_DIR}" \
        --dataset "${DATASET}" \
        --gt-prefix "${GT_PREFIX}" \
        --gt-frame-infix "${GT_INFIX}" \
        --out-dir "${OUT_ROOT}/frame_${FRAME_ID}" \
        --frame-id "${FRAME_ID}" \
        --start-idx "${START_IDX}" \
        --fps "${FPS}" \
        --num-views "${NUM_VIEWS}" \
        --resolutions "${RD_RESOLUTIONS}" \
        --crfs "${RD_CRFS}" \
        --qps "${RD_QPS}" \
        --width "${WIDTH}" \
        --height "${HEIGHT}" \
        --seed "${SEED}" \
        --max-offset "${MAX_OFFSET}"
done

echo "Done. Training points under ${OUT_ROOT}/frame_*/rd_raw"
