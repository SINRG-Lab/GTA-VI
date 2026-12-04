#!/usr/bin/env bash
# Draco-encode every object's mesh sequence.
#   bash scripts/compress_geometry_all.sh
#   VS4D_DATASETS="mitch" bash scripts/compress_geometry_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/orbit_datasets.sh

for ds in ${DATASETS}; do
    dir="$(ds_field "${ds}" 1)"
    n="$(ds_field "${ds}" 4)"
    echo "▶ geometry: ${ds}  (${BAKED_ROOT}/${dir}, ${n} meshes)"
    python -m vstream.compression.compress_geometry \
        --dataset-name "${ds}" \
        --input-meshes "${BAKED_ROOT}/${dir}" \
        --out-root "${COMPRESSED_ROOT}" \
        --n-meshes "${n}" \
        --fps "${FPS}" \
        ${DO_DECODE:+$([ "${DO_DECODE}" = 1 ] && echo --do-decode)}
done
echo "Done. -> ${COMPRESSED_ROOT}/geometry/<dataset>/<dataset>_<frame>/"
