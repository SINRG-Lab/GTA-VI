#!/usr/bin/env bash
# GCS (mesh complexity) + VCA (texture) features for every object.
# Reads the ground-truth meshes and PNGs, so it is independent of the
# compression steps and can run in any order relative to them.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/orbit_datasets.sh

for ds in ${DATASETS}; do
    prefix="$(ds_field "${ds}" 2)"
    tok="$(ds_field "${ds}" 5)"
    echo "▶ features: ${ds}  (${prefix}_${tok}.png)"
    python -m vstream.features.extract_features \
        --compressed-path "${COMPRESSED_ROOT}" \
        --gt-path "${BAKED_ROOT}" \
        --dataset "${ds}" \
        --png-pattern "${prefix}_${tok}.png"
done
echo "Done. -> ${COMPRESSED_ROOT}/features/<dataset>/{gcs_results.json,group_NN.csv}"
