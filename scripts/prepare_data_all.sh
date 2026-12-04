#!/usr/bin/env bash
# Build per-dataset training tables from the collected R-D jsons, then combine.
#
# Each dataset needs its own --start_idx (gcs/poc lookups are relative to it) and
# the VCA csv for the group its collected frame falls in - that pairing is the
# whole reason this wrapper exists.
#
#   bash scripts/prepare_data_all.sh
#   VS4D_DATASETS="basketball dancer" bash scripts/prepare_data_all.sh
#   VS4D_RD_KIND=rd_front bash scripts/prepare_data_all.sh   # Pareto only
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/orbit_datasets.sh

# rd_raw = every swept rep (what you train on). rd_front = Pareto subset only,
# which is a biased sample and is meant for evaluation, not fitting.
RD_KIND="${VS4D_RD_KIND:-rd_raw}"
OUT_ROOT="${VS4D_TRAIN_ROOT:-${COMPRESSED_ROOT}/train}"
mkdir -p "${OUT_ROOT}"

inputs=()
for ds in ${DATASETS}; do
    start="$(ds_field "${ds}" 3)"
    id_fmt="$(ds_id_fmt "${ds}")"
    frame_id="$(printf "${id_fmt}" "${start}")"

    rd_dir="${COMPRESSED_ROOT}/rd/${ds}/frame_${frame_id}/${RD_KIND}"
    if [ ! -d "${rd_dir}" ]; then
        echo "  skip ${ds}: no ${rd_dir}" >&2
        continue
    fi

    # Which 1-second group does this frame sit in? extract_features numbers its
    # VCA csvs from 0 within the sequence, same as compress_texture's groups.
    group=$(( (10#${frame_id} - start) / FPS ))
    vca="${COMPRESSED_ROOT}/features/${ds}/group_$(printf '%02d' "${group}").csv"
    gcs="${COMPRESSED_ROOT}/features/${ds}/gcs_results.json"
    for f in "${vca}" "${gcs}"; do
        [ -f "$f" ] || { echo "  skip ${ds}: missing $f" >&2; continue 2; }
    done

    out="${OUT_ROOT}/${ds}"
    mkdir -p "${out}"
    echo "▶ ${ds}  frame=${frame_id} start=${start} group=${group}"
    python -m vstream.features.prepare_data \
        --rd_dir "${rd_dir}" \
        --gcs_json "${gcs}" \
        --vca_csv "${vca}" \
        --out_quality_csv "${out}/quality_train.csv" \
        --out_bitrate_csv "${out}/bitrate_train.csv" \
        --start_idx "${start}" \
        --dataset "${ds}"
    inputs+=("${out}")
done

[ ${#inputs[@]} -gt 0 ] || { echo "no datasets prepared" >&2; exit 1; }

echo
echo "▶ combining ${#inputs[@]} dataset(s)"
python -m vstream.features.combine_csv \
    --inputs "${inputs[@]}" \
    --out_quality_csv "${OUT_ROOT}/quality_all.csv" \
    --out_bitrate_csv "${OUT_ROOT}/bitrate_all.csv"

echo
echo "Done. Train with:"
echo "  python -m vstream.models.train --quality_csv ${OUT_ROOT}/quality_all.csv \\"
echo "      --bitrate_csv ${OUT_ROOT}/bitrate_all.csv --out_dir <models-dir>"
