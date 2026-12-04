#!/usr/bin/env bash
# Encode every object's texture sequence to MP4, in 1-second groups.
#   bash scripts/compress_texture_all.sh
#   VS4D_DATASETS="mitch" VS4D_JOBS=12 bash scripts/compress_texture_all.sh
#
# VS4D_TEXTURE_CODEC=hevc|h264 selects the codec (default hevc).
#
# Write each codec to its OWN tree and point VS4D_COMPRESSED_ROOT at it. The
# quality and bitrate models are fitted per codec, because CRF is not a
# quality-matched scale across codecs: measured on dancer group 0, H.264 at the
# same CRF emits 0.83x (at 480 px) to 1.00x (at 1920 px) the bits of HEVC, so a
# scalar correction cannot stand in for a refit. Serving one codec's media
# against the other's models means the ladder optimises an R-D front that does
# not describe what it is sending.
#
#   VS4D_TEXTURE_CODEC=h264 \
#   VS4D_COMPRESSED_ROOT=datasets/compressed_h264 \
#   VS4D_DECODE_GROUPS=1 bash scripts/compress_texture_all.sh
#
# VS4D_DECODE_GROUPS limits the decode-back-to-PNG step, which only the R-D
# collection reads and which it reads for one frame per object. Decoding every
# group inflates the corpus about 2.7x for data nothing consumes.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/orbit_datasets.sh

for ds in ${DATASETS}; do
    dir="$(ds_field "${ds}" 1)"
    prefix="$(ds_field "${ds}" 2)"
    start="$(ds_field "${ds}" 3)"
    n="$(ds_field "${ds}" 4)"
    tok="$(ds_field "${ds}" 5)"
    # The PNGs carry the source prefix (basketball_player_*, UMA0_*), the outputs
    # carry the dataset name - these differ for basketball.
    echo "▶ texture: ${ds}  (${prefix}_${tok}.png from ${start}, ${n} frames)"
    python -m vstream.compression.compress_texture \
        --input-pattern "${BAKED_ROOT}/${dir}/${prefix}_${tok}.png" \
        --out-root "${COMPRESSED_ROOT}" \
        --dataset-name "${ds}" \
        --frames "${n}" \
        --start_idx "${start}" \
        --fps "${FPS}" \
        --codec "${VS4D_TEXTURE_CODEC:-hevc}" \
        $([ "${DO_DECODE}" = 1 ] || echo --no-decode) \
        ${VS4D_DECODE_GROUPS:+--decode-groups "${VS4D_DECODE_GROUPS}"} \
        ${VS4D_JOBS:+--jobs "${VS4D_JOBS}"}
done
echo "Done (${VS4D_TEXTURE_CODEC:-hevc}). -> ${COMPRESSED_ROOT}/texture/<dataset>/<dataset>_g<NNNN>/"
