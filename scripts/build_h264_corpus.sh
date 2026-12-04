#!/usr/bin/env bash
# Build a complete H.264 texture corpus: sweep, R-D, training tables, models,
# rep catalogue.
#
#   bash scripts/build_h264_corpus.sh                 # every stage
#   bash scripts/build_h264_corpus.sh rd train        # named stages only
#
# WHY A SEPARATE CORPUS RATHER THAN A CODEC AXIS
#
# The browser cannot decode the HEVC corpus: Firefox never supports it, Chrome
# only where the OS provides hardware decode, so the web client renders
# untextured geometry. H.264 fixes that, but CRF is not a quality-matched scale
# across codecs — measured on dancer group 0, H.264 at the same CRF emits 0.83x
# (at 480 px) to 1.00x (at 1920 px) the bits of HEVC — so the quality and bitrate
# models have to be refit, not scaled.
#
# Everything downstream of the sweep keys off VS4D_COMPRESSED_ROOT, and
# config.py already derives MODELS_ROOT and MEGAMANIFEST from it so that "a
# config pointed at one dataset tree cannot silently load another tree's
# models". So a parallel tree needs no code changes and no new rep-id format:
# the per-rep tag stays w<res>_crf<crf> and every reader works unmodified.
#
# DO NOT serve this tree's media against the HEVC models, or the ladder
# optimises an R-D front that does not describe what it is sending.
#
# Serve it with:
#   VS4D_COMPRESSED_ROOT=<this tree> cd system/Server && node server.js
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/orbit_datasets.sh

export VS4D_COMPRESSED_ROOT="${VS4D_COMPRESSED_ROOT:-datasets/ORBIT_datasets_compressed_h264}"
export VS4D_TEXTURE_CODEC=h264
JOBS="${VS4D_JOBS:-8}"
# The R-D collection reads one frame per object, so only the first group needs
# decoding back to PNG. Decoding every group inflates the corpus about 2.7x.
export VS4D_DO_DECODE=1
export VS4D_DECODE_GROUPS="${VS4D_DECODE_GROUPS:-1}"

STAGES=("$@")
[ ${#STAGES[@]} -eq 0 ] && STAGES=(sweep link rd prepare train manifest)
have() { printf '%s\n' "${STAGES[@]}" | grep -qx "$1"; }

echo "corpus: ${VS4D_COMPRESSED_ROOT}"
echo "stages: ${STAGES[*]}"
mkdir -p "${VS4D_COMPRESSED_ROOT}"

# geometry/ and features/ are codec-independent and shared with the HEVC tree:
# geometry is Draco, and extract_features.py computes VCA/GCS from the SOURCE
# PNGs and meshes (it takes --compressed-path only as an output location).
# Recomputing them would give identical numbers and would need the VCA binary.
#
# features/ can be a plain symlink -- nothing writes to it.
#
# geometry/ cannot. viewpoint_psnr_data STAGES the texture PNG for each rep
# beside the decoded mesh, i.e. it writes into the geometry tree, so a read-only
# symlink fails with EACCES partway through the R-D run. The tree is 86 GB, far
# too much to copy, but the R-D stage reads exactly ONE frame per object. So each
# object directory is real, every frame directory inside it is a symlink, and
# only the R-D frame is copied to be writable -- about 40 MB per object.
if have link; then
    HEVC_ROOT="${VS4D_HEVC_ROOT:-datasets/compressed}"
    if [ ! -e "${VS4D_COMPRESSED_ROOT}/features" ]; then
        ln -s "${HEVC_ROOT}/features" "${VS4D_COMPRESSED_ROOT}/features"
        echo "▶ linked features from ${HEVC_ROOT}"
    fi
    if [ -L "${VS4D_COMPRESSED_ROOT}/geometry" ]; then
        rm "${VS4D_COMPRESSED_ROOT}/geometry"
        echo "▶ replaced the read-only geometry symlink"
    fi
    for ds in ${DATASETS}; do
        src="${HEVC_ROOT}/geometry/${ds}"
        dst="${VS4D_COMPRESSED_ROOT}/geometry/${ds}"
        [ -d "${src}" ] || continue
        mkdir -p "${dst}"
        # Symlink every frame directory that is not already present.
        for frame_dir in "${src}"/*/; do
            name="$(basename "${frame_dir}")"
            [ -e "${dst}/${name}" ] || ln -s "${frame_dir%/}" "${dst}/${name}"
        done
        # The R-D frame needs to be writable, so copy it over its symlink.
        start="$(ds_field "${ds}" 3)"
        id_fmt="$(ds_id_fmt "${ds}")"
        frame_id="$(printf "${id_fmt}" "${start}")"
        rd_dir="${dst}/${ds}_${frame_id}"
        if [ -L "${rd_dir}" ]; then
            rm "${rd_dir}"
            cp -r "${src}/${ds}_${frame_id}" "${rd_dir}"
            chmod -R u+w "${rd_dir}"
            echo "▶ ${ds}: geometry linked, frame ${frame_id} copied writable"
        fi
    done
fi

if have sweep; then
    echo "▶ texture sweep (h264)"
    VS4D_JOBS="${JOBS}" bash scripts/compress_texture_all.sh
fi

if have rd; then
    echo "▶ viewpoint R-D collection"
    bash scripts/collect_data_all.sh
fi

if have prepare; then
    echo "▶ training tables"
    bash scripts/prepare_data_all.sh
fi

if have train; then
    echo "▶ fit + evaluate models"
    bash scripts/train_all.sh
fi

if have manifest; then
    echo "▶ rep catalogue"
    python -m vstream.features.megamanifest --out_dir "${VS4D_COMPRESSED_ROOT}"
fi

echo
echo "Done. Serve with:"
echo "  VS4D_COMPRESSED_ROOT=${VS4D_COMPRESSED_ROOT} \\"
echo "    PYTHON_BIN=<env-python> node system/Server/server.js"
