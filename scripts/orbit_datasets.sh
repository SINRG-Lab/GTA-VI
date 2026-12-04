#!/usr/bin/env bash
# Shared ORBIT dataset table. Sourced by the compress_*/extract_*/collect_* runners
# so the per-dataset quirks (file prefix, start frame) live in exactly one place.
#
# Override anything from the environment, e.g.
#   VS4D_DATASETS="mitch thomas" bash scripts/compress_texture_all.sh

DATASETS_ROOT="${VS4D_DATASETS_ROOT:-$PWD/datasets}"
BAKED_ROOT="${VS4D_BAKED_ROOT:-$DATASETS_ROOT/baked}"
COMPRESSED_ROOT="${VS4D_COMPRESSED_ROOT:-$DATASETS_ROOT/compressed}"

DATASETS="${VS4D_DATASETS:-basketball dancer mitch thomas UMA0 UMA1 UMA2 UMA3 UMA4}"

# dataset -> "<gt_subdir> <file_prefix> <start_idx> <frames> <frame_token>"
#
# frame_token is the printf form of the frame field as it appears in the source
# filenames. The UMA sets use a bare 6-digit counter (UMA0_000900.obj) while the
# others use fr + 4 digits (dancer_fr0001.obj), and each UMA starts elsewhere.
# Prepared GTA-VI catalogs supply the same per-object values to the encoders
# and the ladder. Read once, including the offstage objects and their frame IDs.
if [[ -n ${VS4D_OBJECT_CATALOG:-} ]]; then
    catalog_rows=$(python - <<'CATALOG'
from vstream.config import OBJECTS
for obj in OBJECTS:
    print(obj.name, obj.mesh_dir or obj.name, obj.prefix, obj.start_frame, obj.n_frames, obj.frame_token)
CATALOG
    ) || return 1
    DATASETS="${VS4D_DATASETS:-$(awk '{print $1}' <<< "$catalog_rows")}"
fi
ds_spec() {
    if [[ -n ${VS4D_OBJECT_CATALOG:-} ]]; then
        awk -v name="$1" '$1 == name {print $2, $3, $4, $5, $6}' <<< "$catalog_rows"
        return
    fi
    case "$1" in
        basketball) echo "basketball basketball_player    1 300 fr%04d" ;;
        dancer)     echo "dancer     dancer               1 300 fr%04d" ;;
        mitch)      echo "mitch      mitch                1 300 fr%04d" ;;
        thomas)     echo "thomas     thomas             618 300 fr%04d" ;;
        UMA0)       echo "UMA0       UMA0               900 600 %06d"   ;;
        UMA1)       echo "UMA1       UMA1              1800 600 %06d"   ;;
        UMA2)       echo "UMA2       UMA2              3900 600 %06d"   ;;
        UMA3)       echo "UMA3       UMA3              4900 600 %06d"   ;;
        UMA4)       echo "UMA4       UMA4               900 600 %06d"   ;;
        # Streaming-only audience copies: baked from the same thomas capture into
        # 10 scene positions, 60 frames (2 s) each. Not in DATASETS - they exist
        # to load the streaming system, not to train the predictor, so they are
        # never fed to extract_features or collect_data.
        thomas_0[1-9]|thomas_10)
                    echo "$1       thomas             620  60 fr%04d" ;;
        *)          echo "" ;;
    esac
}

ds_field() {  # ds_field <dataset> <1=dir|2=prefix|3=start|4=frames|5=frame_token>
    local spec; spec="$(ds_spec "$1")"
    [ -z "${spec}" ] && { echo "unknown dataset: $1" >&2; return 1; }
    echo "${spec}" | awk -v n="$2" '{print $n}'
}

# "fr" for dancer_fr0001, "" for UMA0_000900 -- everything before the % .
ds_infix() { local t; t="$(ds_field "$1" 5)"; echo "${t%%\%*}"; }
# "%04d" / "%06d" -- the frame token with the infix stripped.
ds_id_fmt() { local t; t="$(ds_field "$1" 5)"; echo "%${t#*%}"; }

# Subsampled R-D grid for viewpoint collection. The full grid is
# 7 res x 17 crf x 12 qp = 1428 reps/view (~0.195 s/rep at 1080x1920);
# this is 7 x 6 x 6 = 252, roughly 5.7x cheaper.
RD_RESOLUTIONS="${VS4D_RESOLUTIONS:-240,360,480,720,960,1440,1920}"
RD_CRFS="${VS4D_CRFS:-20,24,27,30,33,36}"
RD_QPS="${VS4D_QPS:-5,7,9,11,13,15}"

FPS="${VS4D_FPS:-30}"

# The 10 audience copies, for the streaming scale test.
STREAM_DATASETS="thomas_01 thomas_02 thomas_03 thomas_04 thomas_05 thomas_06 thomas_07 thomas_08 thomas_09 thomas_10"

# Decoded PNGs/OBJs are only needed by the R-D collection path (viewpoint_psnr_data),
# and they cost ~50x the encoded bytes - they filled the drive once already.
# Off by default; set VS4D_DO_DECODE=1 when building a corpus for training.
DO_DECODE="${VS4D_DO_DECODE:-0}"
