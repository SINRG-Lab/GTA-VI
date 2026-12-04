#!/usr/bin/env bash
# Use the GTAVI catalog, launch profile and MeshReduce packages for both processes.
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
mode=${1:-}
case "$mode" in
    server|play|study|replay-ladder) shift ;;
    *) echo "Usage: $0 server | play [pipeline] [options] | study [options] | replay-ladder BROADCAST_ID" >&2; exit 2 ;;
esac
export PYTHON_BIN="${PYTHON_BIN:-python}"
export VS4D_DATASETS_ROOT="${VS4D_DATASETS_ROOT:-$repo/datasets}"
export VS4D_COMPRESSED_ROOT="${VS4D_COMPRESSED_ROOT:-$VS4D_DATASETS_ROOT/compressed}"
export VS4D_BAKED_ROOT="${VS4D_BAKED_ROOT:-$VS4D_DATASETS_ROOT/baked}"
catalog="$VS4D_COMPRESSED_ROOT/object_catalog.json"
[[ -f "$catalog" ]] || catalog="$repo/vstream/gtavi_objects.json"
export VS4D_OBJECT_CATALOG="${VS4D_OBJECT_CATALOG:-$catalog}"
export VS4D_GTAVI_CORPUS=1
export VS4D_MEGAMANIFEST="${VS4D_MEGAMANIFEST:-$VS4D_COMPRESSED_ROOT/megamanifest.json}"
export VS4D_MODELS_ROOT="${VS4D_MODELS_ROOT:-$VS4D_COMPRESSED_ROOT/models}"
export VS4D_FILES_ROOT="${VS4D_FILES_ROOT:-$repo/results/meshreduce/gtavi60/runtime}"
export VS4D_QUEST_LAUNCH="${VS4D_QUEST_LAUNCH:-$repo/results/gtavi-quest/launch.json}"
# The runner switches pipeline, objects and bandwidth settings between trials.
unset VS4D_QUEST_PIPELINE VS4D_QUEST_SCENE_OBJECTS VS4D_FULL_BANDWIDTH_MODE VS4D_GROUND_TRUTH_BANDWIDTH_MODE
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
if [[ "$mode" == server ]]; then
    mkdir -p "$(dirname -- "$VS4D_QUEST_LAUNCH")"
    if [[ ! -f "$VS4D_QUEST_LAUNCH" ]]; then
        profile="$VS4D_COMPRESSED_ROOT/quest-launch.json"
        [[ -f "$profile" ]] || profile="$repo/system/Server/quest-launch.json"
        cp "$profile" "$VS4D_QUEST_LAUNCH"
    fi
    exec node system/Server/server.js
fi
if [[ "$mode" == replay-ladder ]]; then
    exec "$PYTHON_BIN" -m scripts.gtavi_ladder_replay "$@"
fi
if [[ "$mode" == play ]]; then
    exec "$PYTHON_BIN" -m scripts.gtavi_play "$@"
fi
exec "$PYTHON_BIN" scripts/user_study.py --gtavi --offline-benchmark \
    --conditions mesh meshreduce livo vivo nava vega nevo \
    --study-root "$repo/results/gtavi-quest/trials" --node-url "http://127.0.0.1:${PORT:-3000}" "$@"
