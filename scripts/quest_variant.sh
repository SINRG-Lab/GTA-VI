#!/usr/bin/env bash
# Selects the texture-decode variant the next Quest run will use.
#
# quest-client.json is a Unity Resource baked into the APK, so changing a decode
# setting there costs a rebuild and a redeploy - and the headset is not the
# machine anyone is sitting at. Instead the client fetches /api/decode-tuning
# when a run starts, which the server answers from the file this script writes.
#
# The server re-reads the file per request and the client re-fetches per run, so
# the loop is: run this, then press A in the headset. No server restart, no app
# restart, no rebuild.
#
# Usage:
#   scripts/quest_variant.sh              # list variants, show what is selected
#   scripts/quest_variant.sh hints4       # select a variant
#   scripts/quest_variant.sh clear        # let the APK's own values apply
#   scripts/quest_variant.sh raw '{"maxVideoDecoders":6}'
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
tuning="$repo_root/system/Server/decode-tuning.json"

# operatingRate 0 and priority -1 each mean "leave that key unset", i.e. the
# behaviour from before the burst hints existed. Omitting a key entirely leaves
# the client's own value alone, which is why 0 and -1 cannot double as "absent".
declare -A variants=(
  [none]='{"maxVideoDecoders":4,"videoOperatingRate":0,"videoPriority":-1}'
  [rate-only]='{"maxVideoDecoders":4,"videoPriority":-1}'
  [hints4]='{"maxVideoDecoders":4}'
  [hints5]='{"maxVideoDecoders":5}'
  [hints8]='{"maxVideoDecoders":8}'
  [benchmark]='{"benchmark":1}'
)
declare -A purpose=(
  [none]='4 slots, no hints - reproduces the 8.78 ms/frame baseline'
  [rate-only]='4 slots, operating-rate only - isolates priority=1'
  [hints4]='4 slots, both hints - the settled best so far'
  [hints5]='5 slots - does one more slot relieve 1440 without CPU contention'
  [hints8]='8 slots - the config that force-quit; comparison only'
  [benchmark]='sweep the decoder for capacity numbers instead of streaming'
)
order=(none rate-only hints4 hints5 hints8 benchmark)

usage() {
  echo "variants:"
  for name in "${order[@]}"; do
    printf '  %-10s %s\n' "$name" "${purpose[$name]}"
    printf '  %-10s %s\n' "" "${variants[$name]}"
  done
  printf '  %-10s %s\n' "clear" "remove the file; the APK's own values apply"
  printf '  %-10s %s\n' "raw" "any subset, e.g. raw '{\"maxVideoDecoders\":6}'"
}

show_selected() {
  if [[ -f "$tuning" ]]; then
    echo "selected ($tuning):"
    sed 's/^/  /' "$tuning"
  else
    echo "nothing selected; the values baked into the APK apply"
  fi
}

case "${1:-}" in
  ""|-h|--help)
    usage
    echo
    show_selected
    exit 0
    ;;
  clear)
    rm -f "$tuning"
    echo "removed $tuning"
    ;;
  raw)
    json="${2:?raw needs a JSON argument}"
    ;;
  *)
    json="${variants[$1]:-}"
    if [[ -z "$json" ]]; then
      echo "unknown variant: $1" >&2
      echo >&2
      usage >&2
      exit 2
    fi
    ;;
esac

if [[ -n "${json:-}" ]]; then
  python3 - "$json" "$tuning" <<'PY'
import json, sys
raw, target = sys.argv[1], sys.argv[2]
try:
    parsed = json.loads(raw)
except json.JSONDecodeError as error:
    sys.exit(f"not valid JSON: {raw}\n  {error}")
if not isinstance(parsed, dict):
    sys.exit(f"expected a JSON object, got {type(parsed).__name__}: {raw}")
# Mirrors the server's whitelist, so a typo fails here rather than being
# silently dropped at request time and looking like it was applied.
allowed = {"maxVideoDecoders", "videoOperatingRate", "videoPriority", "benchmark"}
unknown = set(parsed) - allowed
if unknown:
    sys.exit(f"unknown key(s): {', '.join(sorted(unknown))}\n  allowed: {', '.join(sorted(allowed))}")
bad = [k for k, v in parsed.items() if not isinstance(v, int) or isinstance(v, bool)]
if bad:
    sys.exit(f"these must be integers: {', '.join(sorted(bad))}")
with open(target, "w") as handle:
    json.dump(parsed, handle, indent=2)
    handle.write("\n")
PY
  echo "wrote $tuning:"
  sed 's/^/  /' "$tuning"
fi

echo
echo "next: press A in the headset to start a run."
echo "the run's client_log.jsonl will open with 'Quest texture decode settings: ...'"
