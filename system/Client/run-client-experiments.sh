#!/bin/bash
# run-client-experiments.sh — run the MCKP ABR client over a set of bandwidth
# traces, shaping ingress with tc, and upload results to the server.
#
# Usage: sudo SERVER_IP=<ip> [NETWORK_INTERFACE=ethX] ./run-client-experiments.sh
#
# Per-trace outputs (in results/):
#   <trace>_mckp.json      client metrics
#   <trace>_mckp_qoe.txt   QoE summary (calculate-qoe.js)
#   <trace>_mckp.log       full client log

SERVER_IP="${SERVER_IP:-192.0.2.1}"
SERVER_PORT="${SERVER_PORT:-3000}"
SERVER_URL="http://${SERVER_IP}:${SERVER_PORT}"
NETWORK_INTERFACE="${NETWORK_INTERFACE:-enp131s0}"
VIEWPOINT_DIR="${VIEWPOINT_DIR:-./viewpoints}"
CLIENT_MODE="${VS4D_CLIENT_MODE:-interactive}"
CLIENT_USER="${VS4D_CLIENT_USER:-${SUDO_USER:-root}}"
CLIENT_UID="$(id -u "$CLIENT_USER")"
CLIENT_XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/${CLIENT_UID}}"

#TRACES=("lte" "amazonfcc" "cascade-5" "cascade-20" "good-wifi" "poor-wifi")
TRACES=("lte")

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')][runner] $*"
}

fail() {
    log "ERROR: $*"
    exit 1
}

[ "$EUID" -eq 0 ] || fail "must run as root (tc shaping); use sudo"

mkdir -p results traces

# Decoded representations are cached here and reused across segments and runs
# (see system/Client/decode_cache.py). Create it as root but hand it to the
# client user, otherwise every cache write fails silently and the renderer pays
# a full Draco+HEVC decode for every object of every segment.
REPO_ROOT="$(cd ../.. && pwd)"
export VS4D_CLIENT_DECODE_CACHE="${VS4D_CLIENT_DECODE_CACHE:-${REPO_ROOT}/files/client_cache/decoded}"
mkdir -p "$VS4D_CLIENT_DECODE_CACHE"

if [ "$CLIENT_MODE" = "interactive" ] && [ "$CLIENT_USER" != "root" ]; then
    chown "$CLIENT_USER" results
    chown -R "$CLIENT_USER" "$VS4D_CLIENT_DECODE_CACHE"
fi

log "Viewpoint-aware streaming experiments (MCKP ABR)"
log "  server:     $SERVER_URL"
log "  interface:  $NETWORK_INTERFACE"
log "  viewpoints: $VIEWPOINT_DIR"
log "  client mode: $CLIENT_MODE"
log "  decode cache: $VS4D_CLIENT_DECODE_CACHE"
log "  traces:     ${TRACES[*]}"

# Preconditions
if ! node -e "require('node-fetch')" &> /dev/null; then
    fail "node dependencies missing (node-fetch not resolvable); run 'npm install' in system/Client first (without sudo)"
fi
log "Node dependencies OK"

if ! ip link show "$NETWORK_INTERFACE" &> /dev/null; then
    log "ERROR: interface $NETWORK_INTERFACE not found. Available interfaces:"
    ip link show | grep -E "^[0-9]+:" | awk '{print "  - " $2}' | sed 's/:$//'
    exit 1
fi
log "Interface $NETWORK_INTERFACE OK"

if ! curl -s -f -m 5 "${SERVER_URL}/api/health" > /dev/null; then
    fail "server not reachable at ${SERVER_URL}/api/health"
fi
log "Server reachable at $SERVER_URL"

if [ ! -f "traces/cascade-5.csv" ]; then
    log "Traces missing; generating"
    node generate-traces.js
fi

TOTAL=${#TRACES[@]}
COUNT=0
declare -A TRACE_STATUS

for trace in "${TRACES[@]}"; do
    ((COUNT++))
    log "=== [$COUNT/$TOTAL] Trace: $trace ==="

    OUTPUT="results/${trace}_mckp.json"
    QOE_OUTPUT="results/${trace}_mckp_qoe.txt"
    CLIENT_LOG="results/${trace}_mckp.log"

    log "Starting trace player (tc shaping on $NETWORK_INTERFACE)"
    INTERFACE=$NETWORK_INTERFACE SERVER_IP=$SERVER_IP node trace-player.js "traces/${trace}.csv" &
    TRACE_PID=$!
    sleep 3

    log "Current tc config:"
    tc -s qdisc show dev "$NETWORK_INTERFACE" | head -2

    log "Starting client (log: $CLIENT_LOG)"
    if [ "$CLIENT_MODE" = "interactive" ] && [ "$CLIENT_USER" != "root" ]; then
        sudo --preserve-env=DISPLAY,XAUTHORITY,DBUS_SESSION_BUS_ADDRESS,PYTHON_BIN,VS4D_RENDERER_PYTHON,VS4D_DRACO_DECODER,VS4D_FFMPEG,VS4D_OPEN3D_PLATFORM,VS4D_CLIENT_DECODE_CACHE,VS4D_CLIENT_DECODE_CACHE_DISABLE,VS4D_RENDER_TEXTURE_MAX,VS4D_DECODE_WORKERS,VS4D_DECODED_REP_CACHE_PER_OBJECT,VS4D_CAMERA_KEYBOARD,VS4D_CAMERA_MOVE_RATE,VS4D_CAMERA_TURN_RATE,VS4D_VIEWPOINT_SAVE_DIR \
            -u "$CLIENT_USER" env XDG_RUNTIME_DIR="$CLIENT_XDG_RUNTIME_DIR" \
            SERVER_URL="$SERVER_URL" VS4D_RUN_LABEL="${trace}_mckp" \
            VS4D_CLIENT_MODE="$CLIENT_MODE" node client.js "$VIEWPOINT_DIR" "$OUTPUT" 2>&1 | tee "$CLIENT_LOG"
    else
        SERVER_URL=$SERVER_URL VS4D_RUN_LABEL="${trace}_mckp" VS4D_CLIENT_MODE="$CLIENT_MODE" \
            node client.js "$VIEWPOINT_DIR" "$OUTPUT" 2>&1 | tee "$CLIENT_LOG"
    fi
    CLIENT_EXIT=${PIPESTATUS[0]}

    kill $TRACE_PID 2>/dev/null
    tc qdisc del dev "$NETWORK_INTERFACE" root 2>/dev/null

    if [ "$CLIENT_EXIT" -ne 0 ]; then
        log "WARN: client exited with code $CLIENT_EXIT for trace $trace"
    fi

    if [ -f "$OUTPUT" ]; then
        node calculate-qoe.js "$OUTPUT" > "$QOE_OUTPUT" \
            || log "WARN: calculate-qoe.js exited nonzero for $trace"
        log "Trace $trace completed (metrics: $OUTPUT)"

        # Extract bitrate request counts from metrics JSON
        BITRATE_COUNTS=$(node -e "
            const m = require('./${OUTPUT}');
            console.log(JSON.stringify({
                trace: '${trace}',
                algorithm: 'mckp',
                bitrateRequestCounts: m.bitrateRequestCounts || {},
                bitrateRequestCountsPerObject: m.bitrateRequestCountsPerObject || {},
                totalSegments: m.summary?.totalSegments || 0
            }));
        ")

        # Metrics are uploaded by client.js itself at stream end — no curl needed.
        log "Uploading QoE and bitrate counts to server"
        if [ -s "$QOE_OUTPUT" ]; then
            curl -s -X POST "${SERVER_URL}/api/qoe?trace=${trace}&algorithm=mckp" \
                -H "Content-Type: text/plain" \
                --data-binary @"${QOE_OUTPUT}" > /dev/null 2>&1 \
                || log "WARN: failed to upload QoE for $trace"
        else
            log "WARN: $QOE_OUTPUT is empty (calculate-qoe.js failed?) — skipping QoE upload"
        fi

        curl -s -X POST "${SERVER_URL}/api/bitrate-counts-final" \
            -H "Content-Type: application/json" \
            -d "${BITRATE_COUNTS}" > /dev/null 2>&1 \
            || log "WARN: failed to upload bitrate counts for $trace"

        log "Results uploaded for $trace"
        TRACE_STATUS[$trace]="ok"
    else
        log "ERROR: trace $trace produced no metrics file ($OUTPUT missing)"
        TRACE_STATUS[$trace]="failed"
    fi

    sleep 2
done

tc qdisc del dev "$NETWORK_INTERFACE" root 2>/dev/null

log "=== All experiments finished ==="
log "Status per trace:"
for trace in "${TRACES[@]}"; do
    log "  ${trace}: ${TRACE_STATUS[$trace]:-not-run}"
done

log "QoE scores:"
for trace in "${TRACES[@]}"; do
    if [ -f "results/${trace}_mckp_qoe.txt" ]; then
        QOE=$(grep "QoE Score:" "results/${trace}_mckp_qoe.txt" | awk '{print $3}')
        log "  $(printf '%-12s' "$trace") QoE: $QOE"
    fi
done

log "Bitrate request counts per trace:"
for trace in "${TRACES[@]}"; do
    if [ -f "results/${trace}_mckp.json" ]; then
        log "  $trace:"
        node -e "
            const m = require('./results/${trace}_mckp.json');
            const counts = m.bitrateRequestCounts || {};
            const total = Object.values(counts).reduce((s, c) => s + c, 0) || 1;
            Object.entries(counts)
                .sort((a,b) => b[1] - a[1])
                .forEach(([rep, count]) => {
                    const pct = ((count / total) * 100).toFixed(1);
                    console.log('    ' + rep + ': ' + count + ' (' + pct + '%)');
                });
        "
    fi
done

log "Generated files are in results/ (metrics .json, QoE .txt, client .log per trace)"
log "Next: python3 plot-qoe.py"
