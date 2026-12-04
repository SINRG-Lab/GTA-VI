#!/bin/bash
# run-single-trace.sh - Run experiment with one network trace

# Check if trace name provided
if [ -z "$1" ]; then
    echo "Usage: sudo ./run-single-trace.sh <trace-name>"
    echo ""
    echo "Available traces:"
    echo "   lte"
    echo "   amazonfcc"
    echo "   cascade-5"
    echo "   cascade-20"
    echo "   good-wifi"
    echo "   poor-wifi"
    echo ""
    echo "Example: sudo ./run-single-trace.sh lte"
    exit 1
fi

TRACE=$1
SERVER_IP="${SERVER_IP:-192.0.2.1}"
# SERVER_IP="${SERVER_IP:-10.0.0.43}"
SERVER_PORT="3000"
SERVER_URL="http://${SERVER_IP}:${SERVER_PORT}"
NETWORK_INTERFACE="${NETWORK_INTERFACE:-enp131s0}"
ABR_ALGORITHM="mckp"
VIEWPOINT_DIR="${VIEWPOINT_DIR:-./viewpoints}"
CLIENT_MODE="${VS4D_CLIENT_MODE:-interactive}"
CLIENT_USER="${VS4D_CLIENT_USER:-${SUDO_USER:-root}}"
CLIENT_UID="$(id -u "$CLIENT_USER")"
CLIENT_XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/${CLIENT_UID}}"

# Check running as root
if [ "$EUID" -ne 0 ]; then
    echo "Run with sudo"
    exit 1
fi

# Create directories
mkdir -p results traces
if [ "$CLIENT_MODE" = "interactive" ] && [ "$CLIENT_USER" != "root" ]; then
    chown "$CLIENT_USER" results
fi

echo "Single Trace Experiment"
echo "======================================="
echo "Trace:     $TRACE"
echo "Server:    $SERVER_URL"
echo "Interface: $NETWORK_INTERFACE"
echo "ABR:       $ABR_ALGORITHM"
echo "Mode:      $CLIENT_MODE"
echo ""

# Check interface exists
if ! ip link show $NETWORK_INTERFACE &> /dev/null; then
    echo "Interface $NETWORK_INTERFACE not found!"
    echo ""
    echo "Available interfaces:"
    ip link show | grep -E "^[0-9]+:" | awk '{print "   -", $2}' | sed 's/:$//'
    echo ""
    echo "Update NETWORK_INTERFACE in this script"
    exit 1
fi
echo "Interface $NETWORK_INTERFACE exists"

# Test server
echo "Testing server..."
if ! curl -s -f "$SERVER_URL/api/manifest" > /dev/null 2>&1; then
    echo "Server not reachable at $SERVER_URL"
    exit 1
fi
echo "Server OK"
echo ""

# Check if trace file exists
TRACE_FILE="traces/${TRACE}.csv"
if [ ! -f "$TRACE_FILE" ]; then
    echo " Trace file not found: $TRACE_FILE"
    echo "Generating traces..."
    node generate-traces.js
    echo ""
fi

if [ ! -f "$TRACE_FILE" ]; then
    echo "Trace file still not found: $TRACE_FILE"
    exit 1
fi

# Output file
OUTPUT="results/${TRACE}_${ABR_ALGORITHM}.json"

echo "Running experiment: $TRACE"
echo "======================================="

# Clean up any existing tc rules
tc qdisc del dev $NETWORK_INTERFACE root 2>/dev/null
tc qdisc del dev $NETWORK_INTERFACE ingress 2>/dev/null
tc qdisc del dev ifb0 root 2>/dev/null

# Apply trace
echo "Applying network trace..."
INTERFACE=$NETWORK_INTERFACE node trace-player.js $TRACE_FILE &
TRACE_PID=$!

# Wait for trace to initialize
sleep 3

# Verify tc is active
echo ""
echo "Current tc config:"
tc -s qdisc show dev $NETWORK_INTERFACE | head -2
echo ""

# Run client
echo "Starting client..."
echo ""
if [ "$CLIENT_MODE" = "interactive" ] && [ "$CLIENT_USER" != "root" ]; then
    sudo --preserve-env=DISPLAY,XAUTHORITY,DBUS_SESSION_BUS_ADDRESS,PYTHON_BIN,VS4D_RENDERER_PYTHON,VS4D_DRACO_DECODER,VS4D_FFMPEG,VS4D_OPEN3D_PLATFORM,VS4D_CLIENT_DECODE_CACHE,VS4D_CLIENT_DECODE_CACHE_DISABLE,VS4D_RENDER_TEXTURE_MAX,VS4D_DECODE_WORKERS,VS4D_DECODED_REP_CACHE_PER_OBJECT,VS4D_CAMERA_KEYBOARD,VS4D_CAMERA_MOVE_RATE,VS4D_CAMERA_TURN_RATE,VS4D_VIEWPOINT_SAVE_DIR \
        -u "$CLIENT_USER" env XDG_RUNTIME_DIR="$CLIENT_XDG_RUNTIME_DIR" \
        SERVER_URL="$SERVER_URL" VS4D_CLIENT_MODE="$CLIENT_MODE" \
        node client.js "$VIEWPOINT_DIR" "$OUTPUT"
else
    SERVER_URL=$SERVER_URL VS4D_CLIENT_MODE="$CLIENT_MODE" node client.js "$VIEWPOINT_DIR" "$OUTPUT"
fi

# Cleanup trace player
echo ""
echo "Cleaning up..."
kill $TRACE_PID 2>/dev/null
tc qdisc del dev $NETWORK_INTERFACE root 2>/dev/null
tc qdisc del dev $NETWORK_INTERFACE ingress 2>/dev/null
tc qdisc del dev ifb0 root 2>/dev/null

# Check if output exists
if [ -f "$OUTPUT" ]; then
    echo ""
    echo "======================================="
    echo "Experiment completed!"
    echo "======================================="
    echo ""
    
    # Calculate QoE
    echo "Calculating QoE..."
    node calculate-qoe.js $OUTPUT | tee results/${TRACE}_${ABR_ALGORITHM}_qoe.txt
    
    echo ""
    echo "Files created:"
    echo "   - $OUTPUT"
    echo "   - results/${TRACE}_${ABR_ALGORITHM}_qoe.txt"
    echo ""
    echo "Next steps:"
    echo "   - View QoE: cat results/${TRACE}_${ABR_ALGORITHM}_qoe.txt"
    echo "   - Plot results: python3 plot-qoe.py"
    echo "   - Run all traces: sudo ./run-client-experiments.sh"
else
    echo ""
    echo "Experiment failed - no output file created"
    exit 1
fi
