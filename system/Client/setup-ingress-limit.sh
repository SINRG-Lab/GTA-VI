#!/bin/bash
# setup-ingress-limit.sh - Limit DOWNLOAD speed on enp131s0

INTERFACE="${INTERFACE:-enp131s0}"
BANDWIDTH_KBPS=$1  # Bandwidth in kbit

if [ -z "$BANDWIDTH_KBPS" ]; then
    echo "Usage: sudo ./setup-ingress-limit.sh <bandwidth-kbit>"
    exit 1
fi

# Load IFB module
modprobe ifb numifbs=1
ip link set dev ifb0 up

# Clear existing rules
tc qdisc del dev $INTERFACE root 2>/dev/null
tc qdisc del dev $INTERFACE ingress 2>/dev/null
tc qdisc del dev ifb0 root 2>/dev/null

# Redirect ingress to IFB
tc qdisc add dev $INTERFACE handle ffff: ingress
tc filter add dev $INTERFACE parent ffff: protocol ip u32 match u32 0 0 action mirred egress redirect dev ifb0

# Apply bandwidth limit on IFB (this limits DOWNLOADS)
tc qdisc add dev ifb0 root handle 1: htb default 10
tc class add dev ifb0 parent 1: classid 1:10 htb rate ${BANDWIDTH_KBPS}kbit

echo "Download speed limited to $((BANDWIDTH_KBPS / 1000)) Mbps on $INTERFACE"