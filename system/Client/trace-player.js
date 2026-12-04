// trace-player.js - Limit INGRESS (download) traffic from specific server
const { exec } = require('child_process');
const fs = require('fs');
const path = require('path');

const INTERFACE = process.env.INTERFACE || 'enp131s0';
const SERVER_IP = process.env.SERVER_IP || '192.0.2.1';

class NetworkTracePlayer {
    constructor(traceFile) {
        this.traceFile = traceFile;
        this.trace = [];
        this.currentIndex = 0;
        this.intervalId = null;
        this.ifbSetup = false;
    }

    loadTrace() {
        const content = fs.readFileSync(this.traceFile, 'utf8');
        const lines = content.trim().split('\n');
        const startIdx = lines[0].includes('time') ? 1 : 0;
        
        for (let i = startIdx; i < lines.length; i++) {
            const [time, bandwidth] = lines[i].split(',').map(parseFloat);
            this.trace.push({ time, bandwidth });
        }
        
        console.log(`[trace-player] Loaded ${this.trace.length} trace points`);
    }

    setupIFB(callback) {
        if (this.ifbSetup) {
            callback();
            return;
        }

        console.log(`[trace-player] Setting up IFB for ingress limiting (server: ${SERVER_IP})`);
        
        // Only redirect traffic FROM the server IP, not all traffic
        const commands = [
            'modprobe ifb numifbs=1',
            'ip link set dev ifb0 up',
            `tc qdisc del dev ${INTERFACE} root 2>/dev/null || true`,
            `tc qdisc del dev ${INTERFACE} ingress 2>/dev/null || true`,
            `tc qdisc del dev ifb0 root 2>/dev/null || true`,
            `tc qdisc add dev ${INTERFACE} handle ffff: ingress`,
            // Only match traffic from SERVER_IP
            `tc filter add dev ${INTERFACE} parent ffff: protocol ip u32 match ip src ${SERVER_IP}/32 action mirred egress redirect dev ifb0`,
            // Install the shaper once here; applyBandwidth only changes its
            // rate from now on (see the comment there).
            `tc qdisc replace dev ifb0 root handle 1: htb default 10`,
            `tc class replace dev ifb0 parent 1: classid 1:10 htb rate 1000000kbit ceil 1000000kbit`
        ].join(' && ');

        exec(commands, (err) => {
            if (err) {
                console.error('[trace-player] Error setting up IFB:', err.message);
            } else {
                this.ifbSetup = true;
                console.log('[trace-player] IFB setup complete');
            }
            callback();
        });
    }

    applyBandwidth(bandwidth) {
        const bandwidthKbps = Math.max(1, Math.floor(bandwidth * 1000));

        // Change the rate of the existing class instead of deleting and
        // re-adding the root qdisc. The teardown-and-rebuild ran at every trace
        // point (~1 Hz) and each time flushed the queued packets and reset
        // HTB's token buckets, collapsing TCP's congestion window once per
        // second -- measured throughput then tracked the shaped rate poorly.
        const change =
            `tc class change dev ifb0 parent 1: classid 1:10 htb ` +
            `rate ${bandwidthKbps}kbit ceil ${bandwidthKbps}kbit`;

        exec(change, (err) => {
            if (!err) return;
            // First call after a manual teardown: (re)install the shaper.
            const install = [
                `tc qdisc replace dev ifb0 root handle 1: htb default 10`,
                `tc class replace dev ifb0 parent 1: classid 1:10 htb ` +
                    `rate ${bandwidthKbps}kbit ceil ${bandwidthKbps}kbit`
            ].join(' && ');
            exec(install, (installErr) => {
                if (installErr) {
                    console.error('[trace-player] Error setting bandwidth:', installErr.message);
                }
            });
        });
    }

    start() {
        if (this.trace.length === 0) {
            this.loadTrace();
        }

        console.log('[trace-player] Starting network trace playback');
        console.log(`[trace-player] Interface: ${INTERFACE} (+ ifb0 for ingress)`);
        console.log(`[trace-player] Server IP: ${SERVER_IP}`);
        console.log(`[trace-player] Duration: ${this.trace[this.trace.length - 1].time}s`);
        
        this.setupIFB(() => {
            this.currentIndex = 0;
            this.startTime = Date.now();
            
            this.applyBandwidth(this.trace[0].bandwidth);
            console.log(`[trace-player][0.0s] Bandwidth limit: ${this.trace[0].bandwidth.toFixed(2)} Mbps on ${INTERFACE}`);
            
            this.intervalId = setInterval(() => {
                const elapsed = (Date.now() - this.startTime) / 1000;
                
                while (this.currentIndex < this.trace.length - 1 && 
                       this.trace[this.currentIndex + 1].time <= elapsed) {
                    this.currentIndex++;
                    const point = this.trace[this.currentIndex];
                    this.applyBandwidth(point.bandwidth);
                    console.log(`[trace-player][${elapsed.toFixed(1)}s] Bandwidth limit: ${point.bandwidth.toFixed(2)} Mbps`);
                }
                
                if (this.currentIndex >= this.trace.length - 1) {
                    console.log('[trace-player] Trace complete');
                    this.stop();
                }
            }, 100);
        });
    }

    stop() {
        if (this.intervalId) {
            clearInterval(this.intervalId);
            this.intervalId = null;
        }
        
        const cleanup = [
            `tc qdisc del dev ${INTERFACE} ingress 2>/dev/null`,
            `tc qdisc del dev ifb0 root 2>/dev/null`,
            `ip link set dev ifb0 down 2>/dev/null`
        ].join(' && ');
        
        exec(cleanup, () => {
            console.log('[trace-player] Ingress limits cleared');
        });
    }
}

module.exports = NetworkTracePlayer;

if (require.main === module) {
    if (process.argv.length < 3) {
        console.log('Usage: sudo SERVER_IP=x.x.x.x INTERFACE=ethX node trace-player.js <trace-file>');
        process.exit(1);
    }
    
    const traceFile = process.argv[2];
    
    if (!fs.existsSync(traceFile)) {
        console.error(`[trace-player] Trace file not found: ${traceFile}`);
        process.exit(1);
    }
    
    const player = new NetworkTracePlayer(traceFile);
    player.start();
    
    process.on('SIGINT', () => {
        console.log('[trace-player] Stopping');
        player.stop();
        process.exit(0);
    });
}