const { spawn } = require('child_process');
const readline = require('readline');
const path = require('path');

class RendererBridge {
    constructor(options = {}) {
        this.python = String(
            options.python || process.env.VS4D_RENDERER_PYTHON || process.env.PYTHON_BIN || 'python3'
        ).trim();
        this.script = options.script || path.join(__dirname, 'renderer.py');
        this.onFrame = options.onFrame || (() => {});
        this.onObjectReady = options.onObjectReady || (() => {});
        this.onClosed = options.onClosed || (() => {});
        this.onLog = options.onLog || (() => {});
        this.proc = null;
        this.latestCamera = options.initialCamera || null;
        this.readyPromise = null;
        this._resolveReady = null;
        this._rejectReady = null;
        this.stopping = false;
    }

    async start(config) {
        if (this.proc) return;
        this.readyPromise = new Promise((resolve, reject) => {
            this._resolveReady = resolve;
            this._rejectReady = reject;
        });

        const rendererEnv = { ...process.env };
        const requestedPlatform = String(
            process.env.VS4D_OPEN3D_PLATFORM || (rendererEnv.DISPLAY ? 'x11' : 'wayland')
        ).trim().toLowerCase();
        if (requestedPlatform === 'x11') {
            // Open3D's legacy Visualizer/GLEW path is substantially more
            // reliable through XWayland than through GLFW's Wayland backend.
            delete rendererEnv.WAYLAND_DISPLAY;
            rendererEnv.XDG_SESSION_TYPE = 'x11';
            rendererEnv.GDK_BACKEND = 'x11';
        }

        this.proc = spawn(this.python, [this.script], {
            stdio: ['pipe', 'pipe', 'pipe'],
            env: rendererEnv
        });
        const lines = readline.createInterface({ input: this.proc.stdout });
        lines.on('line', line => this._handleLine(line));
        this.proc.stderr.on('data', data => {
            const message = String(data).trim();
            if (message) this.onLog('warn', message);
        });
        this.proc.on('error', err => {
            if (this._rejectReady) this._rejectReady(err);
            this.onLog('error', `renderer process error: ${err.message}`);
        });
        this.proc.on('exit', (code, signal) => {
            const wasStopping = this.stopping;
            this.proc = null;
            if (!wasStopping) {
                const err = new Error(`renderer exited unexpectedly (code=${code}, signal=${signal})`);
                if (this._rejectReady) this._rejectReady(err);
                this.onClosed({ reason: 'renderer-exit', code, signal });
            }
        });

        this.send({ type: 'configure', ...config, initialCamera: this.latestCamera });
        const timeoutMs = Number(process.env.VS4D_RENDERER_START_TIMEOUT_MS || 30000);
        await Promise.race([
            this.readyPromise,
            new Promise((_, reject) => setTimeout(
                () => reject(new Error(`renderer did not become ready within ${timeoutMs}ms`)),
                timeoutMs
            ))
        ]);
    }

    _handleLine(line) {
        let event;
        try {
            event = JSON.parse(line);
        } catch (_) {
            this.onLog('warn', `renderer emitted non-JSON output: ${line}`);
            return;
        }
        switch (event.type) {
            case 'ready':
                if (event.camera) this.latestCamera = event.camera;
                if (this._resolveReady) this._resolveReady(event);
                this._resolveReady = null;
                this._rejectReady = null;
                break;
            case 'frame':
                if (event.camera) this.latestCamera = event.camera;
                this.onFrame(event);
                break;
            case 'camera':
                if (event.camera) this.latestCamera = event.camera;
                break;
            case 'object_ready':
            case 'object_error':
                this.onObjectReady(event);
                break;
            case 'closed':
                this.onClosed(event);
                break;
            case 'log':
                this.onLog(event.level || 'info', event.message || '', event.data);
                break;
            case 'error':
                this.onLog('error', event.message || 'unknown renderer error', event);
                break;
            default:
                this.onLog('debug', `unknown renderer event ${event.type}`);
        }
    }

    send(message) {
        if (!this.proc || !this.proc.stdin.writable) return false;
        this.proc.stdin.write(JSON.stringify(message) + '\n');
        return true;
    }

    setPlaybackState(segmentId, objects) {
        return this.send({ type: 'playback_state', segmentId, objects });
    }

    stageSegment(segmentId, objects) {
        return this.send({ type: 'stage_segment', segmentId, objects });
    }

    async stop() {
        if (!this.proc) return;
        this.stopping = true;
        const proc = this.proc;
        this.send({ type: 'shutdown' });
        await Promise.race([
            new Promise(resolve => proc.once('exit', resolve)),
            new Promise(resolve => setTimeout(resolve, 3000))
        ]);
        if (this.proc) this.proc.kill('SIGTERM');
        this.proc = null;
    }
}

module.exports = { RendererBridge };
