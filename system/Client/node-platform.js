'use strict';

/**
 * Node implementation of the ClientPlatform contract (../ClientCore/platform.js).
 *
 * This is the only place the desktop client touches the filesystem, sockets,
 * timers, the console or the process. All streaming logic lives in
 * ../ClientCore and is shared with the browser client.
 *
 * Behaviour here is the pre-refactor client.js behaviour, moved rather than
 * rewritten: the keep-alive agents and their socket budget, the write-then-
 * rename download, the buffered telemetry streams and the `view_*.json`
 * viewpoint discovery all work exactly as they did.
 */

const fetch = require('node-fetch');
const fs = require('fs');
const http = require('http');
const https = require('https');
const os = require('os');
const path = require('path');

const { RendererBridge } = require('./renderer-bridge');

/**
 * Download-path efficiency. A segment is ~61 small files per object; fetching
 * them in batches with a barrier between batches left the link idle at every
 * boundary and connection setup — measured throughput sat ~20% below the shaped
 * link rate at high bandwidth. Reuse TCP connections instead. maxSockets is
 * above downloadConcurrency * maxInflightSegments so segment-level backpressure
 * behaviour is unchanged.
 */
function createAgents() {
    const httpAgent = new http.Agent({ keepAlive: true, maxSockets: 32 });
    const httpsAgent = new https.Agent({ keepAlive: true, maxSockets: 32 });
    return url => (url.startsWith('https') ? httpsAgent : httpAgent);
}

function createTransport({ serverUrl }) {
    const agentFor = createAgents();

    async function call(method, apiPath, body) {
        const url = `${serverUrl}${apiPath}`;
        const res = await fetch(url, {
            method,
            agent: agentFor(url),
            ...(body === undefined || body === null ? {} : {
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(body)
            })
        });
        let parsed = null;
        try {
            parsed = await res.json();
        } catch (_) {
            // Not every endpoint answers with JSON; telemetry posts do not.
        }
        return { ok: res.ok, status: res.status, body: parsed };
    }

    return {
        getJson: apiPath => call('GET', apiPath, null),
        postJson: (apiPath, body) => call('POST', apiPath, body),

        assetUrl(assetPath) {
            if (!assetPath) return null;
            if (/^https?:\/\//.test(assetPath)) return assetPath;
            if (assetPath.startsWith('/files/')) return `${serverUrl}${assetPath}`;
            const match = assetPath.match(/files\/(.+)/);
            return match ? `${serverUrl}/files/${match[1]}` : null;
        },

        /**
         * Never rejects: a failed asset is normal and is judged by
         * download-plan's 90% rules, not by an exception.
         *
         * Written to a unique `.part-` name and renamed, so a reader can never
         * observe a half-written frame — the renderer decodes these files while
         * the next segment is still downloading.
         */
        async fetchAsset(url, destination = null) {
            const start = Date.now();
            try {
                const res = await fetch(url, { agent: agentFor(url) });
                if (!res.ok) {
                    return {
                        success: false, size: 0, timeMs: 0, error: `HTTP ${res.status}`
                    };
                }
                const buffer = await res.buffer();
                if (destination) {
                    fs.mkdirSync(path.dirname(destination), { recursive: true });
                    const partial = `${destination}.part-${process.pid}-`
                        + Math.random().toString(16).slice(2);
                    fs.writeFileSync(partial, buffer);
                    fs.renameSync(partial, destination);
                }
                return {
                    success: true,
                    size: buffer.length,
                    timeMs: Date.now() - start,
                    path: destination
                };
            } catch (err) {
                return {
                    success: false, size: 0,
                    timeMs: Date.now() - start, error: err.message
                };
            }
        }
    };
}

/**
 * @param {object} args
 * @param {string} args.outputFile where the run's metrics JSON is written
 * @param {string} args.manifestPath where the fetched menu.json is mirrored
 */
function createStorage({ outputFile, manifestPath }) {
    return {
        handle: (...parts) => path.join(...parts.filter(p => p != null)),

        async createScratch() {
            return fs.mkdtempSync(path.join(os.tmpdir(), 'vs4d-client-'));
        },

        async release(handle) {
            // `force` covers the contract requirement to tolerate a handle that
            // was never created: an object whose download failed may never have
            // had a directory.
            fs.rmSync(handle, { recursive: true, force: true });
        },

        async writeText(name, text) {
            const target = path.isAbsolute(name)
                ? name : path.join(path.dirname(manifestPath), name);
            fs.mkdirSync(path.dirname(target), { recursive: true });
            fs.writeFileSync(target, text);
        },

        async writeResult(text) {
            fs.mkdirSync(path.dirname(outputFile), { recursive: true });
            fs.writeFileSync(outputFile, text);
        },

        /**
         * Buffered, not appendFileSync per line: a synchronous write at 30 Hz
         * blocks the Node loop, which fills the renderer's stdout pipe, which
         * blocks its emit() flush — and that same loop is the one calling
         * poll_events(). Client disk I/O was directly stalling the Open3D window.
         */
        async openAppendStream(name) {
            fs.mkdirSync(path.dirname(name), { recursive: true });
            const stream = fs.createWriteStream(name, { flags: 'w' });
            return {
                write: line => stream.write(line),
                close: () => new Promise(resolve => stream.end(resolve))
            };
        }
    };
}

function createViewpoints({ viewpointDir }) {
    return {
        async list() {
            if (!fs.existsSync(viewpointDir)) {
                throw new Error(`Viewpoint directory not found: ${viewpointDir}`);
            }
            const files = fs.readdirSync(viewpointDir)
                .filter(f => f.endsWith('.json') && f.startsWith('view_'))
                .sort();
            if (files.length === 0) {
                throw new Error(`No view_*.json files in ${viewpointDir}`);
            }
            return files.map(f => ({
                filename: f,
                data: JSON.parse(fs.readFileSync(path.join(viewpointDir, f), 'utf-8'))
            }));
        }
    };
}

const nodeClock = {
    now: () => Date.now(),
    every: (ms, fn) => setInterval(fn, ms),
    cancel: handle => clearInterval(handle),
    delay: ms => new Promise(resolve => setTimeout(resolve, ms))
};

const nodeLogger = {
    emit(level, line, data) {
        if (data) console.log(line, JSON.stringify(data));
        else console.log(line);
    }
};

/**
 * Wraps RendererBridge to satisfy the contract.
 *
 * The bridge holds its callbacks as mutable properties, so `setCallbacks` can
 * assign them after construction — which is what the contract needs, since the
 * platform is built before the core exists.
 */
function createRenderer({ width, height, dracoDecoder, ffmpeg }) {
    const bridge = new RendererBridge({});
    return {
        setCallbacks(callbacks) {
            bridge.onFrame = callbacks.onFrame || (() => {});
            bridge.onObjectReady = callbacks.onObjectReady || (() => {});
            bridge.onClosed = callbacks.onClosed || (() => {});
            bridge.onLog = callbacks.onLog || (() => {});
        },
        async start({ fps, frameCount, initialCamera }) {
            bridge.latestCamera = initialCamera || bridge.latestCamera;
            // Window size and the external decoders are this platform's
            // business, not the core's.
            await bridge.start({
                width, height, fps, frameCount,
                dracoDecoder, ffmpeg
            });
        },
        stop: () => bridge.stop(),
        stageSegment: (segmentId, objects) => bridge.stageSegment(segmentId, objects),
        setPlaybackState: (segmentId, objects) =>
            bridge.setPlaybackState(segmentId, objects),
        get latestCamera() { return bridge.latestCamera; }
    };
}

const nodeLifecycle = {
    exit: code => process.exit(code),
    onShutdownRequest(fn) {
        for (const signal of ['SIGINT', 'SIGTERM']) {
            process.on(signal, fn);
        }
    }
};

/**
 * Assemble the Node platform.
 *
 * @param {object} args
 * @param {string} args.serverUrl
 * @param {string} args.viewpointDir
 * @param {string} args.outputFile
 * @param {string} args.manifestPath
 * @param {boolean} args.interactive  a renderer is only created in interactive mode
 * @param {object} args.render  { width, height, dracoDecoder, ffmpeg }
 */
function createNodePlatform({
    serverUrl, viewpointDir, outputFile, manifestPath, interactive, render
}) {
    return {
        transport: createTransport({ serverUrl }),
        storage: createStorage({ outputFile, manifestPath }),
        viewpoints: createViewpoints({ viewpointDir }),
        clock: nodeClock,
        logger: nodeLogger,
        renderer: interactive ? createRenderer(render) : null,
        lifecycle: nodeLifecycle
    };
}

module.exports = {
    createNodePlatform,
    createTransport,
    createStorage,
    createViewpoints,
    createRenderer,
    nodeClock,
    nodeLogger,
    nodeLifecycle
};
