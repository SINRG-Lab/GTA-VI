'use strict';

/**
 * Desktop volumetric streaming client — entry point.
 *
 * All streaming logic lives in ../ClientCore (shared with the browser client);
 * every platform call goes through ./node-platform.js. This file only reads the
 * environment, assembles the two, and starts the run.
 *
 *   VS4D_CLIENT_MODE=interactive  Open3D window decodes and displays; the
 *                                 camera is live and objects become playable
 *                                 only once the renderer reports them ready.
 *   VS4D_CLIENT_MODE=simulated    no renderer; canned viewpoints are cycled and
 *                                 segments are credited from the download.
 *
 * Usage:
 *   SERVER_URL=http://host:3000 node client.js [viewpointDir] [outputFile]
 */

const path = require('path');

const { StreamingClient } = require('../ClientCore/streaming-client');
const { createNodePlatform } = require('./node-platform');

const SERVER_URL = process.env.SERVER_URL?.trim().replace(/\/+$/, '');
const VIEWPOINT_DIR = process.argv[2] || './viewpoints';
const OUTPUT_FILE = process.argv[3] || './results/mckp_metrics.json';
const MANIFEST_PATH = './menu.json';
const CLIENT_MODE = String(process.env.VS4D_CLIENT_MODE || 'interactive').toLowerCase();
const INTERACTIVE = CLIENT_MODE === 'interactive';

if (!['interactive', 'simulated'].includes(CLIENT_MODE)) {
    throw new Error(
        `VS4D_CLIENT_MODE must be "interactive" or "simulated", got "${CLIENT_MODE}"`);
}
if (!SERVER_URL) {
    throw new Error('SERVER_URL is required, for example http://192.0.2.1:3000');
}
try {
    new URL(SERVER_URL);
} catch (_) {
    throw new Error(`Invalid SERVER_URL: ${JSON.stringify(SERVER_URL)}`);
}

// Telemetry sidecars sit beside the metrics file, as they always have:
// results/mckp_metrics.json -> results/mckp_metrics_render_frames.jsonl
const outputBase = OUTPUT_FILE.replace(/\.json$/i, '');

const platform = createNodePlatform({
    serverUrl: SERVER_URL,
    viewpointDir: VIEWPOINT_DIR,
    outputFile: OUTPUT_FILE,
    manifestPath: path.resolve(MANIFEST_PATH),
    interactive: INTERACTIVE,
    render: {
        width: Number(process.env.VS4D_RENDER_WIDTH || 1280),
        height: Number(process.env.VS4D_RENDER_HEIGHT || 720),
        dracoDecoder: process.env.VS4D_DRACO_DECODER?.trim() || 'draco_decoder',
        ffmpeg: process.env.VS4D_FFMPEG?.trim() || 'ffmpeg'
    }
});

const client = new StreamingClient({
    platform,
    config: {
        clientMode: CLIENT_MODE,
        // Every tunable below was an environment variable read from inside the
        // old monolithic client. The core never looks at the environment; the
        // adapter passes values in, so a browser build can supply its own.
        bitrateReportIntervalMs: Number(process.env.BITRATE_REPORT_INTERVAL_MS || 2000),
        manifestFetchTimeoutMs: Number(process.env.MANIFEST_FETCH_TIMEOUT_MS || 500),
        maxInflightSegments: Number(process.env.MAX_INFLIGHT_SEGMENTS || 2),
        downloadConcurrency: Number(process.env.DOWNLOAD_CONCURRENCY || 10),
        // SHARED WITH THE SERVER: vstream/config.py reads the same two variables
        // as CLIENT_BUDGET_MULTIPLIER / _STRUGGLING, because the ladder service
        // has to know what the client can afford in order to decide whether the
        // menu's published floor is within budget. Change the env var, not one side.
        budgetMultiplier: Number(process.env.VS4D_CLIENT_BUDGET_MULTIPLIER || 1),
        budgetMultiplierStruggling: Number(
            process.env.VS4D_CLIENT_BUDGET_MULTIPLIER_STRUGGLING || 1),
        viewpointHoldSegments: Number(process.env.VIEWPOINT_HOLD_SEGMENTS || 0),
        renderTraceBatchSize: Number(process.env.VS4D_RENDER_TRACE_BATCH_SIZE || 30),
        manifestDebugName: path.resolve(MANIFEST_PATH),
        renderTraceName: `${outputBase}_render_frames.jsonl`,
        decodeEventName: `${outputBase}_decode_events.jsonl`,
        runLabel: process.env.VS4D_RUN_LABEL || undefined,
        // Restricts the run to a subset of the server's object catalog. The
        // scene size sets an irreducible ladder floor (one rep per object), so
        // this is the knob that decides whether a link can carry the scene.
        sceneObjects: (process.env.VS4D_SCENE_OBJECTS || '')
            .split(',').map(name => name.trim()).filter(Boolean)
    }
});

client.run();
