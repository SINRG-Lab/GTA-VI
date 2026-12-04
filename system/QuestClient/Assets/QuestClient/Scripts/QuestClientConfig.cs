using System;
using System.IO;
using UnityEngine;

namespace Vs4d.Quest
{
    /// <summary>
    /// Server-owned values that select the media path for the next run. Node
    /// returns this immediately after A is pressed, so one APK can move between
    /// mesh, MetaStream, DeltaStream, and ViVo without an adb-side config file.
    /// </summary>
    [Serializable]
    public sealed class QuestLaunchProfile
    {
        public string pipeline = "mesh";
        public string baselineHost = "";
        public int baselinePort = 12345;
        public string baselineDatasetManifest = "";
        public string baselineTileCatalog = "";
        public float baselineConnectionTimeoutSeconds = 10f;
        public float baselineAbrBandwidthMbps = 100f;
        public float pointSplatSize = 0.006f;
        public int maxBaselineReceiveBufferBytes = 256 * 1024 * 1024;
        public bool fullBandwidthMode = true;
        // Controlled estimator ablation: use the rate currently installed by
        // quest-trace-player instead of a causal throughput estimate.
        public bool groundTruthBandwidthMode;
        // User-study ablations are server-owned so every condition can run from
        // one installed APK. The label is provenance; the booleans are the
        // effective policy and are deliberately explicit in every run record.
        public string ablationVariant = "";
        public bool geometryTextureAdaptationEnabled = true;
        public bool globalAllocationEnabled = true;
        public bool objectSchedulingEnabled = true;
        public bool fastSwitchingEnabled = true;
        public bool frameBufferEnabled = true;
        // Mesh viewpoint policy is server-owned as well, so an A/B does not
        // require changing a headset file or rebuilding between runs.
        public bool viewportPredictionEnabled = true;
        public float viewportHistoryWindowSec = 0.5f;
        public float viewportPredictionWindowSec = 0.5f;
        public float viewportSampleRateHz = 36f;
        public bool viewportTraceEnabled = true;
        public bool orbitViewCullingEnabled = true;
        public float orbitCullMaxDistanceMetres = 20f;
        public float orbitCullFovMarginDegrees = 5f;
        public string scene = "";
        public string[] sceneObjects = Array.Empty<string>();
        public string skybox = "";
        public string studyTrial = "";
        public string studyMethod = "";
        public string participantId = "";
        public int studyTrialIndex;
        public int studyTotalTrials;
        public string studyProtocolVersion = "";
        public float plannedDurationSeconds;
        public int sessionWindowFps;
        public bool studyReady = true;
        public bool offlineBenchmarkMode;
        // Streams the fixed full-quality Vega/NeVo source loops as rolling
        // one-second segments instead of prebuffering one offline clip.
        public bool visualBaselineStreamingMode;
        public string offlineTrajectoryBroadcastId = "";
        public string source = "server";
    }

    [Serializable]
    public sealed class QuestClientConfig
    {
        // "mesh" preserves the current ladder/MCKP pipeline. Baseline
        // values keep HTTP for run control/telemetry but receive media over the
        // portable length-prefixed TCP protocol.
        public string pipeline = "mesh";
        public string baselineHost = "192.0.2.1";
        public int baselinePort = 12345;
        public string baselineDatasetManifest = "";
        public string baselineTileCatalog = "";
        public float baselineConnectionTimeoutSeconds = 10f;
        public float pointSplatSize = 0.006f;
        public int maxBaselineReceiveBufferBytes = 256 * 1024 * 1024;
        // Initial capacity supplied to baseline throughput adaptation. Once
        // TCP media arrives, one-second delivered-goodput samples replace it.
        public float baselineAbrBandwidthMbps = 100f;
        public string serverUrl = "http://192.0.2.1:3000";
        public string runLabel = "quest3";
        // Which display this build drives. "auto" streams in VR whenever an XR
        // device comes up and otherwise falls back to the flat-screen touch
        // client, which is what a phone or tablet gets. "xr" and "flatscreen"
        // pin the choice: "xr" keeps a headset waiting for head tracking even
        // if OpenXR is slow to start, and "flatscreen" previews the touch
        // client in the Editor or on a headset.
        public string displayMode = "auto";
        // Unused since texture chunks became decoded frames held in memory for
        // as long as they are buffered. Nothing is written to disk any more, so
        // there is no texture cache to size. Kept only so an existing
        // quest-client.json still deserializes.
        public float textureCacheGb = 8f;
        // Ceiling on decoded texture frames held in memory across every object.
        // Decoding stops rather than pushing past this; the affected object
        // skips a segment, which is recoverable, unlike an OOM - a headset that
        // exhausts memory locks up hard enough that the app cannot be quit.
        //
        // Size it from the worst case, or objects stall against a full budget
        // permanently. Per object that is the active clip holding two 1-second
        // chunks across a boundary, plus one chunk each for the ready and queued
        // clips: 4 x 41.5 MB at res960. Nine objects need ~1.5 GB, so 1200 sat
        // right on the edge and any transient pushed it over.
        public int textureMemoryBudgetMb = 1800;
        // How many geometry frames a playing clip keeps resident. Cached entries
        // are read forwards one frame at a time, so a segment costs a window
        // rather than all sixty frames: at res960 that is ~15 MB per object
        // instead of ~55 MB, and it no longer grows with buffer depth. The window
        // has to cover the read latency, and the flash is busiest exactly when
        // nine objects are also decoding, so 16 frames (533 ms) rather than the
        // 12 that underran at chunk boundaries.
        public int geometryWindowFrames = 16;
        // How far ahead of a texture chunk boundary the next chunk starts
        // decoding. A full chunk (30 frames) means "as soon as this one starts
        // playing", which is the useful setting: every object crosses its
        // boundary on the same clock tick and they contend for the same decode
        // workers, while the next segment is preparing on those workers too, so
        // a half-second margin was routinely missed. The cost is the active clip
        // holding two chunks instead of one, which textureMemoryBudgetMb covers.
        //
        // 30 is also the ceiling: it already means "the instant this clip
        // starts", so raising it does nothing. Lead beyond one second comes from
        // the renderer prefetching the incoming clip's chunk while the current
        // one plays its last chunk, not from this number.
        public int textureChunkLeadFrames = 30;
        public float geometryCacheGb = 80f;
        // Enough parallelism to keep the link busy without the head-of-line
        // congestion and per-request overhead of dozens of simultaneous
        // transfers competing inside one segment window.
        public int downloadConcurrency = 12;
        public int maxInflightSegments = 2;
        // Requests are paced one segment per interval and each adds exactly one
        // segment of content, so the cushion is fixed at whatever it was when
        // playback started. Downloading a segment at its own playout tick
        // therefore leaves no jitter margin at all: at ~89% link utilization the
        // transfer occupies most of the interval and content lands a fraction of
        // a second before it is needed, so a single slow transfer becomes a
        // stall the paced loop can never make up.
        //
        // Holding playback back until this many segments are buffered runs the
        // pipeline that many segments ahead of playout, which is what a 2D live
        // player does by sitting a few segments behind the live edge. The cost
        // is viewpoint staleness: the ladder for a segment is solved this much
        // earlier relative to the moment it is displayed, so raising this trades
        // stall risk for weight accuracy. Keep the default at one segment for
        // low startup latency and the freshest possible initial viewpoint.
        public int startupBufferSegments = 1;
        public float initialBandwidthMbps = 340f;
        public int bandwidthProbeMb = 4;
        // Normal Quest runs use the startup bulk probe as a stable capacity
        // budget. Disable this only for controlled trace experiments where
        // media transfers must continuously update the estimate.
        public bool fullBandwidthMode = true;
        public bool groundTruthBandwidthMode;
        public string ablationVariant = "";
        public bool geometryTextureAdaptationEnabled = true;
        public bool globalAllocationEnabled = true;
        public bool objectSchedulingEnabled = true;
        public bool fastSwitchingEnabled = true;
        public bool frameBufferEnabled = true;
        // A segment selected at exactly the estimated capacity takes a whole
        // segment interval to arrive, so buffers can never recover from a
        // stall. Reserve headroom so each transfer lands early enough to
        // rebuild buffer level.
        //
        // This is this client's version of the shared budget multiplier
        // documented in vstream/config.py (VS4D_CLIENT_BUDGET_MULTIPLIER). The
        // resulting budget is reported to the server as bandwidthBudget so the
        // ladder keeps its published floor affordable; the JS client instead
        // reports its raw estimate and lets the server apply the multiplier.
        public float bandwidthSafetyFactor = 0.85f;
        // How many chunk decodes run at once. Decoders no longer stay open, so
        // this is not an instance ceiling any more - it is a throughput knob.
        //
        // Measured 2026-08-12, both directions. Concurrency does add aggregate
        // throughput, contradicting the old "one decode block" reasoning: it
        // scaled 82 -> 158 -> 248 -> 302 frames/s from one slot to four. But it
        // tops out there. Eight slots reached 318 frames/s, i.e. one extra slot
        // past four buys about a quarter of a slot, and the cost is steep:
        //
        //  - CPU. open/cfg/free do no pixel work and inflated 2-2.6x (cfg 38 ->
        //    99 ms) at eight slots, because eight decode threads plus four Draco
        //    workers plus Unity's main and render threads oversubscribe eight
        //    cores. Unity's own frame rate fell 25.6 -> 23.7 fps.
        //  - Memory. Each in-flight decode holds its chunk twice, so eight slots
        //    put ~664 MB of unbudgeted transient on top of resident textures and
        //    the app was force-killed. See ConfigureWorkers in
        //    TextureChunkDecoder for why that transient is not accounted for.
        //
        // Four is the knee and the safe setting. Five or six is worth revisiting
        // only once the decode writes straight into its managed buffer.
        public int maxVideoDecoders = 4;
        // Draco decoding is the headset's real bottleneck on a geometry cache
        // miss. 0 leaves it at processorCount - 4 so Unity's main and render
        // threads keep their cores; the workers run below normal priority.
        public int geometryDecoderThreads = 0;
        // Shared-storage root for the decoded geometry cache. Application
        // .persistentDataPath is app-scoped, so Android deletes it whenever the
        // package is uninstalled and ~38 GB of decode work has to be redone.
        // This path is outside the package sandbox and survives reinstalls;
        // clearing it is then a deliberate act. Empty falls back to
        // persistentDataPath.
        public string geometryCacheRoot = "/sdcard/Vs4dQuest/decoded-geometry-cache";
        // Frame rate requested of the hardware decoder, in frames/second.
        // Configured from the extractor's track format alone the component paces
        // itself against the stream's declared 30 fps; 32767 is Short.MAX_VALUE,
        // which Android's offline decoding path uses to mean "as fast as you
        // can". 0 leaves the key unset, i.e. the pre-2026-08-12 behaviour.
        public int videoOperatingRate = 32767;
        // MediaCodec priority: 0 realtime, 1 best effort, -1 to leave unset.
        //
        // Best effort is what lifts the rate cap, but it also tells the codec
        // service this instance has no deadline - with several instances open at
        // once that may be read as licence to throttle them. Separable from
        // videoOperatingRate on purpose: the two shipped together on 2026-08-12
        // and per-frame time got worse, which nothing measured so far can
        // attribute to one or the other.
        public int videoPriority = 1;
        // Camera calibration translations are millimetres, while the current
        // ORBIT Draco geometry and startup OBJ assets are already metres.
        public float worldScale = 0.001f;
        public float geometryScale = 1f;
        // ORBIT ladder requests are made ahead of presentation. Predict the
        // camera pose at that horizon; disabling this restores live-pose input.
        public bool viewportPredictionEnabled = true;
        public float viewportHistoryWindowSec = 0.5f;
        public float viewportPredictionWindowSec = 0.5f;
        public float viewportSampleRateHz = 36f;
        public bool viewportTraceEnabled = true;
        // Freeze already-playable ORBIT mesh objects only while both live and
        // predicted bounds are outside the expanded frustum or beyond range.
        public bool orbitViewCullingEnabled = true;
        public float orbitCullMaxDistanceMetres = 20f;
        public float orbitCullFovMarginDegrees = 5f;
        public string scene = "";
        public string[] sceneObjects = Array.Empty<string>();
        public string skybox = "";
        public string studyTrial = "";
        public string studyMethod = "";
        public string participantId = "";
        public int studyTrialIndex;
        public int studyTotalTrials;
        public string studyProtocolVersion = "";
        public float plannedDurationSeconds;
        public int sessionWindowFps;
        public bool studyReady = true;
        public bool offlineBenchmarkMode;
        public bool visualBaselineStreamingMode;
        public string offlineTrajectoryBroadcastId = "";

        /// <summary>
        /// Shared-storage override, layered over the values baked into the APK.
        ///
        /// Resources are build-time assets, so before this existed every knob
        /// here cost a Unity rebuild and a redeploy to change. That is how a run
        /// meant to measure four decode slots was actually recorded at eight: the
        /// JSON in the project said four and the installed APK said eight, and
        /// the one log line that would have caught it is written during startup
        /// before the broadcast exists, so it lands in no run's log at all.
        /// </summary>
        public const string OverridePath = "/sdcard/Vs4dQuest/quest-client.json";

        /// <summary>
        /// What actually took effect, and where each part came from. Logged once
        /// the relay is live rather than at startup, so it appears in the run's
        /// own log next to the measurements it explains.
        /// </summary>
        public string Provenance { get; private set; } = "defaults";

        public string NormalizedPipeline => NormalizePipeline(pipeline);
        public bool IsMeshReduce => NormalizedPipeline == "meshreduce";
        public bool IsBaseline => NormalizedPipeline != "mesh" && !IsMeshReduce;
        public bool IsVega => NormalizedPipeline == "vega";
        public bool IsNeVo => NormalizedPipeline == "nevo";
        public bool IsOfflineVisualBaseline => IsVega || IsNeVo;
        public bool IsTcpBaseline => IsBaseline && !IsOfflineVisualBaseline;
        public string NormalizedDisplayMode => NormalizeDisplayMode(displayMode);

        public bool HttpUsesBaselineEndpoint
        {
            get
            {
                return IsBaseline
                       && Uri.TryCreate(serverUrl, UriKind.Absolute, out var endpoint)
                       && endpoint.Port == baselinePort
                       && string.Equals(endpoint.Host, baselineHost,
                           StringComparison.OrdinalIgnoreCase);
            }
        }

        public static string NormalizeDisplayMode(string value)
        {
            var normalized = (value ?? "auto").Trim().ToLowerInvariant();
            if (normalized != "auto" && normalized != "xr" && normalized != "flatscreen")
                throw new ArgumentException($"Unknown display mode '{value}'");
            return normalized;
        }

        /// <summary>
        /// Whether this run drives a flat screen rather than a headset.
        ///
        /// In "auto" the answer is not available on the first frame: OpenXR can
        /// take a moment to bring a device up, and concluding "no headset" that
        /// early would drop a Quest into the touch client. Auto therefore only
        /// commits to flat-screen once the grace period has passed with no
        /// active XR device.
        /// </summary>
        public static bool ResolveFlatscreen(string displayMode, bool xrDeviceActive,
            bool graceElapsed) => NormalizeDisplayMode(displayMode) switch
        {
            "xr" => false,
            "flatscreen" => true,
            _ => !xrDeviceActive && graceElapsed,
        };

        public static string NormalizePipeline(string value)
        {
            var normalized = (value ?? "mesh").Trim().ToLowerInvariant();
            if (normalized != "mesh" && normalized != "meshreduce" && normalized != "metastream"
                && normalized != "deltastream" && normalized != "vivo"
                && normalized != "nava" && normalized != "livo"
                && normalized != "vega" && normalized != "nevo")
                throw new ArgumentException($"Unknown pipeline '{value}'");
            return normalized;
        }

        public static QuestClientConfig Load()
        {
            var config = new QuestClientConfig();
            var defaults = Resources.Load<TextAsset>("quest-client");
            if (defaults != null) JsonUtility.FromJsonOverwrite(defaults.text, config);
            config.Provenance = defaults != null ? "Resources/quest-client.json" : "defaults";
            config.ApplyOverrideFile();
            var savedUrl = PlayerPrefs.GetString("vs4d.serverUrl", "").Trim();
            if (!string.IsNullOrEmpty(savedUrl)) config.serverUrl = savedUrl;
            config.serverUrl = config.serverUrl.Trim().TrimEnd('/');
            config.pipeline = config.NormalizedPipeline;
            config.displayMode = config.NormalizedDisplayMode;
            if (config.IsMeshReduce) config.objectSchedulingEnabled = false;
            if (config.baselinePort <= 0 || config.baselinePort > 65535)
                throw new ArgumentOutOfRangeException(nameof(config.baselinePort));
            config.maxBaselineReceiveBufferBytes = Math.Max(1024 * 1024,
                config.maxBaselineReceiveBufferBytes);
            return config;
        }

        public void ApplyServerLaunchProfile(QuestLaunchProfile profile)
        {
            if (profile == null)
                throw new ArgumentNullException(nameof(profile));

            pipeline = NormalizePipeline(profile.pipeline);
            fullBandwidthMode = profile.fullBandwidthMode;
            groundTruthBandwidthMode = profile.groundTruthBandwidthMode;
            if (groundTruthBandwidthMode && pipeline != "mesh")
                throw new ArgumentException(
                    "ground-truth bandwidth mode is only supported by mesh");
            ablationVariant = (profile.ablationVariant ?? "").Trim();
            geometryTextureAdaptationEnabled =
                profile.geometryTextureAdaptationEnabled;
            globalAllocationEnabled = profile.globalAllocationEnabled;
            objectSchedulingEnabled = !IsMeshReduce && profile.objectSchedulingEnabled;
            fastSwitchingEnabled = profile.fastSwitchingEnabled;
            frameBufferEnabled = profile.frameBufferEnabled;
            viewportPredictionEnabled = profile.viewportPredictionEnabled;
            viewportHistoryWindowSec = Math.Max(0.05f,
                profile.viewportHistoryWindowSec);
            viewportPredictionWindowSec = Math.Max(0f,
                profile.viewportPredictionWindowSec);
            viewportSampleRateHz = Math.Max(1f, profile.viewportSampleRateHz);
            viewportTraceEnabled = profile.viewportTraceEnabled;
            orbitViewCullingEnabled = profile.orbitViewCullingEnabled;
            orbitCullMaxDistanceMetres = Math.Max(0.1f,
                profile.orbitCullMaxDistanceMetres);
            orbitCullFovMarginDegrees = Math.Max(0f,
                profile.orbitCullFovMarginDegrees);
            scene = (profile.scene ?? "").Trim();
            sceneObjects = profile.sceneObjects ?? Array.Empty<string>();
            skybox = (profile.skybox ?? "").Trim();
            studyTrial = (profile.studyTrial ?? "").Trim();
            studyMethod = (profile.studyMethod ?? "").Trim();
            participantId = (profile.participantId ?? "").Trim();
            studyTrialIndex = Math.Max(0, profile.studyTrialIndex);
            studyTotalTrials = Math.Max(0, profile.studyTotalTrials);
            studyProtocolVersion = (profile.studyProtocolVersion ?? "").Trim();
            plannedDurationSeconds = Math.Max(0, profile.plannedDurationSeconds);
            sessionWindowFps = Math.Max(0, profile.sessionWindowFps);
            studyReady = profile.studyReady;
            offlineBenchmarkMode = profile.offlineBenchmarkMode;
            visualBaselineStreamingMode = profile.visualBaselineStreamingMode;
            offlineTrajectoryBroadcastId =
                (profile.offlineTrajectoryBroadcastId ?? "").Trim();
            if (IsBaseline)
            {
                baselineHost = (profile.baselineHost ?? "").Trim();
                if (string.IsNullOrEmpty(baselineHost))
                    throw new ArgumentException(
                        "The server launch profile did not provide baselineHost");
                if (profile.baselinePort <= 0 || profile.baselinePort > 65535)
                    throw new ArgumentOutOfRangeException(nameof(profile.baselinePort));
                baselinePort = profile.baselinePort;
                baselineDatasetManifest = profile.baselineDatasetManifest ?? "";
                baselineTileCatalog = profile.baselineTileCatalog ?? "";
                baselineConnectionTimeoutSeconds = Math.Max(0.1f,
                    profile.baselineConnectionTimeoutSeconds);
                baselineAbrBandwidthMbps = Math.Max(0.001f,
                    profile.baselineAbrBandwidthMbps);
                pointSplatSize = Math.Max(0.00001f, profile.pointSplatSize);
                maxBaselineReceiveBufferBytes = Math.Max(1024 * 1024,
                    profile.maxBaselineReceiveBufferBytes);
            }
            Provenance += $" + server launch ({profile.source ?? "server"})";
        }

        /// <summary>
        /// Applies <see cref="OverridePath"/> if it is present. Absent is the
        /// normal case, and a malformed file must not stop the app starting -
        /// this is a diagnostic knob, so it fails back to the baked values and
        /// says so in <see cref="Provenance"/>.
        /// </summary>
        void ApplyOverrideFile()
        {
            try
            {
                if (!File.Exists(OverridePath)) return;
                var text = File.ReadAllText(OverridePath);
                if (string.IsNullOrWhiteSpace(text)) return;
                // Overwrite leaves any field the file omits at its baked value,
                // so an override can name one knob without restating the rest.
                JsonUtility.FromJsonOverwrite(text, this);
                Provenance += $" + {OverridePath} ({text.Length} bytes)";
            }
            catch (Exception error)
            {
                Provenance += $" (override at {OverridePath} ignored: {error.Message})";
            }
        }

        public void SaveServerUrl(string value)
        {
            serverUrl = value.Trim().TrimEnd('/');
            PlayerPrefs.SetString("vs4d.serverUrl", serverUrl);
            PlayerPrefs.Save();
        }
    }
}
