using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;
using Unity.Collections;
using UnityEngine.Rendering;

namespace Vs4d.Quest
{
    public sealed class PresentedObject
    {
        public string State;
        public string RepId;
        public int? MediaSegmentId;
        public int? ManifestT;
        public int? ManifestSourceSegment;
        public int? SourceStartNumber;
        public int? AbsoluteSourceFrame;
        /// <summary>Frame the decoder actually delivered. Lags PlaybackFrame.</summary>
        public int? SourceFrame;
        /// <summary>Where the wall clock says playback should be. The temporal
        /// part being demanded is chosen from this, not from SourceFrame, so
        /// only this tells you which part a stalled object is waiting on.</summary>
        public int? PlaybackFrame;
        /// <summary>Temporal part being demanded, derived from PlaybackFrame.</summary>
        public int? Part;
        public string FreezeReason;

        public PresentedObject HeldAt(int dueFrame)
        {
            var held = (PresentedObject)MemberwiseClone();
            held.State = "frozen";
            held.PlaybackFrame = dueFrame;
            held.FreezeReason = "scene-wait";
            return held;
        }
    }

    public sealed class VolumetricRenderer : MonoBehaviour
    {
        const string ShaderResource = "Vs4dQuestUnlitTexture";
        readonly Dictionary<string, ObjectVisual> visuals = new();
        Dictionary<string, PresentedObject> lastCompleteScene = new();
        int lastSceneSegment = -1;
        int lastSceneFrame = -1;
        readonly object geometryBuildGate = new();
        readonly Dictionary<string, Task<List<PackedGeometryFrame>>> geometryBuilds = new();
        DecodedGeometryCache geometryCache;
        PriorityDecoderScheduler decoderScheduler;
        public Transform SceneRoot { get; private set; }
        public int VisualCount => visuals.Count;
        long residentTextureBytes;
        long textureBudgetBytes = 1_200_000_000;
        readonly object textureBudgetGate = new();
        int geometryWindowFrames = 12;
        int textureChunkLeadFrames = 15;

        /// <summary>
        /// Where deferred texture chunks wait to be decoded. Not the geometry
        /// cache: these are transient, deleted as their clips retire, and must
        /// never be confused with the warmed entries.
        ///
        /// Resolved once on the main thread. Application.temporaryCachePath is
        /// not safe to touch from a worker, and Prepare stashes chunks after an
        /// await, so it can be running on one.
        /// </summary>
        static string chunkScratchRoot;

        /// <summary>
        /// Where deferred chunks are stashed. Exposed so the decode benchmark can
        /// stage its probe files on the same storage the streaming path uses -
        /// measuring decode off a different filesystem would fold a different
        /// read cost into the numbers.
        /// </summary>
        public string ChunkScratchRoot => chunkScratchRoot;

        float geometryCacheGbSetting;
        float geometryScaleSetting;
        string sharedGeometryRootSetting;

        /// <summary>True once Initialize has built the caches.</summary>
        public bool GeometryCacheReady => geometryCache != null;

        /// <summary>
        /// True when the decoded geometry cache resolved to the configured
        /// shared-storage root, which is where the pre-warmed entries live.
        /// False means it fell back to app-scoped storage because All-files
        /// access was not granted when the cache was built.
        /// </summary>
        public bool GeometryCacheOnSharedStorage =>
            geometryCache != null && !string.IsNullOrWhiteSpace(sharedGeometryRootSetting)
            && geometryCache.Root.StartsWith(sharedGeometryRootSetting.Trim(),
                StringComparison.Ordinal);

        /// <summary>
        /// Re-resolves the decoded geometry cache root. All-files access is
        /// granted from a system settings screen while the app is already
        /// running, and the root is chosen once at startup, so without this the
        /// pre-warmed shared cache only became visible after a relaunch. Only
        /// safe between runs, when no decode is in flight. Returns true when the
        /// root actually moved.
        /// </summary>
        public bool RebindGeometryCache()
        {
            if (geometryCache == null) return false;
            var rebound = new DecodedGeometryCache(geometryCacheGbSetting, geometryScaleSetting,
                rootOverride: null, sharedRoot: sharedGeometryRootSetting);
            if (string.Equals(rebound.Root, geometryCache.Root, StringComparison.Ordinal))
                return false;
            Debug.Log($"Quest decoded geometry cache rebound to {rebound.Root} "
                      + "without a relaunch");
            geometryCache = rebound;
            return true;
        }

        /// <summary>
        /// Reserves room for a decoded segment before it is decoded. Refusing
        /// here costs one object one segment; going over costs the whole app,
        /// because Android kills or wedges a process that exhausts memory and
        /// the headset then cannot even be quit.
        /// </summary>
        bool TryReserveTextureBytes(long bytes)
        {
            lock (textureBudgetGate)
            {
                if (residentTextureBytes + bytes > textureBudgetBytes) return false;
                residentTextureBytes += bytes;
                return true;
            }
        }

        public void ReleaseTextureBytes(long bytes)
        {
            if (bytes <= 0) return;
            lock (textureBudgetGate) residentTextureBytes = Math.Max(0, residentTextureBytes - bytes);
        }

        public long ResidentTextureBytes
        {
            get { lock (textureBudgetGate) return residentTextureBytes; }
        }

        public static bool IsPlausibleStreamBounds(Vector3 size) =>
            size.x >= 0 && size.y >= 0 && size.z >= 0
            && size.magnitude >= 0.05f && size.magnitude <= 100f;

        public static bool TryMapTextureFrame(int geometryFrameCount, int partCount,
            int part, long partFrame, out int geometryFrame)
        {
            geometryFrame = -1;
            if (geometryFrameCount <= 0 || partCount <= 0
                || part < 0 || part >= partCount || partFrame < 0) return false;
            var partStart = part * geometryFrameCount / partCount;
            var partEnd = (part + 1) * geometryFrameCount / partCount;
            var mapped = partStart + partFrame;
            if (mapped < partStart || mapped >= partEnd) return false;
            geometryFrame = (int)mapped;
            return true;
        }

        public static int AdvanceClipFrame(int currentFrame, int frameCount, int advance)
        {
            if (frameCount <= 0) return 0;
            return Math.Min(frameCount - 1,
                Math.Max(0, currentFrame) + Math.Max(1, advance));
        }

        /// <summary>
        /// Media is only valid in the source-time segment that selected it.
        /// Keeping this check explicit prevents a missing segment from
        /// compacting the rest of the presentation and manufacturing a frozen
        /// tail at the end of the trial.
        /// </summary>
        public static bool CanPresentSegment(int mediaSegment, int presentationSegment) =>
            mediaSegment == presentationSegment;

        public void Initialize(float geometryScale, float textureCacheGb, float geometryCacheGb,
            int maxVideoDecoders = 4, int geometryDecoderThreads = 0,
            string geometryCacheRoot = null, int textureMemoryBudgetMb = 1200,
            int geometryWindow = 12, int chunkLeadFrames = 15,
            int videoOperatingRate = 32767, int videoPriority = 1)
        {
            // textureCacheGb is now a decode-worker count rather than a disk
            // ceiling: chunks live in memory for as long as they are buffered
            // and are never written back out.
            TextureChunkDecoder.ConfigureWorkers(maxVideoDecoders);
            TextureChunkDecoder.ConfigureHints(videoOperatingRate, videoPriority);
            textureBudgetBytes = Math.Max(256, textureMemoryBudgetMb) * 1_000_000L;
            geometryWindowFrames = Mathf.Clamp(geometryWindow, 2, 60);
            textureChunkLeadFrames = Mathf.Clamp(chunkLeadFrames, 1, 30);
            ResetChunkScratch();
            geometryCacheGbSetting = geometryCacheGb;
            geometryScaleSetting = geometryScale;
            sharedGeometryRootSetting = geometryCacheRoot;
            geometryCache = new DecodedGeometryCache(geometryCacheGb, geometryScale,
                rootOverride: null, sharedRoot: geometryCacheRoot);
            // Leave cores for Unity's main and render threads. Six workers on an
            // eight-core headset saturated the CPU whenever the geometry cache
            // missed, and head tracking is on the main thread.
            var decoderWorkers = geometryDecoderThreads > 0
                ? Mathf.Clamp(geometryDecoderThreads, 1, 8)
                : Mathf.Clamp(SystemInfo.processorCount - 4, 2, 4);
            decoderScheduler = new PriorityDecoderScheduler(decoderWorkers, geometryScale);
            // Repeated from the first decode by TextureChunkDecoder, because this
            // line runs before the log relay has a broadcast to file it under and
            // therefore never reaches a run's own log.
            Debug.Log($"Quest Draco decoder workers: {decoderWorkers}; "
                      + $"texture decode {TextureChunkDecoder.DescribeSettings()}");
            SceneRoot = new GameObject("VolumetricSceneRoot").transform;
            // QuestBootstrap marks this component's GameObject DontDestroyOnLoad.
            // Keep the authored venue and streamed objects under that persistent
            // hierarchy rather than leaving SceneRoot attached to the scene.
            SceneRoot.SetParent(transform, false);
            if (Resources.Load<Shader>(ShaderResource) == null)
                throw new InvalidOperationException(
                    $"Resources/{ShaderResource}.shader is missing from the player build");
        }

        public bool HasGeometryCache(string objectName, string geometryCacheKey) =>
            geometryCache.Contains(objectName, geometryCacheKey);

        public GeometryCacheSnapshot GeometryCacheStatus(bool includeEntries = false) =>
            geometryCache.Snapshot(includeEntries);

        /// <summary>
        /// Opens the cached entry rather than loading it. A hit no longer costs
        /// 55 MB per object up front; the window pulls frames as playback needs
        /// them. Null still means a miss, so the Draco fallback is unchanged.
        /// </summary>
        public Task<GeometryFrameReader> PrefetchGeometry(
            string objectName, string geometryCacheKey) =>
            Task.Run(() => geometryCache.OpenReader(objectName, geometryCacheKey));

        /// <summary>
        /// Decodes one bundle and stores it, without staging anything for
        /// playback. Uses the same decoder and the same cache writer as a live
        /// segment, so a warmed entry is byte-identical to one produced during a
        /// run - otherwise the warm-up would populate keys nothing looks up.
        /// </summary>
        public async Task WarmGeometry(string objectName, string geometryCacheKey,
            GeometryBundleIndex bundle)
        {
            if (bundle == null || bundle.FrameCount == 0)
                throw new InvalidDataException(
                    $"warm-up bundle for {objectName}/{geometryCacheKey} is empty");
            // Lowest priority: a warm-up must never outrank a segment that is
            // waiting to be presented, in case a run is started mid-pass.
            var tasks = Enumerable.Range(0, bundle.FrameCount).Select(frame =>
                decoderScheduler.Decode(bundle, frame, double.MinValue,
                    $"warmup/{objectName}/{geometryCacheKey}/frame-{frame:D4}")).ToArray();
            var frames = (await Task.WhenAll(tasks)).ToList();
            await geometryCache.StoreAsync(objectName, geometryCacheKey, frames);
        }

        public async Task<PreparedClip> Prepare(string objectName, string sourceObjectName,
            string repId,
            string textureCacheKey, string geometryCacheKey,
            GeometryBundleIndex geometryBundle, IReadOnlyList<string> videoFiles,
            Task<GeometryFrameReader> prefetchedGeometry = null,
            double decodePriority = 0, int manifestT = -1,
            int manifestSourceSegment = -1, int sourceStartNumber = -1)
        {
            var cacheObjectName = string.IsNullOrWhiteSpace(sourceObjectName)
                ? objectName : sourceObjectName;
            var clip = new PreparedClip
            {
                ObjectName = objectName,
                RepresentationId = repId,
                CacheKey = textureCacheKey,
                GeometryCacheKey = geometryCacheKey,
                ManifestT = manifestT,
                ManifestSourceSegment = manifestSourceSegment,
                SourceStartNumber = sourceStartNumber,
                ReserveBytes = TryReserveTextureBytes,
                ReleaseBytes = ReleaseTextureBytes,
            };
            // Geometry is already decoded on disk, so a hit needs loading, not
            // decoding - but it is loaded the same way a decode would feed it,
            // one frame at a time into a window, so a cached object costs the
            // same resident memory as a streamed one.
            var reader = prefetchedGeometry != null
                ? await prefetchedGeometry
                : await Task.Run(() => geometryCache.OpenReader(
                    cacheObjectName, geometryCacheKey));
            if (reader != null)
            {
                var streamed = new StreamedGeometrySource(reader, geometryWindowFrames);
                clip.Geometry = streamed;
                // Fill the first window before the clip can be staged, so that
                // committing it is still a pointer move that cannot be late.
                await streamed.Advance(0);
                if (streamed.Peek(0) == null)
                    throw new InvalidDataException(
                        $"geometry window for {objectName}/{geometryCacheKey} produced no frames");
            }
            else
            {
                if (geometryBundle == null || geometryBundle.FrameCount == 0)
                    throw new InvalidDataException(
                        $"geometry cache miss for {objectName}/{geometryCacheKey} without downloaded Draco frames");
                var buildKey = $"{cacheObjectName}\n{geometryCacheKey}";
                Task<List<PackedGeometryFrame>> build;
                lock (geometryBuildGate)
                {
                    if (!geometryBuilds.TryGetValue(buildKey, out build))
                    {
                        build = DecodeAndCacheGeometry(cacheObjectName, geometryCacheKey,
                            buildKey, geometryBundle, decodePriority);
                        geometryBuilds[buildKey] = build;
                        _ = build.ContinueWith(completed =>
                        {
                            if (completed.IsFaulted || completed.IsCanceled)
                                RemoveGeometryBuild(buildKey, completed);
                        }, TaskScheduler.Default);
                    }
                    else
                    {
                        decoderScheduler.Promote(
                            $"{cacheObjectName}/{geometryCacheKey}/", decodePriority);
                        Debug.Log($"Quest sharing in-flight geometry decode: "
                                  + $"{cacheObjectName}/{geometryCacheKey}");
                    }
                }
                clip.Geometry = new MemoryGeometrySource(await build);
            }
            // Only the first chunk is decoded here. The rest are one-second units
            // that playback will not reach for at least a second, and decoding
            // them now is what made a segment cost two seconds of pixels per
            // object for its whole time in the buffer. Their MP4s are moved out
            // of the segment tree so the downloader can still delete it as a unit.
            var paths = videoFiles ?? Array.Empty<string>();
            for (var index = 0; index < paths.Count; index++)
            {
                var path = paths[index];
                if (string.IsNullOrEmpty(path)) continue;
                if (index > 0)
                {
                    var stashed = StashChunk(path, objectName, textureCacheKey, index);
                    // Only defer if the file survived being taken out of the
                    // segment tree. Deferring one we cannot reopen would freeze
                    // the object at the chunk boundary for good.
                    if (!string.IsNullOrEmpty(stashed))
                    {
                        clip.AddChunk(null, stashed);
                        continue;
                    }
                }
                var decoded = await TextureChunkDecoder.DecodeAsync(path, default);
                // Reserved after decoding because the size is only known then;
                // the transient chunk is dropped immediately if it does not fit.
                if (!TryReserveTextureBytes(decoded.ByteCount))
                {
                    ReleaseTextureBytes(clip.Release());
                    throw new InvalidOperationException(
                        $"texture budget exhausted: {ResidentTextureBytes / 1_000_000} MB resident, "
                        + $"{decoded.ByteCount / 1_000_000} MB more needed for {objectName}/{repId}. "
                        + "Raise textureMemoryBudgetMb or drop the top resolution rungs.");
                }
                clip.AddChunk(decoded, null);
            }
            if (clip.ChunkCount > 0)
            {
                Debug.Log($"Quest decoded {objectName}/{repId} textures: "
                          + $"1/{clip.ChunkCount} chunk(s) resident, "
                          + $"{clip.TextureBytes / 1_000_000.0:F1} MB, {clip.FirstChunkLayout}, "
                          + $"geometry {clip.GeometryBytes / 1_000_000.0:F1} MB, "
                          + $"budget {ResidentTextureBytes / 1_000_000} MB");
            }
            return clip;
        }

        /// <summary>
        /// Moves a deferred chunk's MP4 into scratch storage. The downloader
        /// deletes a segment's tree as soon as every object is prepared, so a
        /// chunk that has not been decoded yet has to be taken out of it first.
        /// This is a rename on the same filesystem, not a copy.
        /// </summary>
        static string StashChunk(string path, string objectName, string cacheKey, int index)
        {
            if (string.IsNullOrEmpty(chunkScratchRoot)) return null;
            try
            {
                var scratch = Path.Combine(chunkScratchRoot,
                    $"{Sanitize(objectName)}-{Sanitize(cacheKey)}-{index}-"
                    + $"{Guid.NewGuid():N}{Path.GetExtension(path)}");
                File.Move(path, scratch);
                return scratch;
            }
            catch (Exception error)
            {
                Debug.LogWarning($"Quest could not stash chunk {path}: {error.Message}");
                return null;
            }
        }

        static string Sanitize(string value) => new(value.Select(c =>
            char.IsLetterOrDigit(c) || c == '.' || c == '_' ? c : '-').ToArray());

        /// <summary>
        /// Clears anything a previous run left behind. Deferred chunks are
        /// deleted as their clips retire, but a crash between the two would
        /// otherwise leak them until the app is reinstalled.
        /// </summary>
        static void ResetChunkScratch()
        {
            try
            {
                chunkScratchRoot = Path.Combine(Application.temporaryCachePath,
                    "vs4d-pending-chunks");
                if (Directory.Exists(chunkScratchRoot))
                    Directory.Delete(chunkScratchRoot, true);
                Directory.CreateDirectory(chunkScratchRoot);
            }
            catch (Exception error)
            {
                chunkScratchRoot = null;
                Debug.LogWarning($"Quest chunk scratch reset: {error.Message}; "
                                 + "every texture chunk will be decoded up front");
            }
        }

        async Task<List<PackedGeometryFrame>> DecodeAndCacheGeometry(string objectName,
            string geometryCacheKey, string buildKey, GeometryBundleIndex geometryBundle,
            double decodePriority)
        {
            var tasks = Enumerable.Range(0, geometryBundle.FrameCount).Select(frame =>
                decoderScheduler.Decode(geometryBundle, frame, decodePriority,
                    $"{objectName}/{geometryCacheKey}/frame-{frame:D4}")).ToArray();
            var frames = (await Task.WhenAll(tasks)).ToList();
            // Cache persistence is not on the playback critical path. Keep the
            // completed build registered until the atomic cache write ends, so
            // a second logical segment requesting the same geometry reuses the
            // arrays instead of decoding all sixty frames again.
            var cacheWrite = geometryCache.StoreAsync(objectName, geometryCacheKey, frames);
            _ = cacheWrite.ContinueWith(completed =>
            {
                RemoveGeometryBuild(buildKey, null);
                if (completed.IsFaulted)
                {
                    Debug.LogWarning($"Quest geometry cache write "
                                     + $"{objectName}/{geometryCacheKey}: "
                                     + completed.Exception?.GetBaseException().Message);
                }
            }, TaskScheduler.Default);
            return frames;
        }

        void RemoveGeometryBuild(string key, Task completed)
        {
            lock (geometryBuildGate)
            {
                if (!geometryBuilds.TryGetValue(key, out var registered)) return;
                if (completed == null || ReferenceEquals(registered, completed))
                    geometryBuilds.Remove(key);
            }
        }

        // One completion source shared by every waiter, signalled once per Unity
        // frame. Task.Yield() re-posted an individual continuation per waiter per
        // frame, which is a busy-wait on the main thread for as long as a bank
        // takes to prepare.
        static TaskCompletionSource<bool> frameSignal;

        internal static Task NextFrame()
        {
            frameSignal ??= new TaskCompletionSource<bool>(
                TaskCreationOptions.RunContinuationsAsynchronously);
            return frameSignal.Task;
        }

        void LateUpdate()
        {
            var signal = frameSignal;
            if (signal == null) return;
            frameSignal = null;
            signal.TrySetResult(true);
        }

        void OnDestroy()
        {
            decoderScheduler?.Dispose();
            frameSignal?.TrySetResult(false);
            frameSignal = null;
        }

        sealed class PriorityDecoderScheduler : IDisposable
        {
            readonly object gate = new();
            readonly List<DecodeWork> pending = new();
            readonly SemaphoreSlim available = new(0);
            readonly CancellationTokenSource cancellation = new();
            readonly Thread[] workers;
            readonly float geometryScale;
            long sequence;

            public PriorityDecoderScheduler(int workerCount, float scale)
            {
                geometryScale = scale;
                // Dedicated below-normal threads, not the thread pool. Draco
                // decoding is long synchronous CPU work: on the pool it starved
                // the pool's other users (every file operation queued behind it)
                // and ran at the same priority as Unity's main and render
                // threads, which is why head tracking stopped responding.
                workers = Enumerable.Range(0, workerCount).Select(index =>
                {
                    var worker = new Thread(WorkerLoop)
                    {
                        IsBackground = true,
                        Name = $"Vs4dDracoDecoder{index:D2}",
                        Priority = System.Threading.ThreadPriority.BelowNormal,
                    };
                    worker.Start();
                    return worker;
                }).ToArray();
            }

            public Task<PackedGeometryFrame> Decode(GeometryBundleIndex bundle, int frame,
                double priority, string label)
            {
                var completion = new TaskCompletionSource<PackedGeometryFrame>(
                    TaskCreationOptions.RunContinuationsAsynchronously);
                lock (gate)
                {
                    if (cancellation.IsCancellationRequested)
                    {
                        completion.TrySetCanceled();
                        return completion.Task;
                    }
                    pending.Add(new DecodeWork(bundle, frame, priority, sequence++, label,
                        completion));
                }
                available.Release();
                return completion.Task;
            }

            public void Promote(string labelPrefix, double priority)
            {
                lock (gate)
                    foreach (var work in pending)
                        if (work.Label.StartsWith(labelPrefix, StringComparison.Ordinal)
                            && priority > work.Priority)
                            work.Priority = priority;
            }

            void WorkerLoop()
            {
                while (!cancellation.IsCancellationRequested)
                {
                    try { available.Wait(cancellation.Token); }
                    catch (OperationCanceledException) { return; }
                    catch (ObjectDisposedException) { return; }
                    DecodeWork work = null;
                    lock (gate)
                    {
                        if (pending.Count > 0)
                        {
                            var best = 0;
                            for (var i = 1; i < pending.Count; i++)
                                if (pending[i].Priority > pending[best].Priority
                                    || pending[i].Priority == pending[best].Priority
                                    && pending[i].Sequence < pending[best].Sequence)
                                    best = i;
                            work = pending[best];
                            pending.RemoveAt(best);
                        }
                    }
                    if (work == null) continue;
                    try
                    {
                        // Read this frame only, at the moment it is decoded.
                        var decoded = DracoDecoder.Decode(
                            work.Bundle.ReadFrame(work.Frame), geometryScale);
                        work.Completion.TrySetResult(PackedGeometryFrame.FromDecoded(decoded));
                    }
                    catch (Exception error)
                    {
                        Debug.LogWarning($"Quest Draco decode {work.Label}: {error.Message}");
                        work.Completion.TrySetException(error);
                    }
                }
            }

            public void Dispose()
            {
                cancellation.Cancel();
                lock (gate)
                {
                    foreach (var work in pending) work.Completion.TrySetCanceled();
                    pending.Clear();
                }
                // Worker tasks observe cancellation asynchronously. Do not
                // dispose their wait handle/token out from under them here.
            }

            sealed class DecodeWork
            {
                public readonly GeometryBundleIndex Bundle;
                public readonly int Frame;
                public readonly string Label;
                public double Priority;
                public readonly long Sequence;
                public readonly TaskCompletionSource<PackedGeometryFrame> Completion;

                public DecodeWork(GeometryBundleIndex bundle, int frame, double priority,
                    long sequence, string label,
                    TaskCompletionSource<PackedGeometryFrame> completion)
                {
                    Bundle = bundle;
                    Frame = frame;
                    Priority = priority;
                    Sequence = sequence;
                    Label = label;
                    Completion = completion;
                }
            }
        }

        public Task<bool> StageAsync(PreparedClip clip, int segmentId)
        {
            if (!visuals.TryGetValue(clip.ObjectName, out var visual))
            {
                visual = new ObjectVisual(clip.ObjectName, SceneRoot, ReleaseTextureBytes,
                    textureChunkLeadFrames);
                visuals[clip.ObjectName] = visual;
            }
            return Task.FromResult(visual.Enqueue(clip, segmentId));
        }

        public Task<bool> StageWarmAsync(PreparedClip clip, int segmentId)
        {
            if (!visuals.TryGetValue(clip.ObjectName, out var visual))
            {
                visual = new ObjectVisual(clip.ObjectName, SceneRoot, ReleaseTextureBytes,
                    textureChunkLeadFrames);
                visuals[clip.ObjectName] = visual;
            }
            return Task.FromResult(visual.EnqueueWarm(clip, segmentId));
        }

        public bool HasStagedClip(string objectName, int segmentId) =>
            visuals.TryGetValue(objectName, out var visual)
            && visual.HasStagedClip(segmentId);

        public bool HasActiveClip(string objectName, int segmentId) =>
            visuals.TryGetValue(objectName, out var visual)
            && visual.HasActiveClipFor(segmentId);

        public Task<bool> PrimeRecoveredFrameAsync(string objectName, int segmentId, int frame)
        {
            return visuals.TryGetValue(objectName, out var visual)
                ? visual.PrimeRecoveredFrameAsync(segmentId, frame)
                : Task.FromResult(false);
        }

        public bool ActivateRecoveredFrame(string objectName, int segmentId, int frame) =>
            visuals.TryGetValue(objectName, out var visual)
            && visual.ActivateRecoveredFrame(segmentId, frame);

        public bool TryGetObjectBounds(string objectName, out Bounds bounds)
        {
            bounds = default;
            return visuals.TryGetValue(objectName, out var visual)
                   && visual.TryGetBounds(out bounds);
        }

        /// <summary>
        /// Takes every streamed object off the stage and gives its geometry and
        /// texture back.
        ///
        /// Nothing retires a visual when a run ends, so the last frame of a
        /// finished run stays on screen. That is invisible in a single-run
        /// session and wrong in a back-to-back one: the user study plays four
        /// conditions without leaving the app, and the previous condition's
        /// frozen performers would otherwise still be standing there while the
        /// next one connects - opaque meshes that also depth-occlude a baseline
        /// condition's point splats for its whole trial.
        /// </summary>
        public void ClearPresentedObjects()
        {
            lastCompleteScene.Clear();
            lastSceneSegment = lastSceneFrame = -1;
            if (visuals.Count == 0) return;
            var count = visuals.Count;
            foreach (var visual in visuals.Values) visual.Dispose();
            visuals.Clear();
            Debug.Log($"Quest cleared {count} streamed object(s) from the previous "
                      + $"run; texture budget {ResidentTextureBytes / 1_000_000} MB resident");
        }

        public Dictionary<string, PresentedObject> PresentScene(int dueSegment, int dueFrame,
            int framesPerSegment, IReadOnlyDictionary<string, ObjectBuffer> buffers,
            IReadOnlyCollection<string> sceneObjects)
        {
            IEnumerable<string> names = sceneObjects != null && sceneObjects.Count > 0
                ? sceneObjects : buffers.Keys;
            // Inspect every performer's decoded geometry and texture before changing any
            // visible mesh. All uploads then run together on Unity's main thread.
            var completeLayout = names.Any() && names.All(visuals.ContainsKey);
            if (completeLayout)
            {
                for (var seg = dueSegment; seg >= Math.Max(0, Math.Max(lastSceneSegment, dueSegment - 1)); --seg)
                {
                    var first = seg == lastSceneSegment ? lastSceneFrame + 1 : 0;
                    var last = seg == dueSegment ? dueFrame : framesPerSegment - 1;
                    for (var frame = last; frame >= first; --frame)
                    {
                        if (!names.All(n => visuals[n].SceneFrameReady(seg, frame))) continue;
                        lastCompleteScene = Present(seg, frame, buffers);
                        lastSceneSegment = seg;
                        lastSceneFrame = frame;
                        return lastCompleteScene;
                    }
                }
            }
            // Keep decoding toward the deadline even if another performer is missing.
            // The last uploaded geometry and textures remain visible during this wait.
            foreach (var name in names)
                if (visuals.TryGetValue(name, out var visual))
                    visual.RequestSceneFrame(dueSegment, dueFrame);
            return names.ToDictionary(n => n, n => lastCompleteScene.TryGetValue(n, out var old)
                ? old.HeldAt(dueFrame) : new PresentedObject { State = "missing", FreezeReason = "scene-wait" });
        }

        public Dictionary<string, PresentedObject> Present(int presentationSegment,
            int presentationFrame,
            IReadOnlyDictionary<string, ObjectBuffer> buffers)
        {
            var names = new HashSet<string>(visuals.Keys);
            foreach (var name in buffers.Keys) names.Add(name);
            var result = new Dictionary<string, PresentedObject>();
            foreach (var name in names)
            {
                visuals.TryGetValue(name, out var visual);
                buffers.TryGetValue(name, out var buffer);
                if (visual == null)
                {
                    result[name] = buffer?.FrozenByPolicy == true
                        ? new PresentedObject { State = "frozen", FreezeReason = "policy" }
                        : new PresentedObject { State = "missing" };
                    continue;
                }
                result[name] = visual.Present(presentationSegment, presentationFrame,
                    buffer != null && buffer.FrozenByPolicy ? "policy" : "starved");
                if (visual.HasActiveClip)
                {
                    var startup = GetComponent<StartupEnvironment>();
                    // The prepared stream visual starts inactive. Hide its
                    // representative preview before enabling it, in the same
                    // Unity frame, so preparation can never draw both objects.
                    if (startup != null) startup.HidePreview(name);
                    visual.SetVisible(true);
                }
            }
            return result;
        }

        sealed class ObjectVisual
        {
            readonly Mesh mesh;
            readonly GameObject visualObject;
            readonly Material material;
            readonly string objectName;
            readonly BoxCollider boundsCollider;
            static readonly VertexAttributeDescriptor[] PackedVertexLayout =
            {
                new(VertexAttribute.Position, VertexAttributeFormat.UNorm16, 4, 0),
                new(VertexAttribute.TexCoord0, VertexAttributeFormat.UNorm16, 2, 0),
            };
            const MeshUpdateFlags UploadFlags = MeshUpdateFlags.DontRecalculateBounds
                                                | MeshUpdateFlags.DontValidateIndices;
            // One queued clip plus the ready and active clips is the tested
            // headset memory bound. Timeline-aware activation and request
            // pacing prevent startup delay from overflowing this queue.
            const int MaxQueuedClips = 1;
            readonly Action<long> releaseTextureBytes;
            readonly int chunkLeadFrames;
            PreparedClip clip;
            PreparedClip readyClip;
            int readySegmentId;
            readonly SortedDictionary<int, PreparedClip> queued = new();
            int segmentId;
            int playbackFrame;
            int presentedFrame = -1;
            int lastPresentationSegment = -1;
            // NV12 arrives as two planes, so it is uploaded as two textures and
            // recombined in the shader. Only the frame on screen is ever
            // resident on the GPU: the buffered chunks stay in system memory at
            // 1.5 bytes per pixel instead of 4.
            Texture2D lumaTexture;
            Texture2D chromaTexture;
            DecodedTextureChunk uploadedChunk;
            int uploadedChunkFrame = -1;

            public bool HasActiveClip => clip != null;
            public bool HasActiveClipFor(int logicalSegment) =>
                clip != null && segmentId == logicalSegment;

            public bool TryGetBounds(out Bounds bounds)
            {
                bounds = mesh.bounds;
                return mesh.vertexCount > 0;
            }

            public ObjectVisual(string name, Transform parent, Action<long> releaseTextureBytes,
                int chunkLeadFrames = 15)
            {
                this.releaseTextureBytes = releaseTextureBytes;
                this.chunkLeadFrames = chunkLeadFrames;
                objectName = name;
                var go = new GameObject(name);
                visualObject = go;
                go.transform.SetParent(parent, false);
                var filter = go.AddComponent<MeshFilter>();
                var renderer = go.AddComponent<MeshRenderer>();
                mesh = new Mesh { name = $"{name}-stream" };
                mesh.MarkDynamic();
                filter.sharedMesh = mesh;
                boundsCollider = go.AddComponent<BoxCollider>();
                boundsCollider.enabled = false;
                var body = go.AddComponent<Rigidbody>();
                body.isKinematic = true;
                body.useGravity = false;
                var shader = Resources.Load<Shader>(ShaderResource);
                if (shader == null)
                    throw new InvalidOperationException(
                        $"Resources/{ShaderResource}.shader is missing from the player build");
                material = new Material(shader) { mainTexture = Texture2D.whiteTexture };
                material.SetFloat("_UsePackedGeometry", 1f);
                renderer.sharedMaterial = material;
                // Preparation can happen seconds before the participant starts
                // the rated clip. The startup preview remains the sole visible
                // object until Present performs the atomic swap above.
                go.SetActive(false);
            }

            public void SetVisible(bool visible)
            {
                if (visualObject != null && visualObject.activeSelf != visible)
                    visualObject.SetActive(visible);
            }

            // The bank starts empty. Nine objects with two temporal parts each
            // used to hold eighteen simultaneous MediaCodec instances even
            // though only one part per object is ever on screen, which exceeded
            // what Quest's video decoder can sustain.

            /// <summary>
            /// Puts one decoded frame on the GPU. The chunk already holds the
            /// pixels, so this is two buffer copies and nothing else - no
            /// decoder to open, nothing to wait on, and no way for a chunk
            /// boundary to stall.
            /// </summary>
            void UploadTexture(PreparedClip value, int frame)
            {
                if (!value.TryResolve(frame, out var chunk, out var chunkFrame)) return;
                if (ReferenceEquals(chunk, uploadedChunk) && chunkFrame == uploadedChunkFrame) return;
                if (lumaTexture == null || lumaTexture.width != chunk.Width
                    || lumaTexture.height != chunk.Height)
                {
                    if (lumaTexture != null) UnityEngine.Object.Destroy(lumaTexture);
                    if (chromaTexture != null) UnityEngine.Object.Destroy(chromaTexture);
                    // Sized from the decoded chunk, so each object renders at the
                    // resolution its representation actually carries rather than
                    // a fixed target that silently discarded the difference.
                    // linear: true - these planes are YUV samples, not colour.
                    // Letting Unity apply sRGB decode to them corrupts the
                    // conversion in the shader.
                    lumaTexture = new Texture2D(chunk.Width, chunk.Height, TextureFormat.R8,
                        false, true)
                    {
                        name = $"{objectName}-luma", wrapMode = TextureWrapMode.Clamp,
                    };
                    chromaTexture = new Texture2D(chunk.Width / 2, chunk.Height / 2,
                        TextureFormat.RG16, false, true)
                    {
                        name = $"{objectName}-chroma", wrapMode = TextureWrapMode.Clamp,
                    };
                    material.SetTexture("_YTex", lumaTexture);
                    material.SetTexture("_UVTex", chromaTexture);
                    material.SetFloat("_UseYuv", 1f);
                }
                var luma = lumaTexture.GetRawTextureData<byte>();
                NativeArray<byte>.Copy(chunk.Nv12, chunk.LumaOffset(chunkFrame), luma, 0,
                    chunk.LumaBytes);
                lumaTexture.Apply(false, false);
                var chroma = chromaTexture.GetRawTextureData<byte>();
                NativeArray<byte>.Copy(chunk.Nv12, chunk.ChromaOffset(chunkFrame), chroma, 0,
                    chunk.ChromaBytes);
                chromaTexture.Apply(false, false);
                uploadedChunk = chunk;
                uploadedChunkFrame = chunkFrame;
            }

            public bool Enqueue(PreparedClip value, int logicalSegment)
            {
                if (!ValidateIncoming(value, logicalSegment)) return false;
                queued[logicalSegment] = value;
                var retained = true;
                // Each queued clip pins a geometry window and its resident
                // texture chunks, so a backlog is expensive as well as stale.
                while (queued.Count > MaxQueuedClips)
                {
                    // Preserve the nearest deadline. A later transfer can
                    // finish before an older one; dropping the older clip here
                    // creates a hole, while dropping the farthest clip merely
                    // gives that future request another chance to arrive.
                    var farthest = queued.Last();
                    queued.Remove(farthest.Key);
                    if (ReferenceEquals(farthest.Value, value)) retained = false;
                    releaseTextureBytes?.Invoke(farthest.Value.Release());
                    Debug.LogWarning($"Quest dropped far-future {objectName} "
                                     + $"segment {farthest.Key}");
                }
                if (!retained) return false;
                Debug.Log($"Quest queued {objectName} segment {logicalSegment}: "
                          + $"depth={queued.Count}, frames={value.FrameCount}, "
                          + $"textures={value.TextureBytes / 1_000_000.0:F1} MB");
                StageNext();
                return true;
            }

            public bool EnqueueWarm(PreparedClip value, int logicalSegment)
            {
                if (!ValidateIncoming(value, logicalSegment)) return false;
                // A frozen object never consumes its ready clip. Retaining the
                // first one made a long-culled object warm on paper but many
                // logical segments stale in practice. Warm staging is a latest-
                // only mailbox: active stays on screen, every hidden predecessor
                // is retired, and this segment becomes the recovery target.
                if (readyClip != null) releaseTextureBytes?.Invoke(readyClip.Release());
                foreach (var stale in queued.Values)
                    releaseTextureBytes?.Invoke(stale.Release());
                queued.Clear();
                readyClip = value;
                readySegmentId = logicalSegment;
                Debug.Log($"Quest warmed {objectName} segment {logicalSegment}: "
                          + $"frames={value.FrameCount}, "
                          + $"textures={value.TextureBytes / 1_000_000.0:F1} MB");
                return true;
            }

            bool ValidateIncoming(PreparedClip value, int logicalSegment)
            {
                // With source-time activation, out-of-order is not stale: if 47
                // finishes before 46 while the playhead is still on 45, both
                // remain useful and 46 must retain the nearer deadline. Only a
                // segment whose source-time slot has passed, or a duplicate, is
                // stale now.
                if (logicalSegment < lastPresentationSegment
                    || clip != null && logicalSegment == segmentId
                    || StagedClip(logicalSegment) != null)
                {
                    Debug.LogWarning($"Quest discarded stale {objectName} clip: "
                                     + $"segment {logicalSegment}, presentation "
                                     + $"segment {lastPresentationSegment}");
                    releaseTextureBytes?.Invoke(value.Release());
                    return false;
                }
                if (value.FrameCount == 0)
                    throw new InvalidDataException($"{objectName} clip has no geometry frames");
                // Prepare primes frame 0, which validates stream units even
                // when recovery will later begin from another frame.
                var first = value.Geometry.Peek(0);
                if (first == null)
                    throw new InvalidDataException($"{objectName} clip has no first geometry frame");
                if (!IsPlausibleStreamBounds(first.Bounds.size))
                    throw new InvalidDataException(
                        $"{objectName} decoded implausible bounds {first.Bounds.size}; "
                        + "check geometryScale");
                return true;
            }

            /// <summary>
            /// Moves the next queued segment into the ready slot. Staging used to
            /// be an async job that opened a decoder and waited for its first
            /// frame; the chunks are already decoded, so it is now a pointer
            /// move and cannot fail or be late.
            /// </summary>
            void StageNext()
            {
                if (readyClip != null || queued.Count == 0) return;
                var next = queued.First();
                queued.Remove(next.Key);
                readyClip = next.Value;
                readySegmentId = next.Key;
            }

            PreparedClip StagedClip(int logicalSegment)
            {
                if (readyClip != null && readySegmentId == logicalSegment) return readyClip;
                return queued.TryGetValue(logicalSegment, out var value) ? value : null;
            }

            PreparedClip SceneClip(int logicalSegment) =>
                HasActiveClipFor(logicalSegment) ? clip : StagedClip(logicalSegment);

            public bool SceneFrameReady(int logicalSegment, int frame)
            {
                var value = SceneClip(logicalSegment);
                return value != null && frame < value.FrameCount
                    && value.Geometry.Peek(frame) != null && value.TryResolve(frame, out _, out _);
            }

            public void RequestSceneFrame(int logicalSegment, int frame)
            {
                lastPresentationSegment = Math.Max(lastPresentationSegment, logicalSegment);
                DiscardStagedBefore(logicalSegment);
                var value = SceneClip(logicalSegment);
                if (value == null || frame >= value.FrameCount) return;
                _ = value.Geometry.Advance(frame);
                value.RequestChunk(value.ChunkIndexFor(frame));
            }

            public bool HasStagedClip(int logicalSegment) =>
                StagedClip(logicalSegment) != null;

            public Task<bool> PrimeRecoveredFrameAsync(int logicalSegment, int frame)
            {
                var value = StagedClip(logicalSegment);
                return value == null ? Task.FromResult(false) : value.EnsureFrameReady(frame);
            }

            public bool ActivateRecoveredFrame(int logicalSegment, int frame)
            {
                var value = StagedClip(logicalSegment);
                if (value == null || frame < 0 || frame >= value.FrameCount
                    || value.Geometry.Peek(frame) == null
                    || !value.TryResolve(frame, out _, out _)) return false;

                if (ReferenceEquals(value, readyClip)) readyClip = null;
                else queued.Remove(logicalSegment);
                if (readyClip != null && readySegmentId < logicalSegment)
                {
                    releaseTextureBytes?.Invoke(readyClip.Release());
                    readyClip = null;
                }
                foreach (var stale in queued.Keys.Where(key => key < logicalSegment).ToArray())
                {
                    releaseTextureBytes?.Invoke(queued[stale].Release());
                    queued.Remove(stale);
                }
                BindClip(value, logicalSegment, frame, recovered: true);
                StageNext();
                return true;
            }

            void DiscardStagedBefore(int logicalSegment)
            {
                if (readyClip != null && readySegmentId < logicalSegment)
                {
                    releaseTextureBytes?.Invoke(readyClip.Release());
                    readyClip = null;
                }
                foreach (var stale in queued.Keys.Where(key => key < logicalSegment).ToArray())
                {
                    releaseTextureBytes?.Invoke(queued[stale].Release());
                    queued.Remove(stale);
                }
                StageNext();
            }

            bool CommitSegment(int logicalSegment, int frame)
            {
                var value = StagedClip(logicalSegment);
                if (value == null) return false;
                if (ReferenceEquals(value, readyClip)) readyClip = null;
                else queued.Remove(logicalSegment);
                BindClip(value, logicalSegment,
                    Math.Min(Math.Max(0, frame), value.FrameCount - 1), recovered: false);
                StageNext();
                return true;
            }

            void BindClip(PreparedClip value, int logicalSegment, int initialFrame,
                bool recovered)
            {
                // The outgoing segment can never be shown again, so its frames
                // are handed back before the incoming one is bound.
                if (clip != null && !ReferenceEquals(clip, value))
                    releaseTextureBytes?.Invoke(clip.Release());
                uploadedChunk = null;
                clip = value;
                segmentId = logicalSegment;
                playbackFrame = initialFrame;
                presentedFrame = -1;
                uploadedChunk = null;
                uploadedChunkFrame = -1;
                // Same pairing rule as Present: both halves of frame 0 or neither.
                // Prepare primes the geometry window and decodes chunk 0, so this
                // normally succeeds; if it does not, the first Present retries.
                var first = clip.Geometry.Peek(initialFrame);
                if (first != null && clip.TryResolve(initialFrame, out _, out _))
                {
                    Upload(first);
                    UploadTexture(clip, initialFrame);
                    presentedFrame = initialFrame;
                }
                Debug.Log($"Quest {(recovered ? "recovered" : "playing")} {objectName} "
                          + $"segment {segmentId} frame {initialFrame}: "
                          + $"{clip.FrameCount} frames, {clip.ChunkCount} chunk(s), "
                          + $"{clip.TextureBytes / 1_000_000.0:F1} MB textures, "
                          + $"{clip.GeometryBytes / 1_000_000.0:F1} MB geometry resident");
            }

            /// <summary>
            /// Slides both windows to the playhead: geometry drops what is behind
            /// and fills ahead, the texture chunk under the playhead is kept, the
            /// next one starts decoding early enough to be ready at the boundary,
            /// and everything before is handed back.
            ///
            /// This is what makes residency a function of the window rather than
            /// of buffer depth, so buffering more segments no longer costs more
            /// memory per object.
            /// </summary>
            void MaintainWindows(int frame)
            {
                _ = clip.Geometry.Advance(frame);
                var chunkIndex = clip.ChunkIndexFor(frame);
                if (chunkIndex < 0) return;
                clip.RequestChunk(chunkIndex);
                var nextChunkStart = clip.ChunkStartFrame(chunkIndex + 1);
                if (chunkIndex + 1 < clip.ChunkCount
                    && frame >= nextChunkStart - chunkLeadFrames)
                    clip.RequestChunk(chunkIndex + 1);
                // Every object shares the playback clock, so all nine commit on
                // the same tick and ask for their next chunk on the same tick,
                // and the lead above cannot exceed the clip's own start. Nine
                // decodes then queue in render order against a one-second
                // deadline and the tail of that queue missed it by a third of a
                // second - reliably the objects asked last, which is why only
                // the lowest-priority ones froze. The extra lead has to come
                // from the clip before: once the playhead is inside the final
                // chunk, the incoming clip's deferred chunk is already worth
                // starting, which doubles its lead and moves the work off the
                // boundary tick. Chunk 1 only: a later chunk gets its own lead
                // once that clip is playing.
                //
                // This costs one more resident chunk per object while a clip
                // waits in the ready slot. No budget change: a refused
                // reservation just leaves the chunk for the frame-0 request
                // above, so the budget throttles the prefetch rather than the
                // prefetch overrunning the budget.
                if (readyClip != null && chunkIndex == clip.ChunkCount - 1)
                    readyClip.RequestChunk(1);
                clip.ReleaseChunksBefore(chunkIndex);
            }

            public PresentedObject Present(int presentationSegment, int presentationFrame,
                string freezeReason)
            {
                lastPresentationSegment = Math.Max(lastPresentationSegment,
                    presentationSegment);
                DiscardStagedBefore(presentationSegment);
                var policyFrozen = freezeReason == "policy";
                if (!policyFrozen && (clip == null || segmentId != presentationSegment))
                    CommitSegment(presentationSegment, presentationFrame);
                if (clip == null || clip.FrameCount == 0)
                    return new PresentedObject { State = "missing" };

                // The renderer's exact segment/frame is authoritative. The
                // scalar buffer level remains useful to ABR, but it cannot say
                // which logical segment supplied its seconds and previously
                // moved a skipped interval to the end of the run.
                var playing = !policyFrozen
                              && CanPresentSegment(segmentId, presentationSegment);
                if (playing)
                {
                    playbackFrame = Math.Min(Math.Max(0, presentationFrame),
                        clip.FrameCount - 1);
                }
                else if (!policyFrozen)
                {
                    freezeReason = segmentId < presentationSegment
                        ? "segment-gap" : "future-segment";
                }

                var frame = Math.Min(Math.Max(0, playbackFrame), clip.FrameCount - 1);
                MaintainWindows(frame);
                // Mesh and texture are presented together or not at all. Uploading
                // whichever half happened to be ready is what put a moving mesh
                // under a stale texture whenever a window underran: the object
                // did not look frozen, it looked wrong. Holding the last complete
                // pair keeps a stalled object coherent, and the freeze reason says
                // which half was missing.
                var geometryFrame = clip.Geometry.Peek(frame);
                var hasTexture = clip.TryResolve(frame, out _, out _);
                if (geometryFrame == null || !hasTexture)
                {
                    playing = false;
                    freezeReason = geometryFrame == null ? "geometry-window" : "texture-chunk";
                }
                else if (frame != presentedFrame)
                {
                    Upload(geometryFrame);
                    UploadTexture(clip, frame);
                    presentedFrame = frame;
                }
                return new PresentedObject
                {
                    State = playing ? "ok" : "frozen",
                    RepId = clip.RepresentationId,
                    MediaSegmentId = segmentId,
                    ManifestT = clip.ManifestT,
                    ManifestSourceSegment = clip.ManifestSourceSegment,
                    SourceStartNumber = clip.SourceStartNumber,
                    AbsoluteSourceFrame = clip.SourceStartNumber >= 0
                        ? clip.SourceStartNumber + frame : null,
                    SourceFrame = frame,
                    PlaybackFrame = playbackFrame,
                    Part = clip.ChunkCount == 0 ? null : clip.ChunkIndexFor(frame),
                    FreezeReason = playing ? null : freezeReason,
                };
            }
            void Upload(PackedGeometryFrame data)
            {
                var firstUpload = mesh.vertexCount == 0;
                mesh.Clear(false);
                mesh.SetVertexBufferParams(data.Vertices.Length, PackedVertexLayout);
                mesh.SetVertexBufferData(data.Vertices, 0, 0, data.Vertices.Length, 0, UploadFlags);
                mesh.SetIndexBufferParams(data.IndexCount,
                    data.Uses32BitIndices ? IndexFormat.UInt32 : IndexFormat.UInt16);
                if (data.Uses32BitIndices)
                    mesh.SetIndexBufferData(data.Indices32, 0, 0, data.IndexCount, UploadFlags);
                else
                    mesh.SetIndexBufferData(data.Indices16, 0, 0, data.IndexCount, UploadFlags);
                mesh.subMeshCount = 1;
                mesh.SetSubMesh(0, new SubMeshDescriptor(0, data.IndexCount, MeshTopology.Triangles)
                {
                    bounds = data.Bounds,
                    vertexCount = data.Vertices.Length,
                }, UploadFlags);
                mesh.bounds = data.Bounds;
                var boundsMin = data.Bounds.min;
                var boundsSize = data.Bounds.size;
                material.SetVector("_GeometryBoundsMin",
                    new Vector4(boundsMin.x, boundsMin.y, boundsMin.z, 0));
                material.SetVector("_GeometryBoundsSize",
                    new Vector4(boundsSize.x, boundsSize.y, boundsSize.z, 0));
                material.SetVector("_GeometryUvMin",
                    new Vector4(data.UvMin.x, data.UvMin.y, 0, 0));
                material.SetVector("_GeometryUvSize",
                    new Vector4(data.UvSize.x, data.UvSize.y, 0, 0));
                boundsCollider.center = data.Bounds.center;
                boundsCollider.size = StartupEnvironment.PaddedObjectBounds(data.Bounds.size);
                boundsCollider.enabled = true;
                if (firstUpload)
                    Debug.Log($"Quest uploaded {objectName}: {mesh.vertexCount} vertices, "
                              + $"{data.IndexCount / 3} triangles, bounds={mesh.bounds}");
            }

            /// <summary>
            /// Retires this object for good: every clip it holds in any of its
            /// three slots, the NV12 planes on the GPU, and the GameObject that
            /// draws them. The clips are released through the same budget hook
            /// BindClip uses, so a cleared run hands its texture reservation
            /// back rather than leaving the next run a smaller budget.
            /// </summary>
            public void Dispose()
            {
                if (clip != null) releaseTextureBytes?.Invoke(clip.Release());
                clip = null;
                if (readyClip != null) releaseTextureBytes?.Invoke(readyClip.Release());
                readyClip = null;
                foreach (var stale in queued.Values)
                    releaseTextureBytes?.Invoke(stale.Release());
                queued.Clear();
                uploadedChunk = null;
                uploadedChunkFrame = -1;
                presentedFrame = -1;
                if (lumaTexture != null) UnityEngine.Object.Destroy(lumaTexture);
                if (chromaTexture != null) UnityEngine.Object.Destroy(chromaTexture);
                lumaTexture = null;
                chromaTexture = null;
                // Meshes and materials are assets: destroying the GameObject
                // that references them leaks both otherwise.
                if (material != null) UnityEngine.Object.Destroy(material);
                if (mesh != null) UnityEngine.Object.Destroy(mesh);
                if (visualObject != null) UnityEngine.Object.Destroy(visualObject);
            }
        }
    }
}
