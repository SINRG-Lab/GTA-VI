using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using Newtonsoft.Json;
using UnityEngine;

namespace Vs4d.Quest
{
    [Serializable]
    public sealed class GeometryWarmupEntry
    {
        [JsonProperty("object")] public string ObjectName;
        [JsonProperty("qp")] public int Qp;
        [JsonProperty("startNumber")] public int StartNumber;
        [JsonProperty("frameCount")] public int FrameCount;
        [JsonProperty("geometryUrlPattern")] public string GeometryUrlPattern;
    }

    [Serializable]
    public sealed class GeometryWarmupPlan
    {
        [JsonProperty("framesPerSegment")] public int FramesPerSegment;
        [JsonProperty("entries")] public List<GeometryWarmupEntry> Entries = new();
    }

    public sealed class GeometryWarmupProgress
    {
        public int Total;
        public int AlreadyCached;
        public int Decoded;
        public int Failed;
        public string Current = "";
        public bool Running;
        public bool Complete;
        public string Error;
        // Which storage the entries are landing in, and how many were already
        // there. Warming into one root and reading from another is the failure
        // that looks exactly like "it started over", so keep it on screen.
        public string CacheRoot = "";
        public int ExistingEntries;

        public int Done => AlreadyCached + Decoded + Failed;
        public string Summary => (Complete
            ? $"Geometry cache ready: {AlreadyCached + Decoded}/{Total} entries"
              + (Failed > 0 ? $" ({Failed} failed)" : "")
            : $"Warming geometry cache {Done}/{Total}"
              + $"  cached={AlreadyCached} decoded={Decoded}"
              + (Failed > 0 ? $" failed={Failed}" : "")
              + (string.IsNullOrEmpty(Current) ? "" : $"\n{Current}"))
            + $"\n{ExistingEntries} entry(s) already in {CacheRoot}";
    }

    /// <summary>
    /// Decodes every geometry rung the ladder can select and stores it in the
    /// persistent cache before a run starts.
    ///
    /// A 60-frame Draco decode costs roughly a second per object, so a segment
    /// whose representations are all uncached cannot be prepared inside its own
    /// interval no matter how fast the link is. The ladder's QP choice is
    /// uncorrelated with what is already decoded, so on a 12-rung ladder almost
    /// every repeat visit to the same content misses. Pre-warming removes that
    /// coupling entirely: playback then never waits on Draco.
    ///
    /// This is resumable and idempotent - entries already present are skipped,
    /// so an interrupted pass continues where it stopped.
    /// </summary>
    public sealed class GeometryWarmup
    {
        readonly QuestApiClient api;
        readonly QuestClientConfig clientConfig;
        readonly VolumetricRenderer volumetric;

        public GeometryWarmup(QuestApiClient api, QuestClientConfig clientConfig,
            VolumetricRenderer volumetric)
        {
            this.api = api;
            this.clientConfig = clientConfig;
            this.volumetric = volumetric;
        }

        public static string CacheKeyFor(GeometryWarmupEntry entry) =>
            MediaPaths.GeometryCacheKey(entry.GeometryUrlPattern, entry.StartNumber);

        // How often to surface progress on the server console. 840 entries at
        // every 25 keeps it to ~34 readable lines.
        const int ReportEveryEntries = 25;

        /// <summary>
        /// Mirrors cache state to the server. Which root the headset resolved
        /// is the single most useful fact when a warm-up appears to start over,
        /// and it is otherwise only visible over adb.
        /// </summary>
        public async Task Report(string eventName, GeometryWarmupProgress progress,
            CancellationToken token)
        {
            try
            {
                var status = volumetric.GeometryCacheStatus();
                await api.PostJson("/api/geometry-cache", new
                {
                    @event = eventName,
                    root = status.Root,
                    entryCount = status.EntryCount,
                    cachedBytes = status.CachedBytes,
                    maxBytes = status.MaximumBytes,
                    total = progress?.Total ?? 0,
                    done = progress?.Done ?? 0,
                    cached = progress?.AlreadyCached ?? 0,
                    decoded = progress?.Decoded ?? 0,
                    failed = progress?.Failed ?? 0,
                    error = progress?.Error,
                }, token);
            }
            catch (Exception error)
            {
                // Reporting must never take the warm-up down with it.
                Debug.LogWarning($"Quest cache report ({eventName}): {error.Message}");
            }
        }

        public async Task Run(GeometryWarmupProgress progress, CancellationToken token)
        {
            progress.Running = true;
            try
            {
                var before = volumetric.GeometryCacheStatus();
                progress.CacheRoot = before.Root;
                progress.ExistingEntries = before.EntryCount;
                Debug.Log($"Quest geometry warm-up target: {before.Root} "
                          + $"({before.EntryCount} entries already present)");
                // Report the resolved root before anything can fail, so a
                // warm-up that dies on the plan fetch still says where it
                // would have written.
                await Report("warmup-start", progress, token);
                var plan = await api.GetJson<GeometryWarmupPlan>(
                    "/api/geometry-warmup-plan", token);
                if (plan?.Entries == null || plan.Entries.Count == 0)
                    throw new InvalidDataException(
                        "the server published an empty geometry warm-up plan");
                progress.Total = plan.Entries.Count;
                Debug.Log($"Quest geometry warm-up: {plan.Entries.Count} entries");

                var root = Path.Combine(Application.temporaryCachePath, "vs4d-warmup");
                Directory.CreateDirectory(root);
                try
                {
                    foreach (var entry in plan.Entries)
                    {
                        token.ThrowIfCancellationRequested();
                        await WarmOne(entry, root, progress, token);
                        if (progress.Done % ReportEveryEntries == 0)
                            await Report("warmup-progress", progress, token);
                    }
                }
                finally
                {
                    try { if (Directory.Exists(root)) Directory.Delete(root, true); }
                    catch (Exception error)
                    {
                        Debug.LogWarning($"warm-up cleanup: {error.Message}");
                    }
                }
                progress.Complete = true;
                var status = volumetric.GeometryCacheStatus();
                Debug.Log($"Quest geometry warm-up finished: cached={progress.AlreadyCached}, "
                          + $"decoded={progress.Decoded}, failed={progress.Failed}; "
                          + status.Summary);
            }
            catch (OperationCanceledException)
            {
                progress.Error = "canceled";
                Debug.Log("Quest geometry warm-up canceled; rerun to continue where it stopped");
            }
            catch (Exception error)
            {
                progress.Error = error.Message;
                Debug.LogException(error);
            }
            finally
            {
                progress.Running = false;
                // CancellationToken.None: a cancelled or failed warm-up is
                // exactly when the server-side record matters most.
                await Report("warmup-finished", progress, CancellationToken.None);
            }
        }

        async Task WarmOne(GeometryWarmupEntry entry, string root,
            GeometryWarmupProgress progress, CancellationToken token)
        {
            var cacheKey = CacheKeyFor(entry);
            progress.Current = $"{entry.ObjectName} qp{entry.Qp} @{entry.StartNumber}";
            if (volumetric.HasGeometryCache(entry.ObjectName, cacheKey))
            {
                progress.AlreadyCached++;
                return;
            }
            var bundlePath = Path.Combine(root, "warmup.v4db");
            try
            {
                var url = MediaPaths.GeometryBundleUrlFromPattern(clientConfig.serverUrl,
                    entry.GeometryUrlPattern, entry.StartNumber, entry.FrameCount);
                await api.Download(url, bundlePath, null, token);
                var index = await Task.Run(
                    () => GeometryBundle.ReadIndex(bundlePath, entry.FrameCount), token);
                // Same decode and store path streaming uses, so the entries this
                // writes are exactly the ones a live segment will look up.
                await volumetric.WarmGeometry(entry.ObjectName, cacheKey, index);
                progress.Decoded++;
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception error)
            {
                progress.Failed++;
                Debug.LogWarning($"Quest warm-up {entry.ObjectName}/{cacheKey}: {error.Message}");
            }
            finally
            {
                try { if (File.Exists(bundlePath)) File.Delete(bundlePath); }
                catch { /* The next entry overwrites it. */ }
            }
        }
    }
}
