using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;
using Debug = UnityEngine.Debug;

namespace Vs4d.Quest
{
    /// <summary>
    /// Measures what this headset can actually decode, decoupled from the
    /// streaming workload.
    ///
    /// Every capacity number so far has been inferred from live runs, where the
    /// offered load, the gate, the ABR ladder and the segment clock all move at
    /// once - so "224 frames/s delivered" could mean the decoder was saturated or
    /// that nothing asked it for more. This drives the decoder directly from
    /// local files: one resolution at a time, one concurrency level at a time,
    /// nothing else running.
    ///
    /// Both halves of the pipeline are measured, because only one of them is
    /// visible in a normal run. Draco geometry decoding is absent from live runs
    /// entirely - the pre-decoded cache serves 9/9 hits - so its cost only
    /// appears on a cache miss, and nothing until now has said how large it is.
    ///
    /// They are then measured together. Run separately they look independent -
    /// texture decoding is fixed-function video silicon and spends about two
    /// thirds of its loop blocked, Draco is pure CPU - which reads as free
    /// overlap. That inference is worth exactly nothing until the two run at the
    /// same time, because they still share cores and memory bandwidth: the
    /// texture side has to feed the codec and copy frames back out, and that is
    /// the same resource Draco wants. The overlap phase is the only part of this
    /// sweep that measures the interference rather than assuming it away.
    /// </summary>
    public sealed class DecodeBenchmark
    {
        // Peak native transient the sweep is allowed to hold. Each in-flight
        // decode owns one whole chunk in the native accumulator: 41.5 MB at 960
        // square, 93 MB at 1440, 166 MB at 1920. Concurrency levels that would
        // cross this are skipped and reported rather than risking the kill that
        // eight slots already earned once.
        const long TransientCeilingBytes = 900L * 1000 * 1000;
        // Frames per texture chunk and per geometry probe. Matches the published
        // part length, so a chunk here costs what a chunk costs in a real run.
        const int ProbeFrames = 30;
        static readonly int[] ConcurrencyLevels = { 1, 2, 3, 4, 5, 6, 8 };
        // Draco thread counts. Fixed rather than derived from processorCount,
        // which reports 3 on a Quest 3 and is not the number of threads that
        // help: the previous sweep stopped at 4 because of it and 4 was still the
        // fastest level measured, so the ceiling was never found. processorCount
        // is unioned in so the number the platform does report stays covered.
        static readonly int[] GeometryThreadLevels = { 1, 2, 4, 6, 8 };
        // Frames each thread decodes at a level. Thirty frames split eight ways
        // is under four frames per thread, where the level's wall time is mostly
        // thread start-up and the throughput number stops meaning anything.
        const int GeometryFramesPerThread = 12;
        // How long each overlap window runs. Long enough that a texture chunk
        // (130-400 ms) is not the unit of measurement, short enough that thirteen
        // windows still fit in a sweep.
        const int OverlapWindowMs = 2000;

        readonly QuestApiClient api;
        readonly string serverUrl;
        readonly string scratchRoot;
        readonly float geometryScale;
        // Captured on the main thread at construction. UnityEngine.SystemInfo is
        // not safe to read from a worker, and the geometry sweep picks its thread
        // counts after several awaits, which may have moved off it.
        readonly int processorCount;
        readonly string deviceModel;
        // Objects x fps: the rate both halves have to sustain for playback to
        // hold. Taken from the manifest rather than fixed at the 9x30 this scene
        // happens to be, so a scene change cannot silently invalidate every
        // percentage the sweep prints.
        double realTimeFramesPerSecond;

        public DecodeBenchmark(QuestApiClient api, string serverUrl, string scratchRoot,
            float geometryScale)
        {
            this.api = api;
            this.serverUrl = serverUrl;
            this.scratchRoot = scratchRoot;
            this.geometryScale = geometryScale;
            processorCount = SystemInfo.processorCount;
            deviceModel = SystemInfo.deviceModel;
        }

        public async Task Run(StreamManifest manifest, CancellationToken token)
        {
            if (string.IsNullOrEmpty(scratchRoot))
            {
                // ResetChunkScratch nulls the root when it cannot create it, and
                // Path.Combine would throw rather than say why.
                Debug.LogWarning("Quest decode benchmark: no chunk scratch root; "
                                 + "the renderer could not create one");
                return;
            }
            var root = Path.Combine(scratchRoot, "benchmark");
            try
            {
                Directory.CreateDirectory(root);
                var fps = manifest.Segment?.Fps ?? 0;
                realTimeFramesPerSecond = Math.Max(1, manifest.Objects.Count)
                                          * (fps > 0 ? fps : 30);
                Debug.Log("Quest decode benchmark: starting; "
                          + $"{TextureChunkDecoder.DescribeSettings()}, "
                          + $"cores={processorCount}, device={deviceModel}, "
                          + $"real time = {manifest.Objects.Count} objects x {(fps > 0 ? fps : 30)} fps "
                          + $"= {realTimeFramesPerSecond:F0} frames/s per half");
                var textures = await RunTextureSweep(manifest, root, token);
                var geometry = await RunGeometrySweep(manifest, root, token);
                if (textures.Count > 0 && geometry != null)
                    await RunOverlapSweep(textures, geometry, token);
                else
                    Debug.Log("Quest decode benchmark overlap: skipped, needs both a "
                              + "texture probe and a geometry probe");
                Debug.Log("Quest decode benchmark: done");
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception error)
            {
                Debug.LogWarning($"Quest decode benchmark failed: {error}");
            }
            finally
            {
                try { if (Directory.Exists(root)) Directory.Delete(root, true); }
                catch (Exception error)
                {
                    Debug.LogWarning($"Quest decode benchmark scratch not removed: {error.Message}");
                }
            }
        }

        // ---------------------------------------------------------------- texture

        /// <summary>
        /// One representative representation per distinct texture resolution. The
        /// ladder carries several CRFs per resolution and they decode within noise
        /// of each other (measured: 256-268 ms at 960 across three CRFs), so the
        /// sweep varies resolution and concurrency and holds everything else.
        /// </summary>
        static IEnumerable<(int Resolution, string ObjectName, Representation Rep)>
            PickTextureProbes(StreamManifest manifest)
        {
            var byResolution = new Dictionary<int, (string, Representation)>();
            foreach (var pair in manifest.Objects)
            {
                var name = pair.Key;
                foreach (var rep in pair.Value.Representations ?? new List<Representation>())
                {
                    var resolution = rep.Knobs?.Resolution ?? 0;
                    if (resolution <= 0 || byResolution.ContainsKey(resolution)) continue;
                    if (rep.Paths == null) continue;
                    byResolution[resolution] = (name, rep);
                }
            }
            return byResolution.OrderBy(pair => pair.Key)
                .Select(pair => (pair.Key, pair.Value.Item1, pair.Value.Item2));
        }

        /// <summary>
        /// A fetched chunk the overlap phase can re-drive without downloading it
        /// again. The files live under the sweep's scratch root until Run's
        /// finally clears it, so holding the path is enough.
        /// </summary>
        sealed class TextureProbe
        {
            public int Resolution;
            public string Path;
            public long ChunkBytes;
            public double SoloFramesPerSecond;
        }

        async Task<List<TextureProbe>> RunTextureSweep(StreamManifest manifest, string root,
            CancellationToken token)
        {
            var fetched = new List<TextureProbe>();
            var probes = PickTextureProbes(manifest).ToList();
            if (probes.Count == 0)
            {
                Debug.LogWarning("Quest decode benchmark: manifest exposes no texture representations");
                return fetched;
            }
            Debug.Log("Quest decode benchmark texture: resolutions "
                      + string.Join(", ", probes.Select(p => $"{p.Resolution}^2")));

            foreach (var (resolution, objectName, rep) in probes)
            {
                token.ThrowIfCancellationRequested();
                string local;
                try
                {
                    local = await FetchFirstTexturePart(objectName, rep, root, token);
                }
                catch (Exception error)
                {
                    Debug.LogWarning($"Quest decode benchmark texture {resolution}^2: "
                                     + $"could not fetch a chunk ({error.Message})");
                    continue;
                }

                // One warm decode first: it pays the page-cache miss on the file
                // and any first-use cost inside the codec service, neither of
                // which belongs in a steady-state capacity number.
                DecodeProfile warm;
                try
                {
                    warm = await Task.Factory.StartNew(
                        () => TextureChunkDecoder.DecodeProfileOnly(local), token,
                        TaskCreationOptions.LongRunning, TaskScheduler.Default);
                }
                catch (Exception error)
                {
                    Debug.LogWarning($"Quest decode benchmark texture {resolution}^2: "
                                     + $"decode failed ({error.Message})");
                    continue;
                }

                var chunkBytes = warm.Bytes;
                fetched.Add(new TextureProbe
                {
                    Resolution = resolution,
                    Path = local,
                    ChunkBytes = chunkBytes,
                });
                Debug.Log($"Quest decode benchmark texture {warm.Width}x{warm.Height}: "
                          + $"{warm.Frames} frames, {chunkBytes / 1e6:F1} MB decoded, "
                          + $"codec={warm.Codec}, rate={warm.OperatingRate} prio={warm.Priority}, "
                          + $"single dec={warm.DecodeMs:F1}ms perFrame={warm.MsPerFrame:F2}ms "
                          + $"session={warm.SessionMs:F1}ms copy={warm.CopyMs:F1}ms "
                          + $"depth={warm.MaxDepth}");

                foreach (var concurrency in ConcurrencyLevels)
                {
                    token.ThrowIfCancellationRequested();
                    if (chunkBytes * concurrency > TransientCeilingBytes)
                    {
                        Debug.Log($"Quest decode benchmark texture {resolution}^2 x{concurrency}: "
                                  + $"skipped, {chunkBytes * concurrency / 1e6:F0} MB of transient "
                                  + $"exceeds the {TransientCeilingBytes / 1e6:F0} MB ceiling");
                        continue;
                    }
                    await MeasureTextureConcurrency(resolution, local, concurrency, token);
                }
            }
            return fetched;
        }

        async Task MeasureTextureConcurrency(int resolution, string path, int concurrency,
            CancellationToken token)
        {
            var wall = Stopwatch.StartNew();
            // LongRunning for the same reason the streaming path uses it: a decode
            // blocks its thread for hundreds of ms and the pool would rather grow
            // slowly than hand out that many threads at once.
            var jobs = Enumerable.Range(0, concurrency).Select(_ =>
                Task.Factory.StartNew(() => TextureChunkDecoder.DecodeProfileOnly(path),
                    token, TaskCreationOptions.LongRunning, TaskScheduler.Default)).ToArray();
            DecodeProfile[] results;
            try { results = await Task.WhenAll(jobs); }
            catch (Exception error)
            {
                Debug.LogWarning($"Quest decode benchmark texture {resolution}^2 x{concurrency}: "
                                 + $"{error.Message}");
                return;
            }
            wall.Stop();

            var elapsed = Math.Max(1.0, wall.Elapsed.TotalMilliseconds);
            var frames = results.Sum(r => r.Frames);
            var megapixels = results.Sum(r => r.Megapixels);
            // Aggregate over wall time is the number that matters: it is what the
            // segment clock competes with. Per-stream is what a single object
            // waits for, and the two only diverge once something contends.
            Debug.Log($"Quest decode benchmark texture {resolution}^2 x{concurrency}: "
                      + $"wall={elapsed:F0}ms "
                      + $"aggregate={frames * 1000.0 / elapsed:F0} frames/s "
                      + $"{megapixels * 1000.0 / elapsed:F0} Mpixel/s | "
                      + $"per-stream perFrame={results.Average(r => r.MsPerFrame):F2}ms "
                      + $"dec={results.Average(r => r.DecodeMs):F0}ms "
                      + $"session={results.Average(r => r.SessionMs):F0}ms "
                      + $"copy={results.Average(r => r.CopyMs):F0}ms "
                      + $"wait={results.Average(r => r.WaitMs):F0}ms "
                      + $"input={results.Average(r => r.InputMs):F0}ms "
                      + $"depth={results.Average(r => (double)r.MaxDepth):F0}");
        }

        async Task<string> FetchFirstTexturePart(string objectName, Representation rep,
            string root, CancellationToken token)
        {
            var urls = MediaPaths.TextureUrls(serverUrl, rep.Paths);
            if (urls.Count == 0)
                throw new InvalidOperationException($"{objectName}/{rep.Id} publishes no texture");
            var destination = Path.Combine(root, $"tex_{rep.Knobs?.Resolution ?? 0}.mp4");
            await api.Download(urls[0], destination, null, token);
            return destination;
        }

        // --------------------------------------------------------------- geometry

        /// <summary>
        /// Draco cost per frame, which no live run measures: the decoded-geometry
        /// cache answers 9/9 and playback reads pre-decoded frames off storage. So
        /// this is the price of a cache miss, and it is the number that decides
        /// whether the cache is load-bearing or merely convenient.
        /// </summary>
        /// <summary>The decoded payloads and the level that won, for the overlap phase.</summary>
        sealed class GeometryProbe
        {
            public byte[][] Payloads;
            public int Vertices;
            public int BestThreads;
            public double SoloFramesPerSecond;
        }

        async Task<GeometryProbe> RunGeometrySweep(StreamManifest manifest, string root,
            CancellationToken token)
        {
            var probe = manifest.Objects
                .Select(pair => (Name: pair.Key, Rep: pair.Value.Representations?
                    .FirstOrDefault(r => r.Paths != null
                                         && !string.IsNullOrEmpty(GeometryPattern(r)))))
                .FirstOrDefault(pair => pair.Rep != null);
            if (probe.Rep == null)
            {
                Debug.LogWarning("Quest decode benchmark: manifest exposes no Draco geometry");
                return null;
            }

            var start = manifest.Objects[probe.Name].StartNumber;
            var bundlePath = Path.Combine(root, "geometry.bundle");
            try
            {
                var url = MediaPaths.GeometryBundleUrl(serverUrl, probe.Rep, start, ProbeFrames);
                await api.Download(url, bundlePath, null, token);
            }
            catch (Exception error)
            {
                Debug.LogWarning($"Quest decode benchmark geometry: could not fetch a bundle "
                                 + $"({error.Message})");
                return null;
            }

            GeometryBundleIndex index;
            try { index = GeometryBundle.ReadIndex(bundlePath, ProbeFrames); }
            catch (Exception error)
            {
                Debug.LogWarning($"Quest decode benchmark geometry: unreadable bundle "
                                 + $"({error.Message})");
                return null;
            }

            // Read every payload up front, and off the main thread: Draco decoding
            // is the thing being measured, so per-frame file reads would fold
            // storage latency into it, and a synchronous read here would land on
            // Unity's main thread because StartRun is entered from Update.
            var payloads = await Task.Run(() =>
            {
                var frames = new byte[index.FrameCount][];
                for (var frame = 0; frame < index.FrameCount; frame++)
                    frames[frame] = index.ReadFrame(frame);
                return frames;
            }, token);
            var compressed = payloads.Sum(p => (long)p.Length);

            // Warm once so the first decode's one-off costs stay out of the numbers.
            var sample = await Task.Run(() => DracoDecoder.Decode(payloads[0], geometryScale), token);
            Debug.Log($"Quest decode benchmark geometry {probe.Name}/{probe.Rep.Id}: "
                      + $"{index.FrameCount} frames, {compressed / 1e6:F2} MB compressed, "
                      + $"{sample.Vertices.Length} vertices, {sample.Indices.Length / 3} triangles "
                      + $"per frame");

            // Deduplicated and ordered: processorCount lands on one of the fixed
            // levels as often as not, and running the same level twice would read
            // as a repeatability check it is not.
            var levels = GeometryThreadLevels.Concat(new[] { processorCount })
                .Where(t => t >= 1 && t <= 16).Distinct().OrderBy(t => t);
            var result = new GeometryProbe
            {
                Payloads = payloads,
                Vertices = sample.Vertices.Length,
                BestThreads = 1,
            };
            foreach (var threads in levels)
            {
                token.ThrowIfCancellationRequested();
                var rate = await MeasureGeometryThreads(payloads, sample.Vertices.Length,
                    threads, token);
                if (rate > result.SoloFramesPerSecond)
                {
                    result.SoloFramesPerSecond = rate;
                    result.BestThreads = threads;
                }
            }
            if (result.SoloFramesPerSecond <= 0) return null;
            Debug.Log($"Quest decode benchmark geometry: best {result.SoloFramesPerSecond:F0} "
                      + $"frames/s at x{result.BestThreads}");
            return result;
        }

        static string GeometryPattern(Representation rep) =>
            string.IsNullOrEmpty(rep.Paths.GeometryUrlPattern)
                ? rep.Paths.GeometryDrcPattern : rep.Paths.GeometryUrlPattern;

        /// <summary>Aggregate frames/s at this thread count, or 0 if the level failed.</summary>
        async Task<double> MeasureGeometryThreads(byte[][] payloads, int verticesPerFrame,
            int threads, CancellationToken token)
        {
            // Enough work that every thread decodes a useful number of frames.
            // Payloads cycle, which costs nothing here: Draco holds no state
            // across frames and the same bytes decode in the same time.
            var budget = Math.Max(ProbeFrames, threads * GeometryFramesPerThread);
            var next = -1;
            int[] counts;
            // Eight LongRunning tasks are eight thread creations, and the last one
            // can start tens of milliseconds after the first. Measured from before
            // that, a high level is charged for its own start-up and reads as
            // scaling that stopped - which is one candidate explanation for the
            // flat x2/x3 spot in the previous sweep.
            using (var ready = new CountdownEvent(threads))
            using (var go = new ManualResetEventSlim(false))
            {
                var workers = Enumerable.Range(0, threads).Select(_ => Task.Factory.StartNew(() =>
                {
                    ready.Signal();
                    go.Wait(token);
                    var decoded = 0;
                    while (true)
                    {
                        var frame = Interlocked.Increment(ref next);
                        if (frame >= budget) return decoded;
                        DracoDecoder.Decode(payloads[frame % payloads.Length], geometryScale);
                        decoded++;
                    }
                }, token, TaskCreationOptions.LongRunning, TaskScheduler.Default)).ToArray();

                var wall = new Stopwatch();
                try
                {
                    ready.Wait(token);
                    wall.Start();
                    go.Set();
                    counts = await Task.WhenAll(workers);
                }
                catch (OperationCanceledException) { throw; }
                catch (Exception error)
                {
                    Debug.LogWarning($"Quest decode benchmark geometry x{threads}: {error.Message}");
                    return 0;
                }
                wall.Stop();

                var elapsed = Math.Max(1.0, wall.Elapsed.TotalMilliseconds);
                var frames = counts.Sum();
                var rate = frames * 1000.0 / elapsed;
                // Reported against the scene's own objects x fps, which is the
                // same figure the texture side has to meet.
                Debug.Log($"Quest decode benchmark geometry x{threads}: wall={elapsed:F0}ms "
                          + $"{frames} frames -> {rate:F0} frames/s, "
                          + $"{frames * (double)verticesPerFrame / elapsed / 1000.0:F1} Mvertex/s, "
                          + $"{elapsed / Math.Max(1, frames):F2} ms/frame, "
                          + $"{100 * rate / realTimeFramesPerSecond:F0}% of real time");
                return rate;
            }
        }

        // ---------------------------------------------------------------- overlap

        /// <summary>
        /// Latch a driver loop watches so both halves stop on the same event
        /// rather than on their own frame or chunk boundary.
        /// </summary>
        sealed class RunLatch
        {
            volatile bool stopped;
            public bool Running => !stopped;
            public void Stop() => stopped = true;
        }

        /// <summary>
        /// What each half sustains alone, and what it sustains while the other
        /// half runs flat out.
        ///
        /// Every number here comes from a timed window through the same two
        /// drivers, so a baseline and its contended counterpart differ only by
        /// what else was running. Geometry is the side that brackets each pair:
        /// it starts before the texture load and is stopped only once every
        /// texture worker has exited, so its window covers the whole contended
        /// interval instead of ending at the last chunk boundary and crediting
        /// texture with an uncontended tail.
        /// </summary>
        async Task RunOverlapSweep(List<TextureProbe> textures, GeometryProbe geometry,
            CancellationToken token)
        {
            // The concurrency the streaming path would actually allow. Measuring
            // interference at a slot count the gate would never grant is how a
            // benchmark ends up describing a configuration nobody runs.
            var slots = Math.Max(1, TextureChunkDecoder.WorkerSlots);
            var threads = geometry.BestThreads;
            Debug.Log($"Quest decode benchmark overlap: texture x{slots} (configured slots) "
                      + $"against geometry x{threads} (best solo level), "
                      + $"{OverlapWindowMs}ms windows");

            // Geometry's baseline is re-measured through the same driver as the
            // contended window. The sweep above runs to a frame budget and drains
            // unevenly as threads run out of work; comparing that against a timed
            // window would charge part of the difference to the measurement
            // rather than to the contention being measured.
            var soloLatch = new RunLatch();
            var soloRun = DriveGeometry(geometry.Payloads, threads, soloLatch, token);
            try { await Task.Delay(OverlapWindowMs, token); }
            finally { soloLatch.Stop(); }
            var geometryBaseline = await soloRun;
            if (geometryBaseline.Frames == 0)
            {
                Debug.LogWarning("Quest decode benchmark overlap: geometry baseline decoded nothing");
                return;
            }
            var geometryAlone = geometryBaseline.Frames * 1000.0 / geometryBaseline.ElapsedMs;
            Debug.Log($"Quest decode benchmark overlap geometry alone: {geometryAlone:F0} frames/s "
                      + $"over {geometryBaseline.ElapsedMs:F0}ms "
                      + $"({100 * geometryAlone / realTimeFramesPerSecond:F0}% of real time)");

            foreach (var probe in textures)
            {
                token.ThrowIfCancellationRequested();
                if (probe.ChunkBytes * slots > TransientCeilingBytes)
                {
                    Debug.Log($"Quest decode benchmark overlap {probe.Resolution}^2: skipped, "
                              + $"{probe.ChunkBytes * slots / 1e6:F0} MB of transient exceeds the "
                              + $"{TransientCeilingBytes / 1e6:F0} MB ceiling");
                    continue;
                }

                var solo = await DriveTexture(probe.Path, slots, OverlapWindowMs, token);
                if (solo.Frames == 0)
                {
                    Debug.LogWarning($"Quest decode benchmark overlap {probe.Resolution}^2: "
                                     + "texture baseline decoded nothing");
                    continue;
                }
                probe.SoloFramesPerSecond = solo.Frames * 1000.0 / solo.ElapsedMs;

                var latch = new RunLatch();
                var geometryRun = DriveGeometry(geometry.Payloads, threads, latch, token);
                TextureRun both;
                try
                {
                    both = await DriveTexture(probe.Path, slots, OverlapWindowMs, token);
                }
                catch
                {
                    // Stop and observe the geometry side before unwinding. An
                    // abandoned task faults at finalisation, far from the cause.
                    latch.Stop();
                    try { await geometryRun; } catch { /* the texture fault is the one to report */ }
                    throw;
                }
                latch.Stop();
                var geometryUnderLoad = await geometryRun;
                if (both.Frames == 0 || geometryUnderLoad.Frames == 0)
                {
                    Debug.LogWarning($"Quest decode benchmark overlap {probe.Resolution}^2: "
                                     + "contended window decoded nothing");
                    continue;
                }

                var textureBoth = both.Frames * 1000.0 / both.ElapsedMs;
                var geometryBoth = geometryUnderLoad.Frames * 1000.0 / geometryUnderLoad.ElapsedMs;
                // Two fractions of real time that have to sum to 2.0 for the
                // headset to carry both halves live. Reporting the sum saves
                // reading the verdict off two percentages that are each fine on
                // their own.
                var textureShare = textureBoth / realTimeFramesPerSecond;
                var geometryShare = geometryBoth / realTimeFramesPerSecond;
                Debug.Log($"Quest decode benchmark overlap {probe.Resolution}^2 "
                          + $"x{slots}+geo x{threads}: "
                          + $"texture {probe.SoloFramesPerSecond:F0} -> {textureBoth:F0} frames/s "
                          + $"({100 * textureBoth / probe.SoloFramesPerSecond:F0}% retained, "
                          + $"{100 * textureShare:F0}% of real time), "
                          + $"geometry {geometryAlone:F0} -> {geometryBoth:F0} frames/s "
                          + $"({100 * geometryBoth / geometryAlone:F0}% retained, "
                          + $"{100 * geometryShare:F0}% of real time) | "
                          + $"combined {textureShare + geometryShare:F2} of the 2.00 both halves need | "
                          + $"per-stream perFrame {solo.MsPerFrame:F2} -> {both.MsPerFrame:F2}ms, "
                          + $"wait {solo.WaitMs:F0} -> {both.WaitMs:F0}ms, "
                          + $"input {solo.InputMs:F0} -> {both.InputMs:F0}ms, "
                          + $"copy {solo.CopyMs:F0} -> {both.CopyMs:F0}ms");
            }
        }

        struct TextureRun
        {
            public int Frames, Chunks;
            public double ElapsedMs, MsPerFrame, WaitMs, InputMs, CopyMs;
        }

        /// <summary>
        /// Keeps <paramref name="concurrency"/> decodes of one chunk in flight
        /// for <paramref name="windowMs"/>, then lets the in-flight ones finish.
        /// Throughput is over the whole span including that tail, which is what
        /// the segment clock sees.
        /// </summary>
        async Task<TextureRun> DriveTexture(string path, int concurrency, int windowMs,
            CancellationToken token)
        {
            var profiles = new List<DecodeProfile>();
            var wall = Stopwatch.StartNew();
            var workers = Enumerable.Range(0, concurrency).Select(_ => Task.Factory.StartNew(() =>
            {
                var mine = new List<DecodeProfile>();
                while (wall.ElapsedMilliseconds < windowMs)
                {
                    token.ThrowIfCancellationRequested();
                    mine.Add(TextureChunkDecoder.DecodeProfileOnly(path));
                }
                return mine;
            }, token, TaskCreationOptions.LongRunning, TaskScheduler.Default)).ToArray();

            try
            {
                foreach (var batch in await Task.WhenAll(workers)) profiles.AddRange(batch);
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception error)
            {
                Debug.LogWarning($"Quest decode benchmark overlap texture: {error.Message}");
                return default;
            }
            wall.Stop();

            if (profiles.Count == 0) return default;
            return new TextureRun
            {
                Frames = profiles.Sum(p => p.Frames),
                Chunks = profiles.Count,
                ElapsedMs = Math.Max(1.0, wall.Elapsed.TotalMilliseconds),
                MsPerFrame = profiles.Average(p => p.MsPerFrame),
                WaitMs = profiles.Average(p => p.WaitMs),
                InputMs = profiles.Average(p => p.InputMs),
                CopyMs = profiles.Average(p => p.CopyMs),
            };
        }

        struct GeometryRun
        {
            public int Frames;
            public double ElapsedMs;
        }

        /// <summary>
        /// Decodes payloads on <paramref name="threads"/> threads until the latch
        /// is dropped. Unlike the solo sweep this is bounded by time rather than
        /// by a frame budget, so it can be sized to whatever the texture side
        /// takes.
        /// </summary>
        async Task<GeometryRun> DriveGeometry(byte[][] payloads, int threads, RunLatch latch,
            CancellationToken token)
        {
            var next = -1;
            var wall = Stopwatch.StartNew();
            var workers = Enumerable.Range(0, threads).Select(_ => Task.Factory.StartNew(() =>
            {
                var decoded = 0;
                while (latch.Running)
                {
                    token.ThrowIfCancellationRequested();
                    var frame = Interlocked.Increment(ref next);
                    DracoDecoder.Decode(payloads[frame % payloads.Length], geometryScale);
                    decoded++;
                }
                return decoded;
            }, token, TaskCreationOptions.LongRunning, TaskScheduler.Default)).ToArray();

            int[] counts;
            try { counts = await Task.WhenAll(workers); }
            catch (OperationCanceledException) { throw; }
            catch (Exception error)
            {
                Debug.LogWarning($"Quest decode benchmark overlap geometry: {error.Message}");
                return default;
            }
            wall.Stop();
            return new GeometryRun
            {
                Frames = counts.Sum(),
                ElapsedMs = Math.Max(1.0, wall.Elapsed.TotalMilliseconds),
            };
        }
    }
}
