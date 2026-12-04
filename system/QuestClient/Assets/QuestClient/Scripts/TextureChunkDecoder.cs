using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;

namespace Vs4d.Quest
{
    /// <summary>
    /// A segment of one object: packed geometry frames plus the decoded texture
    /// chunks covering them.
    ///
    /// Both halves are now plain owned data. Nothing here refers to a file or a
    /// decoder, which is why a staged clip can simply be played: the old
    /// CompactVideoPaths list meant "MP4s a VideoPlayer will have to open later",
    /// and every stall we measured came from that "later".
    /// </summary>
    public sealed class PreparedClip
    {
        // A deferred chunk gets three attempts. Retrying forever would restart a
        // decode on every render tick when the budget is genuinely full; not
        // retrying at all would strand an object for a transient shortfall.
        const int MaxChunkAttempts = 3;

        public string ObjectName;
        public string RepresentationId;
        public string CacheKey;
        public string GeometryCacheKey;
        // Immutable source provenance copied from the exact manifest used to
        // build this clip. LogicalSegmentId alone is not sufficient: an older
        // client could stage logical N from manifest t<N and make offline replay
        // silently use the wrong source frames.
        public int ManifestT;
        public int ManifestSourceSegment;
        public int SourceStartNumber;
        public GeometrySource Geometry;

        // Chunk i is either decoded (chunks[i]) or still a file waiting to be
        // decoded (chunkPaths[i]). Only the chunk covering the playhead and the
        // one just ahead of it are ever resident, so a segment costs about one
        // second of pixels per object rather than two.
        readonly List<DecodedTextureChunk> chunks = new();
        readonly List<string> chunkPaths = new();
        readonly List<Task> chunkJobs = new();
        readonly List<int> chunkAttempts = new();
        // Bytes charged to the budget for each slot, whether the decode has
        // landed yet or is still in flight. Tracking the reservation rather than
        // the decoded object is what makes retiring a clip mid-decode safe.
        readonly List<long> chunkReserved = new();
        readonly object chunkGate = new();
        // Every chunk of a clip is the same resolution and frame count, so the
        // first decoded one sizes the rest exactly. Reserving before decoding
        // means a full budget costs a refusal instead of a wasted decode.
        long chunkByteEstimate;
        // A retiring clip cancels its outstanding decodes. Without this a decode
        // that landed after Release charged the budget for a clip nobody would
        // ever release, and the budget ratcheted up until nothing could prepare.
        readonly CancellationTokenSource retire = new();
        bool released;

        /// <summary>Budget hooks, owned by the renderer that created the clip.</summary>
        internal Func<long, bool> ReserveBytes;
        internal Action<long> ReleaseBytes;

        public int FrameCount => Geometry?.Count ?? 0;
        public int ChunkCount => chunks.Count;
        public long GeometryBytes => Geometry?.ResidentBytes ?? 0;

        public string FirstChunkLayout
        {
            get { lock (chunkGate) return chunks.Count > 0 ? chunks[0]?.Layout : null; }
        }

        public long TextureBytes
        {
            get
            {
                lock (chunkGate)
                {
                    long total = 0;
                    foreach (var chunk in chunks) total += chunk?.ByteCount ?? 0;
                    return total;
                }
            }
        }

        /// <summary>
        /// Registers a chunk slot: either already decoded, or a file to decode
        /// from when playback gets close enough to need it.
        /// </summary>
        public void AddChunk(DecodedTextureChunk decoded, string pendingPath)
        {
            lock (chunkGate)
            {
                chunks.Add(decoded);
                chunkPaths.Add(pendingPath);
                chunkJobs.Add(null);
                chunkAttempts.Add(0);
                chunkReserved.Add(decoded?.ByteCount ?? 0);
                if (decoded != null && chunkByteEstimate == 0)
                    chunkByteEstimate = decoded.ByteCount;
            }
        }

        /// <summary>
        /// Maps a geometry frame onto the chunk holding its texture. Chunks are
        /// a fixed one second each, so this is arithmetic rather than the part
        /// transition the decoder path had to schedule.
        /// </summary>
        public int ChunkIndexFor(int frame)
        {
            var count = ChunkCount;
            var frames = FrameCount;
            if (count == 0 || frames == 0) return -1;
            return Math.Min(count - 1, Math.Max(0, frame) * count / frames);
        }

        public int ChunkStartFrame(int index) =>
            ChunkCount == 0 ? 0 : index * FrameCount / ChunkCount;

        /// <summary>
        /// Starts decoding a deferred chunk. Cheap and idempotent, so the render
        /// loop can call it every tick without tracking state itself.
        /// </summary>
        public void RequestChunk(int index)
        {
            var stranded = false;
            lock (chunkGate)
            {
                if (released || index < 0 || index >= chunks.Count) return;
                if (chunks[index] != null || chunkJobs[index] != null) return;
                if (string.IsNullOrEmpty(chunkPaths[index])) return;
                if (chunkAttempts[index] >= MaxChunkAttempts)
                {
                    // Called every render tick, so report the transition only.
                    // An exhausted chunk freezes its object for the rest of the
                    // segment and used to do so without saying anything, which
                    // is the "texture-chunk" freeze reason with no cause beside
                    // it in the log.
                    if (chunkAttempts[index] == MaxChunkAttempts)
                    {
                        chunkAttempts[index]++;
                        stranded = true;
                    }
                }
                else
                {
                    // Charge the budget before spending a decoder on it. A refusal
                    // here is free and is retried next tick, so a momentarily full
                    // budget delays a chunk instead of burning one of its attempts.
                    var estimate = chunkByteEstimate;
                    if (estimate > 0)
                    {
                        if (ReserveBytes != null && !ReserveBytes(estimate)) return;
                        chunkReserved[index] = estimate;
                    }
                    chunkAttempts[index]++;
                    chunkJobs[index] = DecodeChunk(index);
                }
            }
            if (stranded)
                Debug.LogWarning($"Quest chunk stranded {ObjectName}/{RepresentationId} "
                                 + $"part {index}: {MaxChunkAttempts} decode attempts failed, "
                                 + "object freezes for the rest of this segment");
        }

        /// <summary>
        /// Makes the geometry and texture containing a recovery playhead
        /// resident before the renderer replaces the frozen clip.
        /// </summary>
        public async Task<bool> EnsureFrameReady(int frame)
        {
            var geometry = Geometry;
            if (geometry == null || frame < 0 || frame >= geometry.Count) return false;
            var index = ChunkIndexFor(frame);
            if (index < 0) return false;

            // A recovery never plays frames before the global playhead. Freeing
            // those pixels first gives the required deferred chunk room under
            // the same texture budget.
            ReleaseChunksBefore(index);
            await geometry.Advance(frame);
            for (var attempt = 0; attempt < MaxChunkAttempts + 2; attempt++)
            {
                if (geometry.Peek(frame) != null && TryResolve(frame, out _, out _))
                    return true;
                RequestChunk(index);
                Task job;
                lock (chunkGate)
                {
                    if (released) return false;
                    job = chunkJobs[index];
                }
                if (job != null) await job;
                else await Task.Yield();
            }
            return geometry.Peek(frame) != null && TryResolve(frame, out _, out _);
        }

        async Task DecodeChunk(int index)
        {
            string path;
            CancellationToken token;
            lock (chunkGate) { path = chunkPaths[index]; token = retire.Token; }
            DecodedTextureChunk decoded = null;
            try
            {
                // Urgent: playback crosses into this chunk inside a second.
                decoded = await TextureChunkDecoder.DecodeAsync(path, token, urgent: true);
                // Half the decode load runs through here and only the staging
                // path used to report a layout line, so a run's logs showed nine
                // chunks a segment against a real eighteen - and it was the
                // unlogged half that jumped the queue in front of the measured
                // one. Same shape as the staging line so both parse together.
                // Says "decoded" rather than "resident" because the budget
                // reconciliation below can still drop this chunk, and unlike the
                // staging path that outcome is silent.
                if (decoded != null)
                {
                    Debug.Log($"Quest decoded {ObjectName}/{RepresentationId} textures: "
                              + $"deferred chunk {index + 1}/{ChunkCount} decoded, "
                              + $"{decoded.ByteCount / 1_000_000.0:F1} MB, {decoded.Layout}");
                }
            }
            catch (OperationCanceledException) { /* the clip retired; expected */ }
            catch (Exception error)
            {
                // A retiring clip deletes its pending sources, so a decode that
                // was already running fails on a missing file. That is the
                // cancellation losing a race, not a fault worth reporting.
                lock (chunkGate) if (!released)
                    Debug.LogWarning($"Quest deferred chunk {ObjectName}/{RepresentationId} "
                                     + $"part {index}: {error.Message}");
            }

            long refund = 0;
            long refusedBytes = 0;
            lock (chunkGate)
            {
                if (released)
                {
                    // Release already handed this slot's reservation back and
                    // will never look at the slot again. Touching the budget
                    // here would double-free it.
                    chunkJobs[index] = null;
                    return;
                }
                if (decoded == null)
                {
                    refund = chunkReserved[index];
                    chunkReserved[index] = 0;
                    chunkJobs[index] = null;
                }
                else
                {
                    // The estimate is exact in practice; reconcile anyway so a
                    // representation that ever breaks the assumption cannot
                    // drift the budget.
                    var reserved = chunkReserved[index];
                    if (decoded.ByteCount <= reserved)
                    {
                        refund = reserved - decoded.ByteCount;
                        chunkReserved[index] = decoded.ByteCount;
                        chunks[index] = decoded;
                    }
                    else if (ReserveBytes != null
                             && ReserveBytes(decoded.ByteCount - reserved))
                    {
                        chunkReserved[index] = decoded.ByteCount;
                        chunks[index] = decoded;
                    }
                    else
                    {
                        refund = reserved;
                        refusedBytes = decoded.ByteCount;
                        chunkReserved[index] = 0;
                        chunkJobs[index] = null;
                    }
                }
            }
            if (refund > 0) ReleaseBytes?.Invoke(refund);
            // Throwing away a decode that already happened is the most expensive
            // failure in the pipeline and was the one silent one: the slot, the
            // decoder and the pixels are all spent, and the chunk is retried from
            // scratch. Worth a line, especially now that more decodes run at once
            // and each in-flight one holds its chunk twice.
            if (refusedBytes > 0)
                Debug.LogWarning($"Quest chunk decode discarded {ObjectName}/{RepresentationId} "
                                 + $"part {index}: budget refused "
                                 + $"{refusedBytes / 1_000_000.0:F1} MB after decoding");
        }

        /// <summary>
        /// Drops chunks the playhead has passed. A clip is played once, forwards,
        /// so they can never be shown again.
        /// </summary>
        public void ReleaseChunksBefore(int index)
        {
            long freed = 0;
            lock (chunkGate)
            {
                for (var i = 0; i < index && i < chunks.Count; i++)
                {
                    // Only slots with nothing in flight: a decode still running
                    // owns its reservation until it reports back.
                    if (chunkJobs[i] != null && chunks[i] == null) continue;
                    freed += chunkReserved[i];
                    chunkReserved[i] = 0;
                    chunks[i] = null;
                    DiscardSource(i);
                }
            }
            if (freed > 0) ReleaseBytes?.Invoke(freed);
        }

        /// <summary>
        /// Drops everything once the clip can no longer be shown: decoded pixels,
        /// the deferred chunk files, and the geometry window's open handle.
        ///
        /// A clip used to be a few tens of MB of geometry; whole-segment texture
        /// residency is what exhausted the headset, so retiring one has to give
        /// all of it back.
        /// </summary>
        public long Release()
        {
            lock (chunkGate)
            {
                if (released) return 0;
                released = true;
            }
            // Cancel first: a decode that has not reached a worker never starts,
            // and one already running sees `released` and leaves the budget alone
            // because everything it reserved is handed back right here.
            try { retire.Cancel(); } catch (ObjectDisposedException) { }
            Geometry?.Dispose();
            Geometry = null;
            long freed = 0;
            lock (chunkGate)
            {
                for (var i = 0; i < chunks.Count; i++)
                {
                    freed += chunkReserved[i];
                    chunkReserved[i] = 0;
                    chunks[i] = null;
                    DiscardSource(i);
                }
            }
            return freed;
        }

        /// <summary>
        /// Removes a deferred chunk's scratch copy. Chunk sources that were never
        /// moved out of the segment tree are left alone; that tree is deleted as
        /// a unit by the downloader.
        /// </summary>
        void DiscardSource(int index)
        {
            var path = chunkPaths[index];
            if (string.IsNullOrEmpty(path)) return;
            chunkPaths[index] = null;
            try { if (File.Exists(path)) File.Delete(path); }
            catch (Exception error)
            {
                Debug.LogWarning($"Quest could not remove chunk scratch {path}: {error.Message}");
            }
        }

        public bool TryResolve(int frame, out DecodedTextureChunk chunk, out int chunkFrame)
        {
            chunk = null;
            chunkFrame = 0;
            var index = ChunkIndexFor(frame);
            if (index < 0) return false;
            lock (chunkGate) chunk = chunks[index];
            if (chunk == null || chunk.FrameCount <= 0) return false;
            var start = ChunkStartFrame(index);
            chunkFrame = Math.Min(chunk.FrameCount - 1, Math.Max(0, frame - start));
            return true;
        }
    }

    /// <summary>
    /// One decoded 1-second texture chunk, held as tightly packed NV12 in
    /// managed memory.
    ///
    /// The whole point of decoding ahead is that playback owns this data
    /// outright: no MediaCodec instance stays open, so there is nothing to run
    /// out of and nothing to wait on at a chunk boundary. It is the texture
    /// equivalent of the packed geometry frames the Draco path already produces.
    /// </summary>
    public sealed class DecodedTextureChunk
    {
        public int Width { get; }
        public int Height { get; }
        public int FrameCount { get; }
        /// <summary>NV12: a full-size luma plane then an interleaved half-size
        /// chroma plane, repeated per frame with no padding.</summary>
        public byte[] Nv12 { get; }
        /// <summary>Decoder layout report, logged once per chunk so a wrong
        /// readback is visible in the server log rather than only on screen.</summary>
        public string Layout { get; set; }
        public int LumaBytes => Width * Height;
        public int ChromaBytes => Width * Height / 2;
        public int FrameBytes => LumaBytes + ChromaBytes;
        public long ByteCount => Nv12 == null ? 0 : Nv12.LongLength;

        public DecodedTextureChunk(int width, int height, int frameCount, byte[] nv12)
        {
            Width = width;
            Height = height;
            FrameCount = frameCount;
            Nv12 = nv12;
        }

        public int LumaOffset(int frame) => frame * FrameBytes;
        public int ChromaOffset(int frame) => frame * FrameBytes + LumaBytes;
    }

    /// <summary>
    /// Everything one chunk decode cost, and what the component reported about
    /// itself. The five phases sum to the whole native call; InputMs and WaitMs
    /// are subsets of DecodeMs.
    /// </summary>
    public sealed class DecodeProfile
    {
        public int Width, Height, Frames;
        public long Bytes;
        public int ColorFormat, Stride, SliceHeight, MeanLuma, MeanChroma;
        public string Codec;
        public double OpenMs, ConfigureMs, DecodeMs, CopyMs, TeardownMs;
        public double InputMs, WaitMs, FirstFrameMs;
        public int Iterations, IdleWaits, Samples, MaxDepth, OperatingRate, Priority;
        // Whether this chunk ran on a codec the previous chunk left configured,
        // and whether that codec then declined the stream and forced a second
        // decode on a fresh one. A pool that misses every checkout looks exactly
        // like no pool at all in the phase timings, so the two are reported
        // rather than inferred from cfg and free getting smaller.
        public int SessionReused, SessionRetried, LiveSessions;

        public double TotalMs => OpenMs + ConfigureMs + DecodeMs + CopyMs + TeardownMs;
        public double SessionMs => OpenMs + ConfigureMs + TeardownMs;
        public double MsPerFrame => Frames > 0 ? DecodeMs / Frames : 0;
        public double Megapixels => Frames * (double)Width * Height / 1e6;

        /// <summary>The per-chunk log line the streaming path emits.</summary>
        public string Layout =>
            $"fmt=0x{ColorFormat:X} stride={Stride} slice={SliceHeight} "
            + $"meanY={MeanLuma} meanUV={MeanChroma} codec={Codec} "
            + $"open={OpenMs:F1} cfg={ConfigureMs:F1} dec={DecodeMs:F1} "
            + $"copy={CopyMs:F1} free={TeardownMs:F1}ms "
            + $"perFrame={MsPerFrame:F2}ms rate={OperatingRate} prio={Priority} "
            + $"wait={WaitMs:F1} input={InputMs:F1} first={FirstFrameMs:F1}ms "
            + $"iters={Iterations} idle={IdleWaits} samples={Samples} depth={MaxDepth} "
            + $"reuse={SessionReused} retry={SessionRetried} sessions={LiveSessions}";
    }

    /// <summary>
    /// Admission control for hardware decodes, with two deadlines rather than one
    /// queue.
    ///
    /// A chunk the playhead crosses into within a second and a chunk-0 decode for
    /// a segment the buffer puts seconds away used to share a single FIFO
    /// semaphore. Nine of the patient ones routinely sat in front of nine urgent
    /// ones, so prepare latency grew to about four seconds and every object froze
    /// through the first half of its second chunk - even though the decoder was
    /// running at well under half its measured throughput. Serving urgent waiters
    /// first removes the inversion.
    ///
    /// The slot count used to stay small on the assumption that one video decode
    /// block means concurrency cannot add throughput. That is wrong up to about
    /// four slots - aggregate scaled 82 -> 158 -> 248 -> 302 frames/s at 92%
    /// efficiency - and right after it: eight slots managed only 318 frames/s,
    /// 39% efficiency, while inflating every per-session phase 2x on a
    /// oversubscribed CPU. Four is the knee. Nine objects at 30 fps demand 270
    /// frames/s, so the ceiling sits only ~15% above the load and the remaining
    /// headroom has to come from fewer sessions or fewer pixels, not more slots.
    /// </summary>
    sealed class DecodeGate
    {
        readonly object gate = new();
        readonly Queue<TaskCompletionSource<bool>> urgent = new();
        readonly Queue<TaskCompletionSource<bool>> background = new();
        int free;

        /// <summary>Configured slot count, for reporting what took effect.</summary>
        public int Slots { get; }

        public DecodeGate(int slots) => free = Slots = Math.Max(1, slots);

        public Task WaitAsync(bool isUrgent, CancellationToken token)
        {
            TaskCompletionSource<bool> waiter;
            lock (gate)
            {
                if (free > 0)
                {
                    free--;
                    return Task.CompletedTask;
                }
                waiter = new TaskCompletionSource<bool>(
                    TaskCreationOptions.RunContinuationsAsynchronously);
                (isUrgent ? urgent : background).Enqueue(waiter);
            }
            if (token.CanBeCanceled) token.Register(() => waiter.TrySetCanceled(token));
            return waiter.Task;
        }

        public void Release()
        {
            while (true)
            {
                TaskCompletionSource<bool> next;
                lock (gate)
                {
                    next = Dequeue(urgent) ?? Dequeue(background);
                    if (next == null)
                    {
                        free++;
                        return;
                    }
                }
                // A waiter cancelled while queued never takes the slot, so hand it
                // to the next one instead of losing it.
                if (next.TrySetResult(true)) return;
            }
        }

        static TaskCompletionSource<bool> Dequeue(Queue<TaskCompletionSource<bool>> queue)
        {
            while (queue.Count > 0)
            {
                var waiter = queue.Dequeue();
                if (!waiter.Task.IsCompleted) return waiter;
            }
            return null;
        }
    }

    /// <summary>
    /// Decodes a texture chunk in one burst through the NDK media APIs and hands
    /// the frames back, releasing the hardware decoder immediately.
    /// </summary>
    public static class TextureChunkDecoder
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        const string Library = "vs4d_video";
        [DllImport(Library)] static extern IntPtr vs4d_video_decode_tuned(string path,
            int operatingRate, int priority);
        // Same decode over a codec that outlives the chunk. A separate entry
        // point rather than a flag, so a library built before the pool existed
        // fails as a missing symbol instead of silently ignoring the request.
        [DllImport(Library)] static extern IntPtr vs4d_video_decode_pooled(string path,
            int operatingRate, int priority);
        [DllImport(Library)] static extern void vs4d_video_pool_configure(int sessions);
        [DllImport(Library)] static extern void vs4d_video_pool_drain();
        [DllImport(Library)] static extern void vs4d_video_session_info(IntPtr handle,
            out int reused, out int retried, out int liveSessions);
        [DllImport(Library)] static extern void vs4d_video_info(IntPtr handle, out int width,
            out int height, out int frames, out int byteCount);
        [DllImport(Library)] static extern IntPtr vs4d_video_error(IntPtr handle);
        [DllImport(Library)] static extern void vs4d_video_layout(IntPtr handle,
            out int colorFormat, out int stride, out int sliceHeight,
            out int meanLuma, out int meanChroma);
        [DllImport(Library)] static extern int vs4d_video_copy(IntPtr handle, byte[] destination,
            int capacity);
        [DllImport(Library)] static extern IntPtr vs4d_video_codec(IntPtr handle);
        [DllImport(Library)] static extern void vs4d_video_profile(IntPtr handle,
            out int openUs, out int configureUs, out int decodeUs, out int copyUs,
            out int teardownUs);
        [DllImport(Library)] static extern void vs4d_video_loop(IntPtr handle,
            out int iterations, out int idleWaits, out int samples, out int maxDepth,
            out int inputUs, out int waitUs, out int firstFrameUs, out int operatingRate,
            out int priority);
        [DllImport(Library)] static extern void vs4d_video_release(IntPtr handle);
#endif

        // Bounds instantaneous decoder use without bounding how far ahead the
        // buffer runs, which is the whole separation the live-VideoPlayer design
        // could not make.
        static DecodeGate workers = new(8);

        // The ceiling is a memory limit, not a decoder limit. Each in-flight
        // decode transiently holds its chunk twice - the native vector plus the
        // managed array it is copied into - so at 960 square every slot can cost
        // 83 MB on top of the resident texture budget. Sixteen slots is 1.3 GB of
        // transient, which is why raising this any further wants the staging path
        // to reserve before decoding the way RequestChunk already does.
        public static void ConfigureWorkers(int count)
        {
            workers = new DecodeGate(Mathf.Clamp(count, 1, 16));
            // The session cap has to clear the slot count, not match it: a
            // session that is decoding cannot be checked out, so a cap equal to
            // the slots leaves nothing on the shelf and every chunk builds its
            // own codec while evicting someone else's. Simulated against this
            // scene's resolution mix the hit rate runs 42% at cap == slots, 86%
            // at slots + 2 and 96% at slots + 4, where it flattens. Measured on
            // the headset at slots + 4: 98% hits, no retries, and the pool at
            // its cap of eight for 91% of the run.
            //
            // An idle session does hold its output buffers - 11-17 MB at 960
            // square, 25-37 MB at 1440 - but trimming the cap is the wrong lever
            // for that. The chunk itself is held twice while Decode copies the
            // native buffer into a managed array, which is 83 MB per in-flight
            // decode at 960 square and 449 MB/s of large-object churn; one
            // session's buffers are noise beside it.
#if UNITY_ANDROID && !UNITY_EDITOR
            vs4d_video_pool_configure(workers.Slots + 4);
#endif
        }

        // What to ask the hardware decoder for. Held here rather than baked into
        // the native side so a run can vary them without a rebuild; see
        // QuestClientConfig.videoOperatingRate for why they are separable.
        static int operatingRateSetting = 32767;
        static int prioritySetting = 1;

        public static void ConfigureHints(int operatingRate, int priority)
        {
            operatingRateSetting = operatingRate;
            prioritySetting = priority;
            // Pooled sessions are keyed on the hints they were started with, so
            // changing the hints leaves every one of them unmatchable - they
            // would sit in the pool occupying the cap until eviction reached
            // them, while every chunk missed. Dropping them here is cheaper and
            // says what is meant.
#if UNITY_ANDROID && !UNITY_EDITOR
            vs4d_video_pool_drain();
#endif
        }

        /// <summary>
        /// The slot count in force, so a capacity sweep can drive the decoder at
        /// the concurrency the streaming path will actually allow rather than at
        /// a number of its own choosing.
        /// </summary>
        public static int WorkerSlots => workers.Slots;

        public static string DescribeSettings() =>
            $"workers={workers.Slots} operatingRate={operatingRateSetting} "
            + $"priority={prioritySetting}";

        /// <summary>
        /// <paramref name="urgent"/> marks a chunk the playhead reaches within a
        /// second, as opposed to a chunk-0 decode for a segment the buffer puts
        /// seconds away. Without the distinction the urgent ones queue behind the
        /// others and land after the boundary they were meant to cover.
        /// </summary>
        public static async Task<DecodedTextureChunk> DecodeAsync(string path,
            CancellationToken token, bool urgent = false)
        {
            // Queueing delay is invisible to the decoder itself, and it is the
            // difference between "the hardware is too slow" and "nine objects
            // asked at once". Prepare latency is the sum of this and the decode.
            var queued = System.Diagnostics.Stopwatch.StartNew();
            await workers.WaitAsync(urgent, token);
            var gateMs = queued.ElapsedMilliseconds;
            try
            {
                // A dedicated thread, not the pool. A decode blocks its thread
                // for a few hundred milliseconds, and eight of those on an
                // eight-core headset left nothing for the geometry windows to
                // refill on - which showed up as geometry-window underruns at
                // exactly the moments texture decoding was busiest. The
                // semaphore already bounds how many exist at once.
                var chunk = await Task.Factory.StartNew(() => Decode(path), token,
                    TaskCreationOptions.LongRunning, TaskScheduler.Default);
                if (chunk != null) chunk.Layout += $" gate={gateMs}ms";
                return chunk;
            }
            finally { workers.Release(); }
        }

        /// <summary>
        /// Decodes a chunk and reports the cost, without copying the pixels out.
        ///
        /// For capacity measurement only. The managed copy is skipped so a
        /// concurrency sweep holds one chunk per in-flight decode instead of two:
        /// at 1440 square that is the difference between 746 MB of transient at
        /// eight concurrent and 1.5 GB, and the app is force-killed well before
        /// the latter. <see cref="DecodeProfile.CopyMs"/> is still the native
        /// readback out of the decoder's buffers, which is the part that scales
        /// with pixels; only the second copy into managed memory is absent.
        ///
        /// Deliberately unpooled. The sweep decodes one file over and over, so a
        /// pool would hit every time after the first and the ceiling it reported
        /// would be a ceiling no streaming workload can reach. What the hardware
        /// can do and what session reuse saves are separate questions, and this
        /// answers the first.
        /// </summary>
        public static DecodeProfile DecodeProfileOnly(string path)
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            var handle = vs4d_video_decode_tuned(path, operatingRateSetting, prioritySetting);
            if (handle == IntPtr.Zero)
                throw new InvalidOperationException($"texture decoder rejected {path}");
            try
            {
                var error = vs4d_video_error(handle);
                if (error != IntPtr.Zero)
                    throw new InvalidOperationException(
                        $"{Marshal.PtrToStringAnsi(error)} ({path})");
                return ReadProfile(handle, path);
            }
            finally { vs4d_video_release(handle); }
#else
            throw new PlatformNotSupportedException(
                "texture chunk decoding is available in the Quest Android build");
#endif
        }

#if UNITY_ANDROID && !UNITY_EDITOR
        /// <summary>
        /// Pulls every counter off a decoded handle. Shared so the streaming
        /// layout line and the benchmark cannot drift apart and report the same
        /// measurement differently.
        /// </summary>
        static DecodeProfile ReadProfile(IntPtr handle, string path)
        {
            vs4d_video_info(handle, out var width, out var height, out var frames,
                out var byteCount);
            if (width <= 0 || height <= 0 || frames <= 0 || byteCount <= 0)
                throw new InvalidOperationException($"texture decoder returned nothing for {path}");
            vs4d_video_layout(handle, out var colorFormat, out var stride,
                out var sliceHeight, out var meanLuma, out var meanChroma);
            // Read before the handle is released; both point into it.
            var codecPtr = vs4d_video_codec(handle);
            vs4d_video_profile(handle, out var openUs, out var configureUs,
                out var decodeUs, out var copyUs, out var teardownUs);
            vs4d_video_loop(handle, out var iterations, out var idleWaits,
                out var samples, out var maxDepth, out var inputUs, out var waitUs,
                out var firstFrameUs, out var operatingRate, out var priority);
            vs4d_video_session_info(handle, out var reused, out var retried,
                out var liveSessions);
            return new DecodeProfile
            {
                Width = width,
                Height = height,
                Frames = frames,
                Bytes = byteCount,
                ColorFormat = colorFormat,
                Stride = stride,
                SliceHeight = sliceHeight,
                MeanLuma = meanLuma,
                MeanChroma = meanChroma,
                Codec = codecPtr == IntPtr.Zero ? "?" : Marshal.PtrToStringAnsi(codecPtr),
                OpenMs = openUs / 1000.0,
                ConfigureMs = configureUs / 1000.0,
                DecodeMs = decodeUs / 1000.0,
                CopyMs = copyUs / 1000.0,
                TeardownMs = teardownUs / 1000.0,
                InputMs = inputUs / 1000.0,
                WaitMs = waitUs / 1000.0,
                FirstFrameMs = firstFrameUs / 1000.0,
                Iterations = iterations,
                IdleWaits = idleWaits,
                Samples = samples,
                MaxDepth = maxDepth,
                OperatingRate = operatingRate,
                Priority = priority,
                SessionReused = reused,
                SessionRetried = retried,
                LiveSessions = liveSessions,
            };
        }
#endif

        /// <summary>
        /// The streaming path, and the only caller that pools. Building and
        /// destroying a codec per chunk cost 103 ms of the 441 ms a chunk held
        /// its slot - a quarter of the decoder's time spent on a component the
        /// next chunk immediately rebuilt with the same parameters.
        /// </summary>
        public static DecodedTextureChunk Decode(string path)
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            var handle = vs4d_video_decode_pooled(path, operatingRateSetting, prioritySetting);
            if (handle == IntPtr.Zero)
                throw new InvalidOperationException($"texture decoder rejected {path}");
            try
            {
                var error = vs4d_video_error(handle);
                if (error != IntPtr.Zero)
                    throw new InvalidOperationException(
                        $"{Marshal.PtrToStringAnsi(error)} ({path})");
                var profile = ReadProfile(handle, path);
                var nv12 = new byte[profile.Bytes];
                if (vs4d_video_copy(handle, nv12, (int)profile.Bytes) != profile.Bytes)
                    throw new InvalidOperationException($"short texture copy for {path}");
                return new DecodedTextureChunk(profile.Width, profile.Height,
                    profile.Frames, nv12) { Layout = profile.Layout };
            }
            finally { vs4d_video_release(handle); }
#else
            throw new PlatformNotSupportedException(
                "texture chunk decoding is available in the Quest Android build");
#endif
        }
    }
}
