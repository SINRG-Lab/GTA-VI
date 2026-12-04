using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net.Sockets;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;

namespace Vs4d.Quest
{
    public sealed class BaselineStreamClient : IDisposable
    {
        readonly string host;
        readonly int port;
        readonly int timeoutMs;
        readonly int maximumBytes;
        readonly string livoScratchRoot;
        readonly object sync = new();
        readonly TaskCompletionSource<BaselineConnectionHeader> connected = new(
            TaskCreationOptions.RunContinuationsAsynchronously);
        TcpClient tcp;
        NetworkStream stream;
        Thread reader;
        Thread decoder;
        BlockingCollection<ReceivedMessage> receiveQueue;
        BaselineNative reconstruction;
        LivoNative livoReconstruction;
        readonly Queue<LivoDecodedSegment> livoSegments = new();
        BaselineTileAbr tileAbr;
        BaselineDecodedFrame latest;
        long presentationDeadline;
        bool IndependentPointFrames => Header.Mode == BaselineMode.NAVA || Header.Mode == BaselineMode.ViVo;
        Exception failure;
        bool stopped;
        volatile bool inputComplete;
        volatile bool decodeComplete;
        long receivedBytes;
        long decodedFrames;
        readonly BandwidthEstimator bandwidth;
        BaselineTileSelection[] cachedSelections;
        long selectionRequestedFrame = -5;
        int selectionBusy;
        readonly object streamWriteSync = new();

        sealed class ReceivedMessage
        {
            public byte[] Payload;
            public long ReceivedAtTicks;
            public long ReceiveStartedTicks;
        }

        public BaselineConnectionHeader Header { get; private set; }
        public long ReceivedBytes => Interlocked.Read(ref receivedBytes);
        public long DecodedFrames => Interlocked.Read(ref decodedFrames);
        // Unlike the configured value, this follows the delivered baseline TCP
        // stream and therefore responds to the server-side Quest trace shaper.
        public float EstimatedBandwidthMbps => (float)bandwidth.EstimatedMbps;
        public Exception Failure { get { lock (sync) return failure; } }
        public bool InputComplete => inputComplete;
        public bool DecodeComplete => decodeComplete;

        public BaselineStreamClient(string host, int port, int timeoutMs, int maximumBytes,
            float initialBandwidthMbps, string livoScratchRoot)
        {
            this.host = host;
            this.port = port;
            this.timeoutMs = timeoutMs;
            this.maximumBytes = maximumBytes;
            this.livoScratchRoot = livoScratchRoot
                ?? throw new ArgumentNullException(nameof(livoScratchRoot));
            bandwidth = new BandwidthEstimator(Math.Max(0.001, initialBandwidthMbps));
        }

        public Task<BaselineConnectionHeader> Start(CancellationToken token)
        {
            reader = new Thread(() => ReadLoop(token))
            { Name = "Vs4d baseline TCP", IsBackground = true,
                Priority = System.Threading.ThreadPriority.AboveNormal };
            reader.Start();
            return connected.Task;
        }

        void ReadLoop(CancellationToken token)
        {
            try
            {
                tcp = new TcpClient { ReceiveBufferSize = Math.Min(maximumBytes, 8 * 1024 * 1024), NoDelay = true };
                var connect = tcp.ConnectAsync(host, port);
                if (!connect.Wait(timeoutMs, token)) throw new TimeoutException($"Baseline TCP connection timed out after {timeoutMs} ms");
                stream = tcp.GetStream();
                using var registration = token.Register(StopSocket);
                var headerPayload = BaselineProtocol.ReadMessage(stream, maximumBytes);
                Interlocked.Add(ref receivedBytes, headerPayload.Length + 4L);
                Header = BaselineProtocol.ParseConnection(headerPayload);
                if (Header.TileAbr != null) tileAbr = new BaselineTileAbr(Header.TileAbr);
                if (Header.Mode == BaselineMode.LiVo)
                    livoReconstruction = new LivoNative(Header, Header.LivoMaxDepthMm);
                else
                    reconstruction = new BaselineNative(Header);
                // The spatially chunked ViVo and NAVA frames can take longer
                // to decode than to receive. Keep
                // network reception independent so subsequent frames cannot
                // accumulate in the kernel socket buffer and appear to arrive
                // at memory speed. The queue is bounded: dependency frames are
                // never dropped and prolonged decode pressure reaches TCP as
                // backpressure. Other baseline modes need only a small queue
                // because they do not use measured goodput for tile ABR.
                // LiVo messages expand substantially when two videos per
                // object become NV12, so only three encoded segments may wait.
                receiveQueue = new BlockingCollection<ReceivedMessage>(
                    Header.Mode == BaselineMode.LiVo ? 3
                    : Header.Mode == BaselineMode.ViVo || Header.Mode == BaselineMode.NAVA ? 64 : 4);
                decoder = new Thread(() => DecodeLoop(token))
                {
                    Name = "Vs4d baseline decode",
                    IsBackground = true,
                    Priority = System.Threading.ThreadPriority.AboveNormal
                };
                decoder.Start();
                connected.TrySetResult(Header);
                while (!token.IsCancellationRequested && !stopped)
                {
                    var receiveStarted = DateTime.UtcNow.Ticks;
                    var payload = BaselineProtocol.ReadMessage(stream, maximumBytes,
                        out var payloadTransferTicks);
                    var receivedAt = DateTime.UtcNow.Ticks;
                    Interlocked.Add(ref receivedBytes, payload.Length + 4L);
                    ObserveDeliveredGoodput(payload.Length + 4L, payloadTransferTicks);
                    receiveQueue.Add(new ReceivedMessage
                    {
                        Payload = payload,
                        ReceivedAtTicks = receivedAt,
                        ReceiveStartedTicks = receiveStarted
                    }, token);
                }
            }
            catch (Exception error)
            {
                if (token.IsCancellationRequested || stopped) connected.TrySetCanceled();
                else
                {
                    // A decoder failure closes the socket to wake this reader.
                    // Preserve that first, actionable exception instead of
                    // replacing it with the resulting "interrupted" read.
                    lock (sync)
                        if (failure == null) failure = error;
                    connected.TrySetException(error);
                }
            }
            finally
            {
                inputComplete = true;
                try { receiveQueue?.CompleteAdding(); } catch (ObjectDisposedException) { }
                // A disconnected run is terminal. Reconnect creates a new
                // BaselineStreamClient and therefore starts at frame zero.
                StopSocket();
            }
        }

        void DecodeLoop(CancellationToken token)
        {
            long expectedFrame = 0;
            try
            {
                foreach (var message in receiveQueue.GetConsumingEnumerable(token))
                {
                    var protocolStarted = DateTime.UtcNow.Ticks;
                    if (Header.Mode == BaselineMode.LiVo)
                    {
                        while (!token.IsCancellationRequested && !stopped)
                        {
                            lock (sync)
                                if (livoSegments.Count < 2) break;
                            if (token.WaitHandle.WaitOne(5)) token.ThrowIfCancellationRequested();
                        }
                        var wireSegment = BaselineProtocol.ParseLivoSegment(message.Payload);
                        var protocolFinished = DateTime.UtcNow.Ticks;
                        if ((long)wireSegment.SegmentId != expectedFrame)
                            throw new InvalidDataException(
                                $"Expected LiVo segment {expectedFrame}, received {wireSegment.SegmentId}");
                        var decodedSegment = DecodeLivoSegment(wireSegment, token);
                        decodedSegment.PayloadBytes = message.Payload.Length + 4;
                        decodedSegment.ReceivedTicks = message.ReceivedAtTicks;
                        decodedSegment.ReceiveDurationTicks = message.ReceivedAtTicks
                                                               - message.ReceiveStartedTicks;
                        decodedSegment.ProtocolDurationTicks = protocolFinished - protocolStarted;
                        lock (sync) livoSegments.Enqueue(decodedSegment);
                        expectedFrame++;
                        Interlocked.Add(ref decodedFrames, decodedSegment.FrameCount);
                        continue;
                    }
                    var wire = BaselineProtocol.ParseFrame(message.Payload);
                    var decodeStarted = DateTime.UtcNow.Ticks;
                    if ((long)wire.FrameId != expectedFrame)
                        throw new InvalidDataException(
                            $"Expected dependency frame {expectedFrame}, received {wire.FrameId}");
                    if (IndependentPointFrames && wire.Type != BaselineFrameType.Keyframe)
                        throw new InvalidDataException("Expected an independent point-cloud frame");
                    // Only skip when a newer in-order packet has actually arrived and is due.
                    if (IndependentPointFrames && expectedFrame < Interlocked.Read(ref presentationDeadline)
                        && receiveQueue.Count > 0)
                    {
                        expectedFrame++;
                        continue;
                    }
                    BaselineDecodedFrame decoded;
                    lock (sync)
                    {
                        // Keep the newest eligible snapshot. A future frame must never
                        // overwrite one that the presentation clock can already use.
                        while (latest != null && (!IndependentPointFrames || expectedFrame > presentationDeadline)
                               && !token.IsCancellationRequested && !stopped)
                            Monitor.Wait(sync, 5);
                        token.ThrowIfCancellationRequested();
                        if (stopped) return;
                        decoded = reconstruction.Apply(wire,
                            message.ReceivedAtTicks, decodeStarted);
                        decoded.PayloadBytes = message.Payload.Length + 4;
                        decoded.ReceiveDurationTicks = message.ReceivedAtTicks
                                                      - message.ReceiveStartedTicks;
                        decoded.ProtocolDurationTicks = decodeStarted - protocolStarted;
                        long points = 0;
                        foreach (var record in wire.Records) points += record.PointCount;
                        decoded.PointCount = points;
                        latest = decoded;
                    }
                    expectedFrame++;
                    Interlocked.Increment(ref decodedFrames);
                }
            }
            catch (OperationCanceledException) when (token.IsCancellationRequested || stopped)
            {
            }
            catch (Exception error)
            {
                if (!token.IsCancellationRequested && !stopped)
                {
                    lock (sync)
                        if (failure == null) failure = error;
                    connected.TrySetException(error);
                }
                StopSocket();
            }
            finally { decodeComplete = true; }
        }

        LivoDecodedSegment DecodeLivoSegment(LivoWireSegment wire, CancellationToken token)
        {
            var started = DateTime.UtcNow.Ticks;
            var records = new LivoDecodedObjectSegment[wire.Records.Length];
            // Application.temporaryCachePath is a Unity API and cannot be read
            // on this decoder thread. The main thread resolves this root before
            // BaselineStreamClient starts.
            Directory.CreateDirectory(livoScratchRoot);
            Parallel.For(0, wire.Records.Length,
                new ParallelOptions { MaxDegreeOfParallelism = 2, CancellationToken = token }, index =>
            {
                var source = wire.Records[index];
                var stem = Path.Combine(livoScratchRoot,
                    $"{wire.SegmentId}_{source.ObjectId}_{Guid.NewGuid():N}");
                var colorPath = stem + "_color.mp4";
                var depthPath = stem + "_depth.mp4";
                try
                {
                    File.WriteAllBytes(colorPath, source.Color);
                    bool metric = LivoNative.HasMetricDepth(source.Depth);
                    var colorJob = TextureChunkDecoder.DecodeAsync(colorPath, token, urgent: true);
                    DecodedTextureChunk depth = null;
                    if (!metric)
                    {
                        File.WriteAllBytes(depthPath, source.Depth);
                        var depthJob = TextureChunkDecoder.DecodeAsync(depthPath, token, urgent: true);
                        Task.WaitAll(new Task[] { colorJob, depthJob }, token);
                        depth = depthJob.Result;
                    }
                    var color = colorJob.GetAwaiter().GetResult();
                    if (color.FrameCount < source.FrameCount || (!metric && depth.FrameCount < source.FrameCount))
                        throw new InvalidDataException("LiVo decoder returned too few frames");
                    var obj = Array.Find(Header.Objects, value => value.ObjectId == source.ObjectId);
                    if (obj == null || obj.Cameras.Length == 0)
                        throw new InvalidDataException("LiVo segment has no camera calibration");
                    int columns = (int)Math.Ceiling(Math.Sqrt(obj.Cameras.Length));
                    int rows = (obj.Cameras.Length + columns - 1) / columns;
                    if (color.Width <= 0 || color.Height <= 0
                        || color.Width % 2 != 0 || color.Height % 2 != 0
                        || color.Width % columns != 0 || color.Height % rows != 0
                        || color.Width / columns > Header.Width || color.Height / rows > Header.Height
                        || (!metric && (depth.Width != color.Width * 2 || depth.Height != color.Height)))
                        throw new InvalidDataException(
                            $"LiVo video dimensions differ: color={color.Width}x{color.Height}, "
                            + $"depth={depth?.Width}x{depth?.Height}");
                    records[index] = new LivoDecodedObjectSegment
                    {
                        ObjectId = source.ObjectId, RepresentationId = source.RepresentationId,
                        FrameCount = source.FrameCount,
                        Color = color, Depth = depth,
                        MetricDepthMm = metric ? LivoNative.DecodeMetricDepth(source.Depth, color.Width,
                            color.Height, obj.Cameras.Length, source.FrameCount) : null
                    };
                }
                finally
                {
                    try { File.Delete(colorPath); } catch { }
                    try { File.Delete(depthPath); } catch { }
                }
            });
            return new LivoDecodedSegment
            {
                SegmentId = wire.SegmentId, SourceTimestampNs = wire.SourceTimestampNs,
                MasterStartFrame = wire.MasterStartFrame, FrameCount = wire.FrameCount,
                Records = records, DecodeDurationTicks = DateTime.UtcNow.Ticks - started
            };
        }

        void ObserveDeliveredGoodput(long count, long payloadTransferTicks)
        {
            var elapsedMilliseconds = payloadTransferTicks * 1000.0
                                      / System.Diagnostics.Stopwatch.Frequency;
            // Ignore packets that were already buffered or too small to time
            // reliably. A 0.5-1 MB ViVo frame under a 100-300 Mbps trace takes
            // tens of milliseconds and produces a valid saturated sample.
            bandwidth.ObserveSegmentGoodput(Math.Max(0, count),
                elapsedMilliseconds, 0);
        }

        public bool TrySnapshotAfter(long displayedFrame, long dueFrame, out BaselineDecodedFrame frame)
        {
            lock (sync)
            {
                Interlocked.Exchange(ref presentationDeadline, dueFrame);
                Monitor.PulseAll(sync);
                if (Header?.Mode == BaselineMode.LiVo)
                {
                    LivoDecodedSegment segment = null;
                    while (livoSegments.Count > 0 && livoSegments.Peek().MasterStartFrame <= dueFrame)
                    {
                        segment = livoSegments.Peek();
                        if (segment.MasterStartFrame + segment.FrameCount - 1 > dueFrame) break;
                        livoSegments.Dequeue();
                    }
                    var next = segment == null ? -1L : Math.Min(dueFrame,
                        (long)segment.MasterStartFrame + segment.FrameCount - 1);
                    if (next <= displayedFrame || segment == null)
                    {
                        frame = null;
                        return false;
                    }
                    frame = livoReconstruction.Reconstruct(
                        segment, (int)(next - segment.MasterStartFrame));
                    return true;
                }
                if (latest == null || (long)latest.FrameId <= displayedFrame
                    || (IndependentPointFrames && (long)latest.FrameId > dueFrame))
                {
                    frame = null;
                    return false;
                }
                frame = latest;
                frame.Objects = reconstruction.SnapshotObjects();
                latest = null;
                Monitor.PulseAll(sync);
            }
            return true;
        }

        public void SendFeedback(ulong displayedFrame, float measuredFps, uint repeats)
        {
            SendFeedback(displayedFrame, measuredFps, repeats, null, null, null);
        }

        public void SendFeedback(ulong displayedFrame, float measuredFps, uint repeats,
            Vector3? viewPosition, Vector3? viewForward, float? bandwidthMbps)
        {
            SendFeedbackPacket(displayedFrame, measuredFps, repeats, viewPosition,
                viewForward, bandwidthMbps, null, null, null, null, null);
        }

        public void SendLivoFeedback(ulong displayedFrame, float measuredFps, uint repeats,
            Vector3 viewPosition, Vector3 viewForward, float bandwidthMbps,
            Vector3 viewUp, float verticalFovDegrees, float aspect, float near, float far)
        {
            SendFeedbackPacket(displayedFrame, measuredFps, repeats, viewPosition,
                viewForward, bandwidthMbps, viewUp, verticalFovDegrees, aspect, near, far);
        }

        void SendFeedbackPacket(ulong displayedFrame, float measuredFps, uint repeats,
            Vector3? viewPosition, Vector3? viewForward, float? bandwidthMbps,
            Vector3? viewUp, float? verticalFovDegrees, float? aspect, float? near, float? far)
        {
            var selections = Volatile.Read(ref cachedSelections);
            if (tileAbr != null && viewPosition.HasValue && viewForward.HasValue
                && bandwidthMbps.HasValue)
            {
                var frame = (long)displayedFrame;
                // The original synchronous selector ran its occlusion search
                // on Unity's render-driving thread for every displayed frame.
                // Hold a decision for five frames (one DeltaStream GOP) and
                // calculate its replacement off-thread. Feedback itself still
                // goes out every frame and the server keeps using the newest
                // completed selection.
                if (frame - Interlocked.Read(ref selectionRequestedFrame) >= 5
                    && Interlocked.CompareExchange(ref selectionBusy, 1, 0) == 0)
                {
                    Interlocked.Exchange(ref selectionRequestedFrame, frame);
                    var position = viewPosition.Value;
                    var forward = viewForward.Value;
                    var capacity = bandwidthMbps.Value;
                    var fps = (double)Header.FpsNumerator / Header.FpsDenominator;
                    _ = Task.Run(() =>
                    {
                        try
                        {
                            // Send unmodified DV/VV/OV priorities. The server
                            // knows the exact current-frame Draco sizes and fits
                            // these priorities once against the global budget;
                            // fitting here against sequence-wide maximum sizes
                            // forced every tile to the lowest representation.
                            var next = tileAbr.Select(position, forward, capacity, fps,
                                fitThroughput: false);
                            Volatile.Write(ref cachedSelections, next);
                        }
                        catch (Exception error)
                        {
                            lock (sync)
                                if (failure == null) failure = error;
                        }
                        finally { Volatile.Write(ref selectionBusy, 0); }
                    });
                }
            }
            var packet = BaselineProtocol.Feedback(displayedFrame, measuredFps, repeats,
                viewPosition, viewForward, bandwidthMbps, selections, viewUp,
                verticalFovDegrees, aspect, near, far);
            lock (streamWriteSync)
            {
                if (stream == null || !stream.CanWrite) return;
                stream.Write(packet, 0, packet.Length);
            }
        }

        void StopSocket()
        {
            try { tcp?.Close(); } catch { }
        }

        public void Dispose()
        {
            stopped = true;
            lock (sync) Monitor.PulseAll(sync);
            StopSocket();
            try { receiveQueue?.CompleteAdding(); } catch (ObjectDisposedException) { }
            if (reader != null && reader.IsAlive) reader.Join(1000);
            if (decoder != null && decoder.IsAlive) decoder.Join(1000);
            receiveQueue?.Dispose();
            reconstruction?.Dispose();
            livoReconstruction?.Dispose();
        }
    }

    public sealed class BaselineFreezeCounter
    {
        public long PresentedFrames { get; private set; }
        public long RepeatedFrames { get; private set; }
        public double FreezeSeconds { get; private set; }
        public long FreezeEvents { get; private set; }
        public double LongestFreezeSeconds { get; private set; }
        double currentFreezeSeconds;
        public bool Observe(bool advanced, double intervalSeconds, int slots = 1)
        {
            slots = Math.Max(1, slots);
            PresentedFrames += slots;
            // If Unity delivered several source-time slots in one Update, only
            // the last can contain a newly uploaded frame. The preceding slots
            // were visible holds and belong in stall/repeat accounting.
            var repeats = advanced ? slots - 1 : slots;
            if (repeats <= 0)
            {
                currentFreezeSeconds = 0;
                return false;
            }
            if (currentFreezeSeconds <= 0) FreezeEvents++;
            RepeatedFrames += repeats;
            var interval = Math.Max(0, intervalSeconds) * repeats;
            FreezeSeconds += interval;
            currentFreezeSeconds += interval;
            LongestFreezeSeconds = Math.Max(LongestFreezeSeconds, currentFreezeSeconds);
            if (advanced) currentFreezeSeconds = 0;
            return true;
        }
        public double FreezeRatio => PresentedFrames == 0 ? 0 : (double)RepeatedFrames / PresentedFrames;
        public void Reset()
        {
            PresentedFrames = 0;
            RepeatedFrames = 0;
            FreezeSeconds = 0;
            FreezeEvents = 0;
            LongestFreezeSeconds = 0;
            currentFreezeSeconds = 0;
        }
    }

    /// <summary>
    /// Pipeline-independent content motion accounting. One observation is one
    /// application presentation callback: an object receives one advanced
    /// frame only when that callback installs new source content for it. Source
    /// slots skipped between callbacks are therefore holds, not advances.
    /// </summary>
    public sealed class ObjectAdvanceCounter
    {
        readonly Dictionary<string, long> advancedFrames = new();
        public long Callbacks { get; private set; }
        public long StrictAdvancedFrames { get; private set; }
        public double WeightedAdvancedFrames { get; private set; }
        public IReadOnlyDictionary<string, long> AdvancedFrames => advancedFrames;

        public bool Observe(IReadOnlyDictionary<string, bool> advanced,
            IReadOnlyDictionary<string, float> weights = null)
        {
            if (advanced == null || advanced.Count == 0) return false;
            Callbacks++;
            var allAdvanced = true;
            foreach (var pair in advanced)
            {
                if (!advancedFrames.ContainsKey(pair.Key)) advancedFrames[pair.Key] = 0;
                if (pair.Value) advancedFrames[pair.Key]++;
                else allAdvanced = false;
            }
            if (allAdvanced) StrictAdvancedFrames++;

            var totalWeight = 0.0;
            var advancedWeight = 0.0;
            if (weights != null)
            {
                foreach (var pair in advanced)
                {
                    if (!weights.TryGetValue(pair.Key, out var raw)
                        || float.IsNaN(raw) || float.IsInfinity(raw) || raw <= 0) continue;
                    totalWeight += raw;
                    if (pair.Value) advancedWeight += raw;
                }
            }
            // Atomic baselines do not need spatial weights because every object
            // shares the same state. Uniform fallback also keeps incomplete or
            // legacy manifests measurable instead of silently returning zero.
            WeightedAdvancedFrames += totalWeight > 0
                ? advancedWeight / totalWeight
                : (double)advanced.Count(pair => pair.Value) / advanced.Count;
            return allAdvanced;
        }

        public Dictionary<string, double> PerObjectFps(double durationSeconds)
        {
            var duration = Math.Max(0.001, durationSeconds);
            return advancedFrames.ToDictionary(
                pair => pair.Key, pair => pair.Value / duration);
        }

        public double WeightedFps(double durationSeconds) =>
            WeightedAdvancedFrames / Math.Max(0.001, durationSeconds);

        public void Reset()
        {
            advancedFrames.Clear();
            Callbacks = StrictAdvancedFrames = 0;
            WeightedAdvancedFrames = 0;
        }
    }
}
