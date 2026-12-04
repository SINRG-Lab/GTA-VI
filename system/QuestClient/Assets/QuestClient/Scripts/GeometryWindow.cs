using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using UnityEngine;

namespace Vs4d.Quest
{
    /// <summary>
    /// The geometry a clip can show, as a moving window rather than a container.
    ///
    /// A clip used to hold all sixty decoded frames from the moment it was
    /// prepared until it retired, so residency was frames-per-segment times
    /// segments-in-flight - which is why buffering deeper made stalling worse
    /// instead of better. A window costs frames-per-window times objects and is
    /// independent of buffer depth.
    ///
    /// Peek is called from the render loop and never blocks or does I/O. A frame
    /// that has not arrived yet reads as null, which the caller reports as a
    /// starved object; that is the same failure the old design had, just at
    /// window granularity instead of segment granularity.
    /// </summary>
    public abstract class GeometrySource : IDisposable
    {
        public abstract int Count { get; }
        public abstract long ResidentBytes { get; }

        /// <summary>The frame if it is resident, otherwise null. Never blocks.</summary>
        public abstract PackedGeometryFrame Peek(int frame);

        /// <summary>
        /// Moves the window so it starts at <paramref name="frame"/>, dropping
        /// what is behind and filling ahead. The returned task completes when the
        /// window is full; the render loop ignores it, preparation awaits it.
        /// </summary>
        public abstract Task Advance(int frame);

        public virtual void Dispose() { }
    }

    /// <summary>
    /// Frames that are already in memory - the decode path, and the warm-up that
    /// produced them. Nothing to window: they were just built, so holding them is
    /// strictly cheaper than writing them out and streaming them back.
    /// </summary>
    public sealed class MemoryGeometrySource : GeometrySource
    {
        readonly List<PackedGeometryFrame> frames;
        readonly long bytes;

        public MemoryGeometrySource(List<PackedGeometryFrame> frames)
        {
            this.frames = frames ?? new List<PackedGeometryFrame>();
            foreach (var frame in this.frames) bytes += frame?.ByteCount ?? 0;
        }

        public override int Count => frames.Count;
        public override long ResidentBytes => bytes;

        public override PackedGeometryFrame Peek(int frame) =>
            frame >= 0 && frame < frames.Count ? frames[frame] : null;

        public override Task Advance(int frame) => Task.CompletedTask;
    }

    /// <summary>
    /// A window over a cache entry, filled by a single background pump.
    ///
    /// Geometry is already decoded on disk, so there is nothing to decode here -
    /// this is the load path shaped like the decode path, so that a cached
    /// object costs the same resident memory as a streamed one.
    /// </summary>
    public sealed class StreamedGeometrySource : GeometrySource
    {
        readonly GeometryFrameReader reader;
        readonly PackedGeometryFrame[] ring;
        readonly object gate = new();
        long residentBytes;
        // Frames [windowStart, filled) are resident; the reader sits at `filled`.
        int filled;
        int windowStart;
        bool disposed;
        Exception failure;
        Task pump = Task.CompletedTask;

        public StreamedGeometrySource(GeometryFrameReader reader, int window)
        {
            this.reader = reader;
            ring = new PackedGeometryFrame[Mathf.Clamp(window, 2, 120)];
        }

        public override int Count => reader.FrameCount;
        public override long ResidentBytes { get { lock (gate) return residentBytes; } }
        public string Label => reader.Label;

        /// <summary>
        /// Never throws: this runs inside the render loop, where an exception
        /// would take down every other object's presentation too. A failed
        /// stream reads as an empty window, so the object freezes and says so.
        /// The cause is logged once, by the pump.
        /// </summary>
        public override PackedGeometryFrame Peek(int frame)
        {
            lock (gate)
            {
                if (failure != null) return null;
                if (frame < windowStart || frame >= filled) return null;
                return ring[frame % ring.Length];
            }
        }

        public override Task Advance(int frame)
        {
            lock (gate)
            {
                if (frame > windowStart)
                {
                    // Everything behind the playhead is unreachable: a clip is
                    // played once, forwards.
                    if (frame >= filled)
                    {
                        // The playhead jumped past everything read so far, so
                        // nothing in the ring is reachable. Clearing wholesale
                        // keeps the byte count exact rather than stranding slots
                        // the eviction range would never visit.
                        for (var i = 0; i < ring.Length; i++) ring[i] = null;
                        residentBytes = 0;
                    }
                    else
                    {
                        for (var i = windowStart; i < frame; i++)
                        {
                            var slot = i % ring.Length;
                            residentBytes -= ring[slot]?.ByteCount ?? 0;
                            ring[slot] = null;
                        }
                    }
                    windowStart = Math.Min(frame, Count);
                }
                if (disposed || failure != null) return Task.CompletedTask;
                if (filled >= Math.Min(Count, windowStart + ring.Length)) return pump;
                if (pump.IsCompleted) pump = Task.Run(Pump);
                return pump;
            }
        }

        void Pump()
        {
            try
            {
                while (true)
                {
                    lock (gate)
                    {
                        if (disposed) return;
                        if (filled >= Math.Min(Count, windowStart + ring.Length)) return;
                    }
                    // Only one pump runs at a time, so the reader is unshared here.
                    var frame = reader.ReadNext();
                    lock (gate)
                    {
                        if (frame == null) { filled = Count; return; }
                        // A large frame advance can leave the playhead ahead of
                        // the reader. Those frames are read and dropped so the
                        // sequential position stays correct.
                        if (filled >= windowStart)
                        {
                            ring[filled % ring.Length] = frame;
                            residentBytes += frame.ByteCount;
                        }
                        filled++;
                    }
                }
            }
            catch (Exception error)
            {
                lock (gate) failure = error;
                Debug.LogWarning($"Quest geometry stream {reader.Label}: {error.Message}");
            }
        }

        public override void Dispose()
        {
            Task running;
            lock (gate)
            {
                if (disposed) return;
                disposed = true;
                running = pump;
                for (var i = 0; i < ring.Length; i++) ring[i] = null;
                residentBytes = 0;
            }
            // The pump owns the reader while it runs, so the handle is closed
            // after it observes the flag rather than underneath it.
            _ = running.ContinueWith(_ => reader.Dispose(), TaskScheduler.Default);
        }
    }
}
