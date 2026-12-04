using System;
using System.IO;
using System.Text;

namespace Vs4d.Quest
{
    public static class GeometryBundle
    {
        const int Version = 1;

        /// <summary>
        /// Reads only the frame table. Each decoder worker then pulls the one
        /// frame it is about to decode. Holding all sixty payloads of all nine
        /// objects in managed arrays put tens of MB per segment on the large
        /// object heap, and the resulting GC pauses land on the Unity main
        /// thread.
        /// </summary>
        public static GeometryBundleIndex ReadIndex(string bundlePath, int expectedFrames = 0)
        {
            using var input = new FileStream(bundlePath, FileMode.Open, FileAccess.Read,
                FileShare.Read, 4096, FileOptions.SequentialScan);
            using var reader = new BinaryReader(input, Encoding.UTF8, true);
            if (Encoding.ASCII.GetString(reader.ReadBytes(4)) != "V4DB"
                || reader.ReadInt32() != Version)
                throw new InvalidDataException("geometry bundle header is incompatible");
            var count = reader.ReadInt32();
            if (count <= 0 || count > 10_000)
                throw new InvalidDataException($"geometry bundle frame count {count} is invalid");
            if (expectedFrames > 0 && count != expectedFrames)
                throw new InvalidDataException(
                    $"geometry bundle has {count} frames, expected {expectedFrames}");
            var lengths = new int[count];
            for (var index = 0; index < count; index++)
            {
                var length = reader.ReadUInt32();
                if (length == 0 || length > int.MaxValue)
                    throw new InvalidDataException($"invalid geometry frame length {length}");
                lengths[index] = (int)length;
            }
            var offsets = new long[count];
            var position = input.Position;
            for (var index = 0; index < count; index++)
            {
                offsets[index] = position;
                position += lengths[index];
            }
            if (position != input.Length)
                throw new InvalidDataException("geometry bundle length does not match its frame table");
            return new GeometryBundleIndex(bundlePath, offsets, lengths);
        }

        public static void Extract(string bundlePath, string[] destinations)
        {
            if (destinations == null || destinations.Length == 0)
                throw new ArgumentException("geometry destinations are empty");
            var index = ReadIndex(bundlePath, destinations.Length);
            for (var frame = 0; frame < index.FrameCount; frame++)
            {
                Directory.CreateDirectory(Path.GetDirectoryName(destinations[frame]));
                File.WriteAllBytes(destinations[frame], index.ReadFrame(frame));
            }
        }
    }

    /// <summary>
    /// Frame table for a downloaded geometry bundle. Frames are read on demand
    /// by whichever decoder worker picks the task up, so only the frames being
    /// decoded right now are resident.
    /// </summary>
    public sealed class GeometryBundleIndex
    {
        readonly string path;
        readonly long[] offsets;
        readonly int[] lengths;

        public int FrameCount => lengths.Length;
        public string Path => path;

        public GeometryBundleIndex(string path, long[] offsets, int[] lengths)
        {
            this.path = path;
            this.offsets = offsets;
            this.lengths = lengths;
        }

        public byte[] ReadFrame(int frame)
        {
            if (frame < 0 || frame >= lengths.Length)
                throw new ArgumentOutOfRangeException(nameof(frame));
            var length = lengths[frame];
            var payload = new byte[length];
            // bufferSize 1 keeps FileStream from allocating and copying through
            // its own buffer: the read lands straight in the decode payload.
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read,
                FileShare.Read, 1, FileOptions.SequentialScan);
            stream.Position = offsets[frame];
            var read = 0;
            while (read < length)
            {
                var count = stream.Read(payload, read, length - read);
                if (count <= 0) throw new EndOfStreamException();
                read += count;
            }
            return payload;
        }
    }
}
