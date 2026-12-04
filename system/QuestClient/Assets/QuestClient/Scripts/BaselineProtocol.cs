using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using UnityEngine;

namespace Vs4d.Quest
{
    public enum BaselineMode : byte { MetaStream = 1, DeltaStream = 2, ViVo = 3, NAVA = 4, LiVo = 5 }
    public enum BaselineFrameType : byte { Keyframe = 1, Delta = 2 }

    public sealed class BaselineCamera
    {
        public ushort CameraId;
        public float Fx, Fy, Cx, Cy;
        public float[] CameraToWorld;
    }

    public sealed class BaselineObject
    {
        public ushort ObjectId;
        public string Name;
        public uint LoopFrames;
        public BaselineCamera[] Cameras;
    }

    public sealed class BaselineConnectionHeader
    {
        public BaselineMode Mode;
        public ushort Width, Height, FpsNumerator, FpsDenominator, BlockSize;
        public string CalibrationHash;
        public BaselineObject[] Objects;
        public BaselineTileAbrCatalog TileAbr;
        public ushort LivoMaxDepthMm = 6000;
    }

    public sealed class BaselineTileAbrTile
    {
        public ushort TileId;
        public uint PointCount;
        public uint[] RepresentationBytes;
    }

    public sealed class BaselineTileAbrObject
    {
        public ushort ObjectId;
        public Vector3 BoundsMin, BoundsMax;
        public BaselineTileAbrTile[] Tiles;
    }

    public sealed class BaselineTileAbrCatalog
    {
        public byte Grid;
        public float[] RepresentationRatios;
        public BaselineTileAbrObject[] Objects;
    }

    public struct BaselineTileSelection
    {
        public ushort ObjectId, TileId;
        public byte RepresentationId;
    }

    public struct BaselineMotion
    {
        public uint BlockIndex;
        public float DeltaX, DeltaY, DeltaZ;
        public short SourceX, SourceY;
    }

    public sealed class BaselineRecord
    {
        public ushort ObjectId, CameraId;
        public byte[] Draco;
        public int[] Removals;
        public BaselineMotion[] Motions;
        public uint PointCount;
    }

    public sealed class BaselineWireFrame
    {
        public BaselineFrameType Type;
        public ulong FrameId, SourceTimestampNs, EncodeFinishedNs;
        public BaselineRecord[] Records;
    }

    public sealed class LivoObjectSegment
    {
        public ushort ObjectId;
        public byte RepresentationId;
        public uint MasterStartFrame;
        public ushort FrameCount;
        public byte[] Color, Depth;
    }

    public sealed class LivoWireSegment
    {
        public ulong SegmentId, SourceTimestampNs, PreparedNs;
        public uint MasterStartFrame;
        public ushort FrameCount;
        public LivoObjectSegment[] Records;
    }

    public static class BaselineProtocol
    {
        public const ushort Version = 1;
        public const int DefaultMaximumBytes = 256 * 1024 * 1024;
        static readonly byte[] Magic = { (byte)'V', (byte)'4', (byte)'D', (byte)'S' };

        sealed class BigEndianReader
        {
            readonly Stream stream;
            public BigEndianReader(Stream value) => stream = value;
            public byte Byte()
            {
                var value = stream.ReadByte();
                if (value < 0) throw new EndOfStreamException();
                return (byte)value;
            }
            public byte[] Bytes(int count)
            {
                if (count < 0) throw new InvalidDataException("negative byte count");
                var result = new byte[count];
                var offset = 0;
                while (offset < count)
                {
                    var read = stream.Read(result, offset, count - offset);
                    if (read <= 0) throw new EndOfStreamException();
                    offset += read;
                }
                return result;
            }
            public ushort U16()
            {
                var b = Bytes(2);
                return (ushort)((b[0] << 8) | b[1]);
            }
            public short I16() => unchecked((short)U16());
            public uint U32()
            {
                var b = Bytes(4);
                return (uint)(b[0] << 24 | b[1] << 16 | b[2] << 8 | b[3]);
            }
            public ulong U64() => ((ulong)U32() << 32) | U32();
            public float F32()
            {
                var bits = unchecked((int)U32());
                return BitConverter.Int32BitsToSingle(bits);
            }
            public string String()
            {
                try { return new UTF8Encoding(false, true).GetString(Bytes(U16())); }
                catch (DecoderFallbackException error) { throw new InvalidDataException("invalid UTF-8", error); }
            }
            public long Remaining => stream.Length - stream.Position;
            public void Complete()
            {
                if (stream.ReadByte() >= 0) throw new InvalidDataException("trailing protocol bytes");
            }
        }

        static BigEndianReader Message(byte[] payload, byte expectedType,
            byte acceptedFlags = 0, byte requiredFlags = 0)
        {
            var reader = new BigEndianReader(new MemoryStream(payload, false));
            var magic = reader.Bytes(4);
            for (var i = 0; i < 4; i++)
                if (magic[i] != Magic[i]) throw new InvalidDataException("invalid protocol magic");
            var version = reader.U16();
            if (version != Version) throw new InvalidDataException($"unsupported protocol version {version}");
            var type = reader.Byte();
            if (type != expectedType) throw new InvalidDataException($"unexpected protocol message {type}");
            var flags = reader.Byte();
            if ((flags & ~acceptedFlags) != 0)
                throw new InvalidDataException("unsupported protocol flags");
            if ((flags & requiredFlags) != requiredFlags)
                throw new InvalidDataException("required protocol flags are missing");
            return reader;
        }

        public static byte[] ReadMessage(Stream stream, int maximumBytes)
        {
            return ReadMessage(stream, maximumBytes, out _);
        }

        /// <summary>
        /// Reads one length-prefixed message and reports only the time spent
        /// transferring its payload. Waiting for the next four-byte prefix is
        /// deliberately excluded: a live server paces frames at 30 fps, and
        /// counting that idle time measures media bitrate rather than network
        /// capacity.
        /// </summary>
        public static byte[] ReadMessage(Stream stream, int maximumBytes,
            out long payloadTransferStopwatchTicks)
        {
            var reader = new BigEndianReader(stream);
            var size = reader.U32();
            if (size == 0 || size > maximumBytes)
                throw new InvalidDataException($"invalid protocol message length {size}");
            var started = Stopwatch.GetTimestamp();
            var result = reader.Bytes((int)size);
            payloadTransferStopwatchTicks = Stopwatch.GetTimestamp() - started;
            return result;
        }

        public static BaselineConnectionHeader ParseConnection(byte[] payload)
        {
            var reader = Message(payload, 1);
            var mode = (BaselineMode)reader.Byte();
            if (mode != BaselineMode.MetaStream && mode != BaselineMode.DeltaStream
                && mode != BaselineMode.ViVo && mode != BaselineMode.NAVA
                && mode != BaselineMode.LiVo)
                throw new InvalidDataException($"unknown baseline mode {(byte)mode}");
            var result = new BaselineConnectionHeader
            {
                Mode = mode,
                Width = reader.U16(), Height = reader.U16(),
                FpsNumerator = reader.U16(), FpsDenominator = reader.U16(),
                BlockSize = reader.U16()
            };
            var objectCount = reader.U16();
            result.CalibrationHash = reader.String();
            result.Objects = new BaselineObject[objectCount];
            for (var objectIndex = 0; objectIndex < objectCount; objectIndex++)
            {
                var obj = new BaselineObject
                {
                    ObjectId = reader.U16(), LoopFrames = reader.U32()
                };
                var cameraCount = reader.U16();
                obj.Name = reader.String();
                obj.Cameras = new BaselineCamera[cameraCount];
                for (var cameraIndex = 0; cameraIndex < cameraCount; cameraIndex++)
                {
                    var camera = new BaselineCamera
                    {
                        CameraId = reader.U16(), Fx = reader.F32(), Fy = reader.F32(),
                        Cx = reader.F32(), Cy = reader.F32(), CameraToWorld = new float[16]
                    };
                    for (var i = 0; i < 16; i++) camera.CameraToWorld[i] = reader.F32();
                    obj.Cameras[cameraIndex] = camera;
                }
                result.Objects[objectIndex] = obj;
            }
            if (mode == BaselineMode.LiVo)
            {
                if (reader.Remaining < 2) throw new InvalidDataException("LiVo maximum depth is missing");
                result.LivoMaxDepthMm = reader.U16();
                if (result.LivoMaxDepthMm == 0) throw new InvalidDataException("invalid LiVo maximum depth");
            }
            if (reader.Remaining > 0)
            {
                var catalog = new BaselineTileAbrCatalog { Grid = reader.Byte() };
                var representationCount = reader.Byte();
                var abrObjectCount = reader.U16();
                if (catalog.Grid == 0 || representationCount == 0
                    || abrObjectCount != objectCount)
                    throw new InvalidDataException("invalid tile ABR catalogue dimensions");
                catalog.RepresentationRatios = new float[representationCount];
                for (var i = 0; i < representationCount; i++)
                    catalog.RepresentationRatios[i] = reader.F32();
                catalog.Objects = new BaselineTileAbrObject[abrObjectCount];
                for (var objectIndex = 0; objectIndex < abrObjectCount; objectIndex++)
                {
                    var obj = new BaselineTileAbrObject
                    {
                        ObjectId = reader.U16(),
                        BoundsMin = new Vector3(reader.F32(), reader.F32(), reader.F32()),
                        BoundsMax = new Vector3(reader.F32(), reader.F32(), reader.F32())
                    };
                    var tileCount = reader.U16();
                    obj.Tiles = new BaselineTileAbrTile[tileCount];
                    for (var tileIndex = 0; tileIndex < tileCount; tileIndex++)
                    {
                        var tile = new BaselineTileAbrTile
                        {
                            TileId = reader.U16(), PointCount = reader.U32(),
                            RepresentationBytes = new uint[representationCount]
                        };
                        for (var level = 0; level < representationCount; level++)
                            tile.RepresentationBytes[level] = reader.U32();
                        obj.Tiles[tileIndex] = tile;
                    }
                    catalog.Objects[objectIndex] = obj;
                }
                result.TileAbr = catalog;
            }
            reader.Complete();
            if (result.Width == 0 || result.Height == 0 || result.FpsDenominator == 0 || result.BlockSize == 0)
                throw new InvalidDataException("invalid baseline dimensions or rate");
            return result;
        }

        public static BaselineWireFrame ParseFrame(byte[] payload, int maximumRecords = 4096)
        {
            var reader = Message(payload, 2);
            var type = (BaselineFrameType)reader.Byte();
            if (type != BaselineFrameType.Keyframe && type != BaselineFrameType.Delta)
                throw new InvalidDataException($"unknown baseline frame type {(byte)type}");
            var result = new BaselineWireFrame
            {
                Type = type, FrameId = reader.U64(), SourceTimestampNs = reader.U64(),
                EncodeFinishedNs = reader.U64()
            };
            var count = reader.U16();
            if (count > maximumRecords) throw new InvalidDataException("too many baseline records");
            result.Records = new BaselineRecord[count];
            for (var recordIndex = 0; recordIndex < count; recordIndex++)
            {
                var record = new BaselineRecord
                {
                    ObjectId = reader.U16(), CameraId = reader.U16()
                };
                var dracoBytes = reader.U32();
                var removals = reader.U32();
                var motions = reader.U32();
                record.PointCount = reader.U32();
                if (removals > 1_000_000 || motions > 1_000_000)
                    throw new InvalidDataException("unreasonable baseline delta count");
                record.Draco = reader.Bytes((int)dracoBytes);
                record.Removals = new int[(int)removals];
                for (var i = 0; i < (int)removals; i++) record.Removals[i] = unchecked((int)reader.U32());
                record.Motions = new BaselineMotion[(int)motions];
                for (var i = 0; i < (int)motions; i++)
                    record.Motions[i] = new BaselineMotion
                    {
                        BlockIndex = reader.U32(), DeltaX = reader.F32(), DeltaY = reader.F32(),
                        DeltaZ = reader.F32(), SourceX = reader.I16(), SourceY = reader.I16()
                    };
                result.Records[recordIndex] = record;
            }
            reader.Complete();
            return result;
        }

        public static LivoWireSegment ParseLivoSegment(byte[] payload, int maximumRecords = 4096)
        {
            var reader = Message(payload, 4, 1, 1);
            var result = new LivoWireSegment
            {
                SegmentId = reader.U64(), SourceTimestampNs = reader.U64(),
                PreparedNs = reader.U64(), MasterStartFrame = reader.U32(),
                FrameCount = reader.U16()
            };
            if (result.FrameCount == 0) throw new InvalidDataException("invalid LiVo frame count");
            var count = reader.U16();
            if (count > maximumRecords) throw new InvalidDataException("too many LiVo object records");
            result.Records = new LivoObjectSegment[count];
            byte? commonRepresentation = null;
            for (var index = 0; index < count; index++)
            {
                var record = new LivoObjectSegment
                {
                    ObjectId = reader.U16(), RepresentationId = reader.Byte(),
                    MasterStartFrame = reader.U32(),
                    FrameCount = reader.U16()
                };
                var colorBytes = reader.U32();
                var depthBytes = reader.U32();
                if (record.FrameCount == 0 || colorBytes == 0 || depthBytes == 0
                    || colorBytes + (ulong)depthBytes > (ulong)reader.Remaining)
                    throw new InvalidDataException("invalid LiVo media record");
                if (record.MasterStartFrame != result.MasterStartFrame
                    || record.FrameCount != result.FrameCount)
                    throw new InvalidDataException("LiVo object timeline differs from segment");
                if (commonRepresentation.HasValue
                    && commonRepresentation.Value != record.RepresentationId)
                    throw new InvalidDataException("LiVo objects use different representations");
                commonRepresentation = record.RepresentationId;
                record.Color = reader.Bytes((int)colorBytes);
                record.Depth = reader.Bytes((int)depthBytes);
                result.Records[index] = record;
            }
            reader.Complete();
            return result;
        }

        static void WriteU32(Stream stream, uint value)
        {
            stream.WriteByte((byte)(value >> 24)); stream.WriteByte((byte)(value >> 16));
            stream.WriteByte((byte)(value >> 8)); stream.WriteByte((byte)value);
        }
        static void WriteU64(Stream stream, ulong value)
        {
            WriteU32(stream, (uint)(value >> 32)); WriteU32(stream, (uint)value);
        }
        public static byte[] Feedback(ulong displayedFrame, float measuredFps, uint repeats)
        {
            return Feedback(displayedFrame, measuredFps, repeats, null, null, null);
        }

        public static byte[] Feedback(ulong displayedFrame, float measuredFps, uint repeats,
            Vector3? viewPosition, Vector3? viewForward, float? bandwidthMbps,
            BaselineTileSelection[] selections = null, Vector3? viewUp = null,
            float? verticalFovDegrees = null, float? aspect = null,
            float? near = null, float? far = null)
        {
            if (viewPosition.HasValue != viewForward.HasValue
                || viewPosition.HasValue != bandwidthMbps.HasValue)
                throw new ArgumentException("View position, forward, and bandwidth must be supplied together");
            var hasFrustum = viewUp.HasValue || verticalFovDegrees.HasValue
                || aspect.HasValue || near.HasValue || far.HasValue;
            if (hasFrustum && (!viewUp.HasValue || !verticalFovDegrees.HasValue
                    || !aspect.HasValue || !near.HasValue || !far.HasValue
                    || !viewPosition.HasValue))
                throw new ArgumentException("Complete viewer frustum must be supplied together");
            using var payload = new MemoryStream();
            payload.Write(Magic, 0, 4); payload.WriteByte(0); payload.WriteByte((byte)Version);
            payload.WriteByte(3); payload.WriteByte(hasFrustum ? (byte)1 : (byte)0);
            WriteU64(payload, displayedFrame);
            WriteU32(payload, unchecked((uint)BitConverter.SingleToInt32Bits(measuredFps)));
            WriteU32(payload, repeats);
            if (viewPosition.HasValue)
            {
                var position = viewPosition.Value;
                var forward = viewForward.Value;
                foreach (var value in new[] { position.x, position.y, position.z,
                             forward.x, forward.y, forward.z, bandwidthMbps.Value })
                    WriteU32(payload, unchecked((uint)BitConverter.SingleToInt32Bits(value)));
                if (hasFrustum)
                {
                    var up = viewUp.Value;
                    foreach (var value in new[] { up.x, up.y, up.z,
                                 verticalFovDegrees.Value, aspect.Value, near.Value, far.Value })
                        WriteU32(payload, unchecked((uint)BitConverter.SingleToInt32Bits(value)));
                }
                if (selections != null)
                {
                    if (selections.Length > ushort.MaxValue)
                        throw new ArgumentException("too many tile selections");
                    payload.WriteByte((byte)(selections.Length >> 8));
                    payload.WriteByte((byte)selections.Length);
                    foreach (var selection in selections)
                    {
                        payload.WriteByte((byte)(selection.ObjectId >> 8));
                        payload.WriteByte((byte)selection.ObjectId);
                        payload.WriteByte((byte)(selection.TileId >> 8));
                        payload.WriteByte((byte)selection.TileId);
                        payload.WriteByte(selection.RepresentationId);
                    }
                }
            }
            var bytes = payload.ToArray();
            using var framed = new MemoryStream();
            WriteU32(framed, (uint)bytes.Length); framed.Write(bytes, 0, bytes.Length);
            return framed.ToArray();
        }
    }
}
