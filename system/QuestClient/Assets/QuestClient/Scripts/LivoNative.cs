using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using UnityEngine;

namespace Vs4d.Quest
{
    public sealed class LivoDecodedObjectSegment
    {
        public ushort ObjectId;
        public byte RepresentationId;
        public ushort FrameCount;
        public DecodedTextureChunk Color, Depth;
        public byte[] MetricDepthMm;
    }

    public sealed class LivoDecodedSegment
    {
        public ulong SegmentId, SourceTimestampNs;
        public uint MasterStartFrame;
        public ushort FrameCount;
        public int PayloadBytes;
        public long ReceivedTicks, ReceiveDurationTicks, ProtocolDurationTicks, DecodeDurationTicks;
        public LivoDecodedObjectSegment[] Records;
    }

    /// <summary>Quest-native LiVo RGB-D unprojection for one presented frame.</summary>
    public sealed class LivoNative : IDisposable
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        const string Library = "vs4d_draco";
        [DllImport(Library)] static extern IntPtr vs4d_livo_create(int width, int height, int maxDepthMm);
        [DllImport(Library)] static extern void vs4d_livo_release(IntPtr state);
        [DllImport(Library)] static extern void vs4d_livo_begin_frame(IntPtr state);
        [DllImport(Library)] static extern int vs4d_livo_set_camera(IntPtr state, int objectId,
            int cameraId, int viewIndex, float fx, float fy, float cx, float cy,
            float[] cameraToWorld);
        [DllImport(Library)] static extern int vs4d_livo_apply_object(IntPtr state, int objectId,
            byte[] color, int colorBytes, int colorWidth, int colorHeight, int colorFrame,
            byte[] depth, int depthBytes, int depthWidth, int depthHeight, int depthFrame);
        [DllImport(Library)] static extern int vs4d_livo_view_ranges(IntPtr state, int objectId,
            [Out] int[] ranges, int viewCount);
        [DllImport(Library)] static extern int vs4d_livo_object_count(IntPtr state, int objectId);
        [DllImport(Library)] static extern int vs4d_livo_copy_object(IntPtr state, int objectId,
            float[] positions, uint[] rgba, int capacity);
#endif
        readonly BaselineConnectionHeader header;
        readonly Dictionary<ushort, BaselineObjectFrame> buffers = new();
        IntPtr state;

        [DllImport("vs4d_livo_depth")]
        static extern int vs4d_livo_decode_depth(byte[] payload, int bytes, int width,
            int height, int cameras, int frames, [Out] byte[] output, int outputBytes);

        internal static bool HasMetricDepth(byte[] payload) =>
            payload.Length >= 12 && payload[0] == 'L' && payload[1] == 'D'
            && payload[2] == 'S' && payload[3] == '1';

        internal static byte[] DecodeMetricDepth(byte[] payload, int width, int height,
            int cameras, int frames)
        {
            if (BitConverter.ToUInt16(payload, 4) != width || BitConverter.ToUInt16(payload, 6) != height
                || BitConverter.ToUInt16(payload, 8) != cameras || BitConverter.ToUInt16(payload, 10) != frames)
                throw new System.IO.InvalidDataException("LiVo depth dimensions or calibration differ from color");
            var output = new byte[checked(width * height * frames * 2)];
            if (vs4d_livo_decode_depth(payload, payload.Length, width, height, cameras,
                                      frames, output, output.Length) != 1)
                throw new System.IO.InvalidDataException("Invalid LiVo depth and silhouette segment");
            return output;
        }

        public LivoNative(BaselineConnectionHeader value, int maxDepthMm = 6000)
        {
            header = value ?? throw new ArgumentNullException(nameof(value));
#if UNITY_ANDROID && !UNITY_EDITOR
            state = vs4d_livo_create(header.Width, header.Height, maxDepthMm);
            if (state == IntPtr.Zero) throw new InvalidOperationException("Could not create LiVo state");
            foreach (var obj in header.Objects)
            for (var cameraIndex = 0; cameraIndex < obj.Cameras.Length; cameraIndex++)
            {
                var camera = obj.Cameras[cameraIndex];
                if (vs4d_livo_set_camera(state, obj.ObjectId, camera.CameraId, cameraIndex,
                        camera.Fx, camera.Fy, camera.Cx, camera.Cy, camera.CameraToWorld) == 0)
                    throw new InvalidOperationException($"Could not configure LiVo camera {obj.Name}/{camera.CameraId}");
            }
#else
            throw new PlatformNotSupportedException("LiVo reconstruction is available in the Quest Android build");
#endif
        }

        public BaselineDecodedFrame Reconstruct(LivoDecodedSegment segment, int frameOffset)
        {
            if (frameOffset < 0 || frameOffset >= segment.FrameCount)
                throw new ArgumentOutOfRangeException(nameof(frameOffset));
#if UNITY_ANDROID && !UNITY_EDITOR
            var started = DateTime.UtcNow.Ticks;
            vs4d_livo_begin_frame(state); // clears every object's previous-frame points
            foreach (var record in segment.Records)
            {
                if (frameOffset >= record.FrameCount)
                    throw new InvalidOperationException("LiVo object ended before its segment");
                var depth = record.MetricDepthMm ?? record.Depth.Nv12;
                int depthWidth = record.MetricDepthMm != null ? record.Color.Width : record.Depth.Width;
                if (vs4d_livo_apply_object(state, record.ObjectId,
                        record.Color.Nv12, record.Color.Nv12.Length,
                        record.Color.Width, record.Color.Height, frameOffset,
                        depth, depth.Length,
                        depthWidth, record.Color.Height, frameOffset) == 0)
                    throw new InvalidOperationException($"Could not reconstruct LiVo object {record.ObjectId}");
            }
            var objects = SnapshotObjects();
            long points = 0;
            foreach (var obj in objects) points += obj.PointCount;
            return new BaselineDecodedFrame
            {
                FrameId = segment.MasterStartFrame + (ulong)frameOffset,
                SourceTimestampNs = segment.SourceTimestampNs,
                ReceivedTicks = segment.ReceivedTicks,
                ReceiveDurationTicks = segment.ReceiveDurationTicks,
                ProtocolDurationTicks = segment.ProtocolDurationTicks,
                DecodeDurationTicks = segment.DecodeDurationTicks + DateTime.UtcNow.Ticks - started,
                PayloadBytes = segment.PayloadBytes,
                PointCount = points,
                Objects = objects
            };
#else
            throw new PlatformNotSupportedException();
#endif
        }

        BaselineObjectFrame[] SnapshotObjects()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            var result = new BaselineObjectFrame[header.Objects.Length];
            for (var index = 0; index < header.Objects.Length; index++)
            {
                var description = header.Objects[index];
                var count = vs4d_livo_object_count(state, description.ObjectId);
                if (!buffers.TryGetValue(description.ObjectId, out var output))
                {
                    var origins = Array.ConvertAll(description.Cameras, c =>
                        new Vector3(c.CameraToWorld[3], c.CameraToWorld[7], -c.CameraToWorld[11]));
                    buffers[description.ObjectId] = output = new BaselineObjectFrame {
                        ObjectId = description.ObjectId, Name = description.Name,
                        ViewRanges = new int[origins.Length * 2], SourceCameraOrigins = origins
                    };
                }
                if (count > 0 && vs4d_livo_view_ranges(state, description.ObjectId,
                        output.ViewRanges, description.Cameras.Length) == 0)
                    throw new InvalidOperationException("Could not recover LiVo source camera ranges");
                if (output.Positions == null || output.Positions.Length < count * 3)
                    output.Positions = new float[count * 3];
                if (output.Colors == null || output.Colors.Length < count)
                    output.Colors = new uint[count];
                if (vs4d_livo_copy_object(state, description.ObjectId,
                        output.Positions, output.Colors, count) == 0)
                    throw new InvalidOperationException("LiVo point copy failed");
                output.PointCount = count;
                result[index] = output;
            }
            return result;
#else
            throw new PlatformNotSupportedException();
#endif
        }

        public void Dispose()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            if (state != IntPtr.Zero) { vs4d_livo_release(state); state = IntPtr.Zero; }
#endif
        }
    }
}
