using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading.Tasks;

namespace Vs4d.Quest
{
    public sealed class BaselineObjectFrame
    {
        public ushort ObjectId;
        public string Name;
        public float[] Positions;
        public uint[] Colors;
        public int PointCount;
        public int[] ViewRanges;
        public UnityEngine.Vector3[] SourceCameraOrigins;
    }

    public sealed class BaselineDecodedFrame
    {
        public ulong FrameId;
        public ulong SourceTimestampNs;
        public long ReceivedTicks;
        public long ReceiveDurationTicks;
        public long ProtocolDurationTicks;
        public long DecodeDurationTicks;
        public int PayloadBytes;
        public long PointCount;
        public BaselineObjectFrame[] Objects;
    }

    public sealed class BaselineNative : IDisposable
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        const string Library = "vs4d_draco";
        [StructLayout(LayoutKind.Sequential)]
        struct NativeMotion
        {
            public int blockIndex;
            public float deltaX, deltaY, deltaZ;
            public int sourceX, sourceY;
        }
        [DllImport(Library)] static extern IntPtr vs4d_draco_decode_points(byte[] data, int size);
        [DllImport(Library)] static extern int vs4d_points_count(IntPtr cloud);
        [DllImport(Library)] static extern void vs4d_points_release(IntPtr cloud);
        [DllImport(Library)] static extern IntPtr vs4d_delta_create(int width, int height, int blockSize);
        [DllImport(Library)] static extern void vs4d_delta_release(IntPtr state);
        [DllImport(Library)] static extern void vs4d_delta_reset(IntPtr state);
        [DllImport(Library)] static extern int vs4d_delta_set_camera(IntPtr state, int objectId,
            int cameraId, float fx, float fy, float cx, float cy, float[] cameraToWorld);
        [DllImport(Library)] static extern int vs4d_delta_apply(IntPtr state, int objectId,
            int cameraId, int keyframe, IntPtr residual, int[] removals, int removalCount,
            NativeMotion[] motions, int motionCount);
        [DllImport(Library)] static extern int vs4d_delta_object_count(IntPtr state, int objectId);
        [DllImport(Library)] static extern int vs4d_delta_copy_object_packed(IntPtr state,
            int objectId, float[] positions, uint[] rgba, int capacity);
#endif
        readonly BaselineConnectionHeader header;
        readonly Dictionary<ushort, BaselineObjectFrame> buffers = new();
        IntPtr state;
        long lastFrame = -1;

        public BaselineNative(BaselineConnectionHeader value)
        {
            header = value ?? throw new ArgumentNullException(nameof(value));
#if UNITY_ANDROID && !UNITY_EDITOR
            state = vs4d_delta_create(header.Width, header.Height, header.BlockSize);
            if (state == IntPtr.Zero) throw new InvalidOperationException("Could not create DeltaStream state");
            foreach (var obj in header.Objects)
            foreach (var camera in obj.Cameras)
                if (vs4d_delta_set_camera(state, obj.ObjectId, camera.CameraId, camera.Fx,
                        camera.Fy, camera.Cx, camera.Cy, camera.CameraToWorld) == 0)
                    throw new InvalidOperationException($"Could not configure stream {obj.ObjectId}/{camera.CameraId}");
#else
            throw new PlatformNotSupportedException("Baseline point reconstruction is available in the Quest Android build");
#endif
        }

        public BaselineDecodedFrame Apply(BaselineWireFrame frame, long receivedTicks,
            long decodeStartedTicks)
        {
            bool independent = (header.Mode == BaselineMode.NAVA || header.Mode == BaselineMode.ViVo)
                               && frame.Type == BaselineFrameType.Keyframe;
            if ((long)frame.FrameId <= lastFrame || (!independent && (long)frame.FrameId != lastFrame + 1))
                throw new InvalidOperationException($"Out-of-order dependency frame: expected {lastFrame + 1}, got {frame.FrameId}");
            if (frame.FrameId == 0 && frame.Type != BaselineFrameType.Keyframe)
                throw new InvalidOperationException("Baseline run did not begin with a keyframe");
#if UNITY_ANDROID && !UNITY_EDITOR
            var expected = 0;
            foreach (var obj in header.Objects) expected += obj.Cameras.Length;
            if (frame.Records.Length != expected)
                throw new InvalidOperationException($"Frame has {frame.Records.Length} records; expected {expected}");
            var seen = new HashSet<uint>();
            foreach (var record in frame.Records)
            {
                var key = ((uint)record.ObjectId << 16) | record.CameraId;
                if (!seen.Add(key)) throw new InvalidOperationException($"Duplicate stream {record.ObjectId}/{record.CameraId}");
            }

            // ViVo carries up to 64 independently compressed tiles per object.
            // Decoding all 576 records serially cost about 50 ms per frame on
            // Quest 3 while GPU upload cost only ~1 ms. Draco decoder instances
            // are independent, so decode them on four workers and preserve the
            // original deterministic record order when updating reconstruction.
            var decodedClouds = new IntPtr[frame.Records.Length];
            var decodeWorkers = Math.Max(1, Math.Min(4, Environment.ProcessorCount - 2));
            try
            {
                Parallel.For(0, frame.Records.Length,
                    new ParallelOptions { MaxDegreeOfParallelism = decodeWorkers }, index =>
                {
                    var record = frame.Records[index];
                    if (record.Draco.Length == 0) return;
                    var decoded = vs4d_draco_decode_points(record.Draco, record.Draco.Length);
                    decodedClouds[index] = decoded;
                    if (decoded != IntPtr.Zero && vs4d_points_count(decoded) != record.PointCount)
                        throw new InvalidOperationException("Draco point count differs from frame record");
                    if (decoded == IntPtr.Zero)
                        throw new InvalidOperationException("Draco rejected point cloud");
                });

                for (var index = 0; index < frame.Records.Length; index++)
                {
                    var record = frame.Records[index];
                    var nativeMotions = new NativeMotion[record.Motions.Length];
                    for (var i = 0; i < nativeMotions.Length; i++)
                    {
                        var motion = record.Motions[i];
                        nativeMotions[i] = new NativeMotion
                        {
                            blockIndex = unchecked((int)motion.BlockIndex), deltaX = motion.DeltaX,
                            deltaY = motion.DeltaY, deltaZ = motion.DeltaZ,
                            sourceX = motion.SourceX, sourceY = motion.SourceY
                        };
                    }
                    if (vs4d_delta_apply(state, record.ObjectId, record.CameraId,
                            frame.Type == BaselineFrameType.Keyframe ? 1 : 0,
                            decodedClouds[index],
                            record.Removals, record.Removals.Length, nativeMotions,
                            nativeMotions.Length) == 0)
                        throw new InvalidOperationException($"Could not apply stream {record.ObjectId}/{record.CameraId}");
                }
            }
            finally
            {
                foreach (var decoded in decodedClouds)
                    if (decoded != IntPtr.Zero) vs4d_points_release(decoded);
            }
            lastFrame = (long)frame.FrameId;
            return new BaselineDecodedFrame
            {
                FrameId = frame.FrameId, SourceTimestampNs = frame.SourceTimestampNs,
                ReceivedTicks = receivedTicks,
                DecodeDurationTicks = DateTime.UtcNow.Ticks - decodeStartedTicks,
                Objects = null
            };
#else
            throw new PlatformNotSupportedException();
#endif
        }

        // Called by Unity's main thread only for the newest fully reconstructed
        // frame. The native state lock makes this a coherent snapshot while the
        // TCP thread continues applying every dependency delta in order.
        public BaselineObjectFrame[] SnapshotObjects()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            var objects = new BaselineObjectFrame[header.Objects.Length];
            for (var objectIndex = 0; objectIndex < header.Objects.Length; objectIndex++)
            {
                var description = header.Objects[objectIndex];
                var count = vs4d_delta_object_count(state, description.ObjectId);
                if (!buffers.TryGetValue(description.ObjectId, out var output))
                    buffers[description.ObjectId] = output = new BaselineObjectFrame
                        { ObjectId = description.ObjectId, Name = description.Name };
                if (output.Positions == null || output.Positions.Length < count * 3)
                    output.Positions = new float[count * 3];
                if (output.Colors == null || output.Colors.Length < count)
                    output.Colors = new uint[count];
                var copied = vs4d_delta_copy_object_packed(state, description.ObjectId,
                    output.Positions, output.Colors, count);
                if (copied != count) throw new InvalidOperationException("Point-cloud copy size changed");
                output.PointCount = count;
                objects[objectIndex] = output;
            }
            return objects;
#else
            throw new PlatformNotSupportedException();
#endif
        }

        public void Dispose()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            if (state != IntPtr.Zero) { vs4d_delta_release(state); state = IntPtr.Zero; }
#endif
        }
    }
}
