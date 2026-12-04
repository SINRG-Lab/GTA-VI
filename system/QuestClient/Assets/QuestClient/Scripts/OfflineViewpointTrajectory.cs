using System;
using UnityEngine;

namespace Vs4d.Quest
{
    /// <summary>Playback-time 6DoF path used by objective benchmark replays.</summary>
    public sealed class OfflineViewpointTrajectory
    {
        readonly double[] times;
        readonly Pose6Dof[] poses;

        public string SourceBroadcastId { get; }
        public int Count => times.Length;

        public OfflineViewpointTrajectory(OfflineTrajectoryPayload payload,
            Open3dCameraConverter converter = null)
        {
            if (payload == null || (payload.schemaVersion != 1 && payload.schemaVersion != 2))
                throw new ArgumentException("unsupported offline trajectory payload");
            var sceneRelative = payload.schemaVersion == 2;
            if (sceneRelative
                && payload.coordinateSpace != "open3d-camera-extrinsic-column-major")
                throw new ArgumentException("unsupported scene-relative trajectory coordinates");
            if (sceneRelative && converter == null)
                throw new ArgumentException("scene-relative trajectory needs a camera converter");
            var rows = payload.samples ?? Array.Empty<double[]>();
            if (rows.Length < 2)
                throw new ArgumentException("offline trajectory needs at least two samples");
            // Defense in depth for captures made by older clients: if playback
            // time restarted, use the final monotonic epoch rather than refusing
            // to run or sorting unrelated physical paths together.
            var start = 0;
            for (var i = 1; i < rows.Length; i++)
                if (rows[i] != null && rows[i - 1] != null
                    && rows[i].Length > 0 && rows[i - 1].Length > 0
                    && rows[i][0] < rows[i - 1][0]) start = i;
            if (rows.Length - start < 2)
                throw new ArgumentException(
                    "offline trajectory final playback epoch needs at least two samples");
            times = new double[rows.Length - start];
            poses = new Pose6Dof[rows.Length - start];
            var origin = rows[start][0];
            for (var i = start; i < rows.Length; i++)
            {
                var expectedValues = sceneRelative ? 17 : 7;
                if (rows[i] == null || rows[i].Length != expectedValues)
                    throw new ArgumentException($"invalid offline trajectory row {i}");
                var output = i - start;
                times[output] = Math.Max(0, rows[i][0] - origin);
                if (output > 0 && times[output] < times[output - 1])
                    throw new ArgumentException("offline trajectory times are not ordered");
                poses[output] = sceneRelative
                    ? converter.WorldPoseForOpen3dExtrinsic(rows[i].AsSpan(1, 16))
                    : Pose6Dof.FromFeatures(rows[i].AsSpan(1, 6));
            }
            SourceBroadcastId = payload.sourceBroadcastId ?? "";
        }

        public Pose6Dof Sample(double playbackSeconds)
        {
            if (playbackSeconds <= times[0]) return poses[0];
            if (playbackSeconds >= times[times.Length - 1]) return poses[poses.Length - 1];
            var upper = Array.BinarySearch(times, playbackSeconds);
            if (upper >= 0) return poses[upper];
            upper = ~upper;
            var lower = upper - 1;
            var alpha = (float)((playbackSeconds - times[lower])
                        / Math.Max(1e-9, times[upper] - times[lower]));
            var position = Vector3.Lerp(poses[lower].Position, poses[upper].Position, alpha);
            var rotation = Quaternion.Slerp(
                poses[lower].Rotation, poses[upper].Rotation, alpha);
            return Pose6Dof.FromTransform(position, rotation);
        }
    }
}
