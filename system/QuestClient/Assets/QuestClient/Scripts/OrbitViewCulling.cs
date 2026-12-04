using System;
using UnityEngine;

namespace Vs4d.Quest
{
    public static class OrbitViewCulling
    {
        // Classify a bounding sphere against a predicted camera frustum. The
        // sphere makes the test conservative: an object is kept if any part of
        // its bounds can still be visible.
        public static ViewPriority Classify(
            Pose6Dof cameraPose,
            Vector3 objectCenter,
            float objectRadius,
            float verticalFovDegrees,
            float aspect,
            float maxDistanceMetres,
            float fovMarginDegrees)
        {
            objectRadius = Math.Max(0, objectRadius);
            var toObject = objectCenter - cameraPose.Position;
            var centerDistance = toObject.magnitude;
            var distance = Math.Max(0, centerDistance - objectRadius);
            var rotation = cameraPose.Rotation;
            var forward = rotation * Vector3.forward;
            var right = rotation * Vector3.right;
            var up = rotation * Vector3.up;
            var forwardDistance = Vector3.Dot(toObject, forward);
            var rightDistance = Math.Abs(Vector3.Dot(toObject, right));
            var upDistance = Math.Abs(Vector3.Dot(toObject, up));

            var verticalHalf = Math.Min(89f,
                Math.Max(0.1f, verticalFovDegrees * 0.5f + fovMarginDegrees));
            var horizontalHalf = Math.Min(89f, Math.Max(0.1f,
                Mathf.Rad2Deg * Mathf.Atan(
                    Mathf.Tan(verticalFovDegrees * 0.5f * Mathf.Deg2Rad)
                    * Math.Max(0.01f, aspect)) + fovMarginDegrees));
            var verticalRadians = verticalHalf * Mathf.Deg2Rad;
            var horizontalRadians = horizontalHalf * Mathf.Deg2Rad;

            // Signed distances to the four inward-facing side planes. A sphere
            // is outside only when its complete volume is beyond one plane.
            var insideFront = forwardDistance >= -objectRadius;
            var insideHorizontal =
                forwardDistance * Mathf.Sin(horizontalRadians)
                - rightDistance * Mathf.Cos(horizontalRadians) >= -objectRadius;
            var insideVertical =
                forwardDistance * Mathf.Sin(verticalRadians)
                - upDistance * Mathf.Cos(verticalRadians) >= -objectRadius;
            var inFov = insideFront && insideHorizontal && insideVertical;
            var tooFar = maxDistanceMetres > 0 && distance > maxDistanceMetres;

            return new ViewPriority
            {
                InFov = inFov,
                Distance = distance,
                Culled = !inFov || tooFar,
                CullReason = !inFov ? "predicted-outside-view"
                    : tooFar ? "predicted-too-far" : null,
            };
        }

        // Prediction is useful for prefetching, but a transient extrapolation
        // error must not freeze something that is visible right now. Cull only
        // when both the live and predicted camera agree that the object can be
        // omitted. Keep the predicted measurements for selection telemetry.
        public static ViewPriority Conservative(
            ViewPriority live, ViewPriority predicted)
        {
            if (live == null) return predicted;
            if (predicted == null) return live;
            var culled = live.Culled && predicted.Culled;
            return new ViewPriority
            {
                InFov = predicted.InFov,
                Distance = predicted.Distance,
                LiveInFov = live.InFov,
                LiveDistance = live.Distance,
                Culled = culled,
                CullReason = culled
                    ? live.CullReason ?? predicted.CullReason
                    : null,
            };
        }

        public static void WorldSphere(Transform sceneRoot, Bounds localBounds,
            out Vector3 center, out float radius)
        {
            center = sceneRoot.TransformPoint(localBounds.center);
            var scale = sceneRoot.lossyScale;
            var scaledExtents = Vector3.Scale(localBounds.extents,
                new Vector3(Math.Abs(scale.x), Math.Abs(scale.y), Math.Abs(scale.z)));
            radius = scaledExtents.magnitude;
        }
    }
}
