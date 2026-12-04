using System;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace Vs4d.Quest
{
    public sealed class Open3dCameraConverter
    {
        // Dataset conversion matches DracoDecoder: Open3D right-handed world to
        // Unity world by reflecting Z. OpenCV camera coordinates separately
        // reflect Y (right/down/forward -> right/up/forward).
        static readonly Matrix4x4 WorldBasis = Matrix4x4.Scale(new Vector3(1, 1, -1));
        static readonly Matrix4x4 CameraBasis = Matrix4x4.Scale(new Vector3(1, -1, 1));
        readonly float scale;
        Matrix4x4 unityFromOpen3d;
        Camera camera;
        Transform streamRoot;

        public Open3dCameraConverter(float scale) => this.scale = scale;

        public void Initialize(Camera xrCamera, Transform sceneRoot, bool keepWorldLevel = false,
            Transform floorOrigin = null)
        {
            camera = xrCamera;
            streamRoot = sceneRoot;
            var cameraAsset = Resources.Load<TextAsset>("view_00");
            if (cameraAsset == null) throw new InvalidOperationException("Resources/view_00.json is missing");
            var initial = JObject.Parse(cameraAsset.text);
            var extrinsic = ReadColumnMajor((JArray)initial["extrinsic"], 4);
            var rotationOpenCv = MatrixRotation(extrinsic);
            var translation = new Vector3(extrinsic.m03, extrinsic.m13, extrinsic.m23);
            var centerOpen3d = -(rotationOpenCv.transpose.MultiplyVector(translation));
            var openCvCameraToWorld = rotationOpenCv.transpose;
            var unityCameraRotation = RotationFromMatrix(WorldBasis * openCvCameraToWorld * CameraBasis);
            var localCameraPosition = WorldBasis.MultiplyVector(centerOpen3d) * scale;
            var rootRotation = keepWorldLevel
                ? LevelYawRotation(unityCameraRotation, xrCamera.transform)
                : xrCamera.transform.rotation * Quaternion.Inverse(unityCameraRotation);
            var rootPosition = xrCamera.transform.position - rootRotation * localCameraPosition;
            if (keepWorldLevel)
            {
                // scene_layout.json defines ground.y as zero. The authored
                // reference view is only 0.25 m above that floor, so retain its
                // horizontal location/yaw but align the dataset floor with the
                // XR rig's floor origin instead of retaining that camera height.
                rootPosition.y = floorOrigin != null
                    ? floorOrigin.position.y
                    : xrCamera.transform.position.y - 1.7f;
            }
            sceneRoot.SetPositionAndRotation(rootPosition, rootRotation);
            sceneRoot.localScale = Vector3.one;
            unityFromOpen3d = Matrix4x4.TRS(sceneRoot.position, sceneRoot.rotation, Vector3.one)
                              * Matrix4x4.Scale(Vector3.one * scale) * WorldBasis;
        }

        static Quaternion LevelYawRotation(Quaternion datasetCameraRotation, Transform xrCamera)
        {
            var datasetForward = Vector3.ProjectOnPlane(
                datasetCameraRotation * Vector3.forward, Vector3.up);
            var xrForward = Vector3.ProjectOnPlane(xrCamera.forward, Vector3.up);
            if (datasetForward.sqrMagnitude < 0.0001f) datasetForward = Vector3.forward;
            if (xrForward.sqrMagnitude < 0.0001f)
            {
                var parentForward = xrCamera.parent == null ? Vector3.forward : xrCamera.parent.forward;
                xrForward = Vector3.ProjectOnPlane(parentForward, Vector3.up);
                if (xrForward.sqrMagnitude < 0.0001f) xrForward = Vector3.forward;
            }
            var yaw = Vector3.SignedAngle(datasetForward.normalized, xrForward.normalized, Vector3.up);
            return Quaternion.AngleAxis(yaw, Vector3.up);
        }

        public JObject CurrentJson() => JsonForWorldToCamera(camera.transform.worldToLocalMatrix);

        // Convert a predicted world-space pose without moving the live XR camera.
        public JObject JsonForPose(Vector3 worldPosition, Quaternion worldRotation) =>
            JsonForWorldToCamera(
                Matrix4x4.TRS(worldPosition, worldRotation, Vector3.one).inverse);

        /// <summary>
        /// Convert an archived Open3D/OpenCV world-to-camera matrix back into
        /// this session's Unity world. Unlike tracking-space poses, this remains
        /// stable when the Quest scene is anchored from a different room origin.
        /// </summary>
        public Pose6Dof WorldPoseForOpen3dExtrinsic(ReadOnlySpan<double> values)
        {
            if (streamRoot == null || values.Length != 16)
                throw new InvalidOperationException(
                    "Open3D camera conversion needs an initialized scene and 16 values");
            var extrinsic = Matrix4x4.identity;
            for (var column = 0; column < 4; column++)
            for (var row = 0; row < 4; row++)
                extrinsic[row, column] = (float)values[column * 4 + row];
            // JsonForWorldToCamera writes:
            // E = CameraBasis * Scale(1/scale) * W2C_Unity * UnityFromOpen3D.
            // Algebraically invert that conversion before extracting the pose.
            var worldToCamera = Matrix4x4.Scale(Vector3.one * scale)
                                * CameraBasis * extrinsic * unityFromOpen3d.inverse;
            var cameraToWorld = worldToCamera.inverse;
            var position = new Vector3(
                cameraToWorld.m03, cameraToWorld.m13, cameraToWorld.m23);
            return Pose6Dof.FromTransform(position, RotationFromMatrix(cameraToWorld));
        }

        JObject JsonForWorldToCamera(Matrix4x4 worldToCamera)
        {
            var open3dFromUnityCamera = CameraBasis * Matrix4x4.Scale(Vector3.one / scale)
                                      * worldToCamera * unityFromOpen3d;
            var width = 1920;
            var height = 1920;
            var fy = height / (2.0 * Math.Tan(camera.fieldOfView * Math.PI / 360.0));
            var horizontal = 2.0 * Math.Atan(Math.Tan(camera.fieldOfView * Math.PI / 360.0) * camera.aspect);
            var fx = width / (2.0 * Math.Tan(horizontal / 2.0));
            return new JObject
            {
                ["class_name"] = "PinholeCameraParameters",
                ["extrinsic"] = WriteColumnMajor(open3dFromUnityCamera, 4),
                ["intrinsic"] = new JObject
                {
                    ["height"] = height,
                    ["intrinsic_matrix"] = new JArray(fx, 0, 0, 0, fy, 0, (width - 1) / 2.0, (height - 1) / 2.0, 1),
                    ["width"] = width,
                },
                ["version_major"] = 1,
                ["version_minor"] = 0,
            };
        }

        public void CurrentPose(out Vector3 position, out Vector3 forward)
        {
            // Point splats transform Open3D stream positions by reflecting Z,
            // then by streamRoot.localToWorldMatrix. Invert that exact render
            // transform so ViVo sees the viewer in the point clouds' metre
            // coordinate system (CurrentJson intentionally remains in the
            // legacy millimetre camera-calibration system).
            position = WorldPositionToOpen3d(camera.transform.position);
            forward = streamRoot.worldToLocalMatrix.MultiplyVector(camera.transform.forward).normalized;
            forward.z = -forward.z;
        }

        /// <summary>Convert a live or predicted Unity-world point to corpus metres.</summary>
        public Vector3 WorldPositionToOpen3d(Vector3 worldPosition)
        {
            var position = streamRoot.worldToLocalMatrix.MultiplyPoint3x4(worldPosition);
            position.z = -position.z;
            return position;
        }

        public void CurrentFrustum(out Vector3 position, out Vector3 forward,
            out Vector3 up, out float verticalFovDegrees, out float aspect,
            out float near, out float far)
        {
            CurrentPose(out position, out forward);
            up = streamRoot.worldToLocalMatrix.MultiplyVector(camera.transform.up).normalized;
            up.z = -up.z;
            verticalFovDegrees = camera.fieldOfView;
            aspect = camera.aspect;
            near = camera.nearClipPlane;
            far = camera.farClipPlane;
        }

        static Matrix4x4 ReadColumnMajor(JArray values, int size)
        {
            var matrix = Matrix4x4.identity;
            for (var column = 0; column < size; column++)
            for (var row = 0; row < size; row++)
                matrix[row, column] = values[column * size + row].Value<float>();
            return matrix;
        }

        static JArray WriteColumnMajor(Matrix4x4 matrix, int size)
        {
            var result = new JArray();
            for (var column = 0; column < size; column++)
            for (var row = 0; row < size; row++) result.Add(matrix[row, column]);
            return result;
        }

        static Matrix4x4 MatrixRotation(Matrix4x4 value)
        {
            value.m03 = value.m13 = value.m23 = 0;
            value.m30 = value.m31 = value.m32 = 0;
            value.m33 = 1;
            return value;
        }

        static Quaternion RotationFromMatrix(Matrix4x4 matrix) =>
            Quaternion.LookRotation(matrix.GetColumn(2), matrix.GetColumn(1));
    }
}
