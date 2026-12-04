using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.InputSystem.XR;
using UnityEngine.XR;

namespace Vs4d.Quest
{
    public static class QuestBootstrap
    {
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        static void CreateApplication()
        {
            if (Object.FindFirstObjectByType<StreamingController>() != null) return;
            Application.runInBackground = true;
            QualitySettings.vSyncCount = 0;
            var app = new GameObject("Vs4dQuestClient");
            Object.DontDestroyOnLoad(app);

            var config = QuestClientConfig.Load();
            Debug.Log($"Quest client config: {config.Provenance}");
            // Created before the rig so the pose source, the startup gate, and
            // the UI all read one decision instead of probing XR separately.
            var displayMode = app.AddComponent<Vs4dDisplayMode>();
            displayMode.Initialize(config.displayMode);
            var flatInput = app.AddComponent<FlatscreenInput>();

            var rig = new GameObject("XR Rig");
            rig.transform.SetParent(app.transform, false);
            var cameraOffset = new GameObject("Camera Floor Offset");
            cameraOffset.transform.SetParent(rig.transform, false);
            var cameraObject = new GameObject("Center Eye Camera");
            // Configure TrackedPoseDriver while inactive so its OnEnable hook
            // sees and enables the direct HMD input actions below.
            cameraObject.SetActive(false);
            cameraObject.tag = "MainCamera";
            cameraObject.transform.SetParent(cameraOffset.transform, false);
            var camera = cameraObject.AddComponent<Camera>();
            camera.nearClipPlane = 0.05f;
            camera.farClipPlane = 1000f;
            camera.stereoTargetEye = StereoTargetEyeMask.Both;
            camera.clearFlags = CameraClearFlags.Skybox;
            camera.backgroundColor = new Color(0.008f, 0.012f, 0.025f, 1f);
            cameraObject.AddComponent<AudioListener>();
            var pose = cameraObject.AddComponent<TrackedPoseDriver>();
            pose.trackingType = TrackedPoseDriver.TrackingType.RotationAndPosition;
            pose.updateType = TrackedPoseDriver.UpdateType.UpdateAndBeforeRender;
            // A TrackedPoseDriver created in code has no bindings by default.
            // Bind the camera's local pose to OpenXR's center-eye controls so
            // physical Quest rotation and room-scale movement move the camera
            // inside the rig without moving the streamed world. QuestLocomotion
            // disables the driver if the run turns out to be flat-screen.
            pose.positionInput = new InputActionProperty(new InputAction(
                "HMD position", InputActionType.PassThrough,
                "<XRHMD>/centerEyePosition"));
            pose.rotationInput = new InputActionProperty(new InputAction(
                "HMD rotation", InputActionType.PassThrough,
                "<XRHMD>/centerEyeRotation"));
            var capsule = rig.AddComponent<CharacterController>();
            capsule.radius = 0.28f;
            capsule.height = 1.7f;
            capsule.center = new Vector3(0, capsule.height * 0.5f, 0);
            capsule.skinWidth = 0.03f;
            capsule.stepOffset = 0.38f;
            capsule.slopeLimit = 48f;
            capsule.minMoveDistance = 0;
            var locomotion = rig.AddComponent<QuestLocomotion>();
            locomotion.Initialize(camera, cameraOffset.transform, pose, displayMode,
                flatInput);

            var renderer = app.AddComponent<VolumetricRenderer>();
            renderer.Initialize(config.geometryScale, config.textureCacheGb,
                config.geometryCacheGb, config.maxVideoDecoders,
                config.geometryDecoderThreads, config.geometryCacheRoot,
                config.textureMemoryBudgetMb, config.geometryWindowFrames,
                config.textureChunkLeadFrames, config.videoOperatingRate,
                config.videoPriority);
            var startupEnvironment = app.AddComponent<StartupEnvironment>();
            startupEnvironment.Initialize(renderer.SceneRoot, camera);
            var baselineRenderer = app.AddComponent<BaselinePointRenderer>();
            baselineRenderer.Initialize(renderer.SceneRoot, config.pointSplatSize, camera);
            var controller = app.AddComponent<StreamingController>();
            controller.Initialize(camera, renderer, baselineRenderer, displayMode,
                flatInput);
            cameraObject.SetActive(true);
        }
    }

    public sealed class QuestLocomotion : MonoBehaviour
    {
        public float speed = 2f;
        public float turnDegreesPerSecond = 45f;
        public float standingEyeHeight = 1.7f;
        public float gravity = -9.81f;
        public float stageFrontHalfWidth = 12f;
        public float stageFrontNearDistance = 5f;
        public float stageFrontFarDistance = 25f;

        const float MinimumFloorTrackedHeight = 0.65f;
        CharacterController capsule;
        Camera xrCamera;
        Transform cameraOffset;
        Transform stageRoot;
        TrackedPoseDriver poseDriver;
        Vs4dDisplayMode displayMode;
        FlatscreenInput flatInput;
        float flatPitch;
        float verticalSpeed;
        bool floorModeRequested;
        bool heightFallbackReady;

        bool Flatscreen => displayMode != null && displayMode.FlatscreenActive;

        public void Initialize(Camera camera, Transform floorOffset,
            TrackedPoseDriver driver = null, Vs4dDisplayMode mode = null,
            FlatscreenInput flat = null)
        {
            xrCamera = camera;
            cameraOffset = floorOffset;
            poseDriver = driver;
            displayMode = mode;
            flatInput = flat;
        }

        public void ConstrainToStageFront(Transform sceneRoot)
        {
            stageRoot = sceneRoot;
            KeepHeadInsideStageFront();
        }

        void Awake() => capsule = GetComponent<CharacterController>();

        IEnumerator Start()
        {
            // Prefer Quest's floor-relative tracking. Some runtimes start in
            // device-relative mode, so give OpenXR a few frames to initialize
            // before deciding whether the standing-height fallback is needed.
            // A flat-screen run has no subsystem to ask and always falls back.
            for (var attempt = 0; attempt < 12 && !floorModeRequested; attempt++)
            {
                var inputs = new List<XRInputSubsystem>();
                SubsystemManager.GetSubsystems(inputs);
                foreach (var input in inputs)
                    floorModeRequested |= input.TrySetTrackingOriginMode(TrackingOriginModeFlags.Floor);
                yield return null;
            }
            // Let the TrackedPoseDriver consume the selected origin before
            // deciding whether the headset pose still needs an eye offset.
            yield return null;
            yield return null;
            heightFallbackReady = true;
        }

        void Update()
        {
            if (xrCamera == null) xrCamera = Camera.main;
            if (capsule == null || xrCamera == null) return;
            var wasGrounded = capsule.isGrounded;
            ApplyStandingHeightFallback();
            FitCapsuleToHead();

            var input = ReadInput();
            var forward = Vector3.ProjectOnPlane(xrCamera.transform.forward, Vector3.up).normalized;
            var side = Vector3.ProjectOnPlane(xrCamera.transform.right, Vector3.up).normalized;
            var horizontal = Vector3.ClampMagnitude(
                forward * input.Movement.y + side * input.Movement.x, 1f) * speed;

            if ((wasGrounded || capsule.isGrounded) && verticalSpeed < 0) verticalSpeed = -1f;
            else verticalSpeed += gravity * Time.unscaledDeltaTime;
            capsule.Move((horizontal + Vector3.up * verticalSpeed) * Time.unscaledDeltaTime);
            KeepHeadInsideStageFront();

            transform.RotateAround(xrCamera.transform.position, Vector3.up,
                input.TurnRate * turnDegreesPerSecond * Time.unscaledDeltaTime
                + input.YawDegrees);
            // Pitch is the headset's job in XR. On a flat screen nothing else
            // writes the camera's local rotation, so it is reapplied every frame
            // rather than only when the drag delta is non-zero.
            if (Flatscreen) ApplyFlatPitch(input.PitchDegrees);
        }

        LocomotionInput ReadInput()
        {
            if (!Flatscreen) return ReadThumbsticks();
            // TrackedPoseDriver would keep writing the absent HMD pose over the
            // camera's local transform and cancel the touch pitch every frame.
            if (poseDriver != null && poseDriver.enabled) poseDriver.enabled = false;
            return flatInput == null ? new LocomotionInput() : flatInput.Read();
        }

        static LocomotionInput ReadThumbsticks()
        {
            var left = InputDevices.GetDeviceAtXRNode(XRNode.LeftHand);
            var right = InputDevices.GetDeviceAtXRNode(XRNode.RightHand);
            left.TryGetFeatureValue(UnityEngine.XR.CommonUsages.primary2DAxis, out var movement);
            right.TryGetFeatureValue(UnityEngine.XR.CommonUsages.primary2DAxis, out var turning);
            return new LocomotionInput { Movement = movement, TurnRate = turning.x };
        }

        void ApplyFlatPitch(float deltaDegrees)
        {
            flatPitch = FlatscreenInput.ClampPitch(flatPitch, deltaDegrees);
            xrCamera.transform.localRotation = Quaternion.Euler(flatPitch, 0, 0);
        }

        void KeepHeadInsideStageFront()
        {
            if (stageRoot == null || xrCamera == null || capsule == null) return;
            var localHead = stageRoot.InverseTransformPoint(xrCamera.transform.position);
            var clampedHead = ClampStageFrontLocalPoint(localHead, stageFrontHalfWidth,
                stageFrontNearDistance, stageFrontFarDistance);
            var correction = stageRoot.TransformPoint(clampedHead) - xrCamera.transform.position;
            correction.y = 0f;
            if (correction.sqrMagnitude > 0.000001f) capsule.Move(correction);
        }

        public static Vector3 ClampStageFrontLocalPoint(Vector3 localPoint, float halfWidth,
            float nearDistance, float farDistance)
        {
            halfWidth = Mathf.Max(0f, halfWidth);
            nearDistance = Mathf.Max(0f, nearDistance);
            farDistance = Mathf.Max(nearDistance, farDistance);
            localPoint.x = Mathf.Clamp(localPoint.x, -halfWidth, halfWidth);
            // Open3D's stage faces +Z. Scene geometry reflects Z when imported
            // into Unity, so the audience area in front of it is local -Z.
            localPoint.z = Mathf.Clamp(localPoint.z, -farDistance, -nearDistance);
            return localPoint;
        }

        void ApplyStandingHeightFallback()
        {
            if (cameraOffset == null || !heightFallbackReady) return;
            var rawHeight = xrCamera.transform.localPosition.y;
            var targetOffset = rawHeight < MinimumFloorTrackedHeight ? standingEyeHeight : 0f;
            var local = cameraOffset.localPosition;
            local.y = targetOffset;
            cameraOffset.localPosition = local;
        }

        void FitCapsuleToHead()
        {
            var localHead = transform.InverseTransformPoint(xrCamera.transform.position);
            var radius = capsule.radius;
            var height = Mathf.Clamp(localHead.y, radius * 2f, 2.2f);
            var center = new Vector3(localHead.x, height * 0.5f, localHead.z);
            var step = Mathf.Min(0.38f, Mathf.Max(0, height - radius * 2f));
            if (Mathf.Abs(capsule.height - height) > 0.005f) capsule.height = height;
            if ((capsule.center - center).sqrMagnitude > 0.000025f) capsule.center = center;
            if (Mathf.Abs(capsule.stepOffset - step) > 0.005f) capsule.stepOffset = step;
        }
    }
}
