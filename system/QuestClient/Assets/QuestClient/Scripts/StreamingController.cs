using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Threading;
using System.Threading.Tasks;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using TMPro;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.UI;
using UnityEngine.XR;
using UnityEngine.Profiling;
using Debug = UnityEngine.Debug;

namespace Vs4d.Quest
{
    public sealed class StreamingController : MonoBehaviour
    {
        QuestClientConfig clientConfig;
        QuestApiClient api;
        StreamConfig streamConfig;
        StreamManifest manifest;
        StreamManifest previousManifest;
        VolumetricRenderer volumetric;
        BaselinePointRenderer baselinePoints;
        VegaRenderer vegaRenderer;
        VegaQuestPlayer vegaPlayer;
        NevoRenderer nevoRenderer;
        NevoQuestPlayer nevoPlayer;
        bool IsNevoHold => clientConfig.IsNeVo
            && clientConfig.baselineDatasetManifest == NevoQuestPlayer.HoldManifest;
        Task<VegaStreamSegment> vegaPendingSegment;
        Task<NevoStreamSegment> nevoPendingSegment;
        CancellationTokenSource visualBaselineMediaCancellation;
        readonly BaselineFreezeCounter visualBaselineFreezes = new();
        long visualBaselineTargetFrames;
        int VisualLoopFrames => clientConfig.IsNeVo ? nevoPlayer?.FrameCount ?? 0 : vegaPlayer?.FrameCount ?? 0;
        int VisualFps => (clientConfig.IsNeVo ? nevoPlayer?.Catalog?.fps : vegaPlayer?.Catalog?.fps)
            ?? clientConfig.sessionWindowFps;
        int VisualWindowFrames => clientConfig.visualBaselineStreamingMode
            ? VisualFps
            : VisualLoopFrames;
        int visualBaselineActiveSegment = -1;
        int visualBaselineDownloadFailures;
        int visualSegmentFailures;
        string visualPlaybackError;
        string[] visualBaselineSelection = Array.Empty<string>();
        string[] visualBaselinePendingSelection = Array.Empty<string>();
        readonly List<JObject> vegaFrameMetrics = new();
        float vegaPresentationAccumulator;
        long visualDisplayedSourceSlot = -1;
        long visualSourceFramesDropped;
        bool VisualOnDemand => sessionWindow != null && clientConfig.IsOfflineVisualBaseline
            && clientConfig.visualBaselineStreamingMode && string.IsNullOrWhiteSpace(clientConfig.studyTrial);
        string ClockPlaybackPolicy => sessionWindow != null
            ? "broadcast-clock-catch-up-v1" : "playback-clock-catch-up-v1";
        string TcpPlaybackPolicy => baselineHeader?.Mode == BaselineMode.MetaStream
            || baselineHeader?.Mode == BaselineMode.DeltaStream
            ? (sessionWindow == null ? "fixed-source-time-sequential-v1" : SessionWindow.Policy)
            : ClockPlaybackPolicy;
        string VisualPlaybackPolicy => clientConfig.visualBaselineStreamingMode
            ? ClockPlaybackPolicy : $"{clientConfig.NormalizedPipeline}-{VisualLoopFrames}-frame-offline-v1";
        int vegaDisplayedFrame = -1;
        long vegaPresentedSlots;
        long vegaPresentationCallbacks;
        long vegaRenderScheduleDroppedFrames;
        long vegaEncodedBytesPresented;
        double vegaPlaybackStartedMs = -1;
        double vegaPlaybackEndedMs = -1;
        bool vegaFinishRequested;
        BaselineStreamClient baselineClient;
        BaselineConnectionHeader baselineHeader;
        readonly BaselineFreezeCounter baselineFreezes = new();
        readonly BaselineFreezeCounter meshPresentationQuality = new();
        readonly ObjectAdvanceCounter baselineObjectAdvance = new();
        readonly ObjectAdvanceCounter meshObjectAdvance = new();
        readonly List<JObject> baselineFrameMetrics = new();
        float baselinePresentationAccumulator;
        long baselineDisplayedFrame = -1;
        long baselineAdvancedFrames;
        long baselinePresentationCallbacks;
        long baselineSourceFramesDropped;
        long baselineRenderScheduleDroppedFrames;
        long baselineTargetPresentationFrames;
        double baselineFirstFrameMs = -1;
        double baselinePlaybackStartedMs = -1;
        double baselinePlaybackEndedMs = -1;
        bool baselineInputEndLogged;
        bool baselineFinishRequested;
        string baselineDisconnectReason;
        bool baselinePreviewsHidden;
        StartupEnvironment startupEnvironment;
        Open3dCameraConverter viewpoint;
        BandwidthEstimator bandwidth;
        SemaphoreSlim downloadGate;
        Camera xrCamera;
        QuestLocomotion locomotion;
        OfflineViewpointTrajectory offlineTrajectory;
        double lastSelectionBandwidthMbps;
        CancellationTokenSource cancellation;
        string broadcastId;
        string status = "A: connect/start   X: edit server URL";
        bool running;
        bool streaming;
        bool previousA;
        bool previousX;
        bool previousY;
        InputAction startAction;
        InputAction editUrlAction;
        InputAction cycleSkyboxAction;
        InputAction warmupAction;
        bool previousB;
        GeometryWarmup warmup;
        GeometryWarmupProgress warmupProgress;
        CancellationTokenSource warmupCancellation;
        bool requestedAllFilesAccess;
        bool attemptedCacheRebind;
        bool autoWarmupStarted;
        float nextStorageCheck;
        TouchScreenKeyboard keyboard;
        float playbackTime;
        float playbackAccumulator;
        float sourceAccumulator;
        int sourceFrame;
        int sequence;
        long meshPresentationSlots;
        long meshRenderScheduleDroppedFrames;
        double meshPlaybackStartedMs = -1;
        double meshPlaybackEndedMs = -1;
        TaskCompletionSource<bool> meshPlaybackComplete;
        CancellationTokenSource mediaCancellation;
        int currentSegment;
        // The manifest revision the last downloaded segment was built from, so a
        // segment cannot be staged twice from the same ladder solve. -1 means
        // nothing has been staged yet.
        int stagedManifestT = -1;
        int inFlightNetworkSegments;
        List<TransferReservation> reservations = new();
        int activeSegmentTasks;
        double startedAtMs;
        SessionWindow sessionWindow;
        CancellationTokenSource sessionMedia;
        Task runSetup;
        Task windowMeshRequests;
        bool closingWindow;
        string windowError;
        double? firstWindowFrameMs;
        double windowStopObservedMs;
        double? DeadlineObservedMs => sessionWindow == null ? (double?)null
            : windowStopObservedMs - sessionWindow.StartMs;
        bool PastSessionDeadline => sessionWindow != null && sessionWindow.Expired(ElapsedMs());
        JArray sessionCameraSamples;

        long peakUnityAllocatedBytes;
        long peakResidentTextureBytes;
        readonly List<JObject> renderBatch = new();
        readonly List<JObject> segmentMetrics = new();
        readonly Dictionary<int, HashSet<string>> bandwidthPolicyBySegment = new();
        readonly Dictionary<int, Dictionary<string, float>> presentationWeightsBySegment = new();
        readonly Dictionary<int, Dictionary<string, int>> boundaryRecoveries = new();
        readonly object boundaryRecoveryGate = new();
        int appliedBandwidthPolicySegment = -1;
        readonly Dictionary<string, Dictionary<string, int>> totalBitrateCounts = new();
        readonly Dictionary<string, Dictionary<string, int>> intervalBitrateCounts = new();
        Task uploadChain = Task.CompletedTask;
        ServerLogRelay logRelay;
        // Captured on the Unity main thread so chained uploads can be scheduled
        // back onto it; UnityWebRequest cannot be issued from the thread pool.
        TaskScheduler mainThread = TaskScheduler.Default;
        Transform hudRoot;
        RectTransform hudPanel;
        TextMeshProUGUI statusText;
        Material hudFontMaterial;
        bool viewpointInitialized;
        ViewportPredictor viewpointPredictor;
        ViewportPredictorTuner viewpointTuner;
        string viewpointTuningSummary = "not tuned";
        ViewportTraceLogger viewportTrace;
        const int ViewportUploadBatchRows = 72;
        const float HudUiScale = 2.5f;
        const float HudPhysicalScale = 1.25f;
        double viewportSampleInterval;
        double nextViewportSampleTime;
        readonly Dictionary<string, double> warmRecoveryRetryAfter = new();
        readonly HashSet<string> warmRecoveriesInFlight = new();
        // Set from the server's decode tuning each time a run starts.
        bool benchmarkRequested;
        float skyboxNoticeUntil;
        string questIp = "Unavailable";
        float nextIpRefresh;
        float nextLaunchProfileRefresh;
        bool launchProfileRefreshBusy;
        string idlePresentationKey = "";
        string completedStudyTrial = "";
        bool experimentComplete;
        bool questionnaireActive;
        QuestQuestionnairePanel questionnairePanel;
        Vs4dDisplayMode displayMode;
        FlatscreenInput flatInput;
        FlatscreenControls flatControls;
        int applicationPauseCount;

        /// <summary>
        /// Whether this run drives a flat screen. False while the mode is still
        /// being resolved, so nothing commits to the touch path prematurely.
        /// </summary>
        bool Flatscreen => displayMode != null && displayMode.FlatscreenActive;

        public void Initialize(Camera camera, VolumetricRenderer renderer,
            BaselinePointRenderer pointRenderer, Vs4dDisplayMode mode = null,
            FlatscreenInput flat = null)
        {
            xrCamera = camera;
            displayMode = mode;
            flatInput = flat;
            locomotion = xrCamera.GetComponentInParent<QuestLocomotion>();
            volumetric = renderer;
            baselinePoints = pointRenderer;
            startupEnvironment = renderer.GetComponent<StartupEnvironment>();
            clientConfig = QuestClientConfig.Load();
            api = new QuestApiClient(clientConfig.serverUrl);
            // Subscribed before anything else runs so warm-up and startup
            // failures reach the server too, not just failures during a run.
            // Reads `api` through a lambda because editing the server URL
            // replaces the client.
            logRelay?.Unsubscribe();
            logRelay = new ServerLogRelay(() => api);
            logRelay.Subscribe();
            bandwidth = new BandwidthEstimator(clientConfig.initialBandwidthMbps);
            downloadGate = new SemaphoreSlim(
                Math.Max(1, clientConfig.downloadConcurrency),
                Math.Max(1, clientConfig.downloadConcurrency));
            viewpoint = new Open3dCameraConverter(clientConfig.worldScale);
            viewpointPredictor = new ViewportPredictor(
                Math.Max(0.05f, clientConfig.viewportHistoryWindowSec));
            viewpointTuner = new ViewportPredictorTuner();
            viewportSampleInterval = 1.0 / Math.Max(1f, clientConfig.viewportSampleRateHz);
            RefreshQuestIp();
            ConfigureControllerInput();
            CreateStatusText();
            // The questionnaire's pointer plumbing depends on the display mode,
            // which is not resolved yet, so the panel is built from the
            // coroutine below rather than here.
            questionnairePanel = gameObject.AddComponent<QuestQuestionnairePanel>();
            questionnairePanel.Initialize(xrCamera);
            Application.onBeforeRender += ApplyOfflineTrajectory;
            StartCoroutine(InitializeViewpointWhenTracked());
        }

        IEnumerator InitializeViewpointWhenTracked()
        {
            status = "Waiting for head tracking...";
            // A flat screen has no tracker to wait for. Without this the phone
            // build sits on this line forever and never anchors the dataset.
            while (!IsHeadTracked() && !Flatscreen) yield return null;

            // Let TrackedPoseDriver apply the first valid center-eye pose before
            // aligning the Open3D dataset with it. This calibration happens only
            // once; SceneRoot remains fixed in world space afterward.
            yield return new WaitForEndOfFrame();
            // Preserve Open3D's Y-up floor instead of importing the authored
            // reference camera's pitch/roll into the whole Quest world.
            var locomotion = xrCamera.GetComponentInParent<QuestLocomotion>();
            var floorOrigin = locomotion?.transform;
            viewpoint.Initialize(xrCamera, volumetric.SceneRoot, keepWorldLevel: true,
                floorOrigin: floorOrigin);
            locomotion?.ConstrainToStageFront(volumetric.SceneRoot);
            viewpointInitialized = true;
            OpenViewportTrace();
            if (Flatscreen) CreateFlatscreenControls();
            questionnairePanel.Prepare(Flatscreen);
            status = Flatscreen
                ? "World ready. Tap START STREAM."
                : "World anchored. A: connect/start   X: edit server URL";
            Debug.Log($"Quest world anchored at {volumetric.SceneRoot.position}; "
                      + (Flatscreen
                          ? "touch look and locomotion now move only the camera."
                          : "head pose and XR-rig locomotion now move only the camera."));
        }

        void CreateFlatscreenControls()
        {
            if (flatControls != null) return;
            flatControls = gameObject.AddComponent<FlatscreenControls>();
            // The same handlers the Touch buttons call, so the two input paths
            // cannot drift apart on what "start" or "warm cache" means.
            flatControls.Initialize(TriggerStart, TriggerEditUrl, TriggerCycleSkybox,
                TriggerSecondaryAction);
        }

        static bool IsHeadTracked()
        {
            var head = InputDevices.GetDeviceAtXRNode(XRNode.Head);
            if (!head.isValid) return false;
            if (head.TryGetFeatureValue(UnityEngine.XR.CommonUsages.isTracked, out var tracked)
                && tracked) return true;
            if (!head.TryGetFeatureValue(UnityEngine.XR.CommonUsages.trackingState, out var state))
                return false;
            const UnityEngine.XR.InputTrackingState required =
                UnityEngine.XR.InputTrackingState.Position | UnityEngine.XR.InputTrackingState.Rotation;
            return (state & required) == required;
        }

        void RefreshQuestIp()
        {
            var detected = DetectQuestIpv4();
            if (detected != questIp)
            {
                questIp = detected;
                Debug.Log("Quest LAN IPv4 address detected for the startup display");
            }
            nextIpRefresh = Time.unscaledTime + 5f;
        }

        static string DetectQuestIpv4()
        {
            try
            {
                var addresses = NetworkInterface.GetAllNetworkInterfaces()
                    .Where(network => network.OperationalStatus == OperationalStatus.Up
                                      && network.NetworkInterfaceType
                                      != NetworkInterfaceType.Loopback)
                    .OrderBy(network => network.NetworkInterfaceType
                                        == NetworkInterfaceType.Wireless80211 ? 0 : 1)
                    .SelectMany(network => network.GetIPProperties().UnicastAddresses)
                    .Where(address => address.Address.AddressFamily
                                      == AddressFamily.InterNetwork)
                    .Select(address => address.Address.ToString());
                return PreferLanIpv4(addresses);
            }
            catch (Exception error)
            {
                Debug.LogWarning($"Quest IP detection: {error.Message}");
                return "Unavailable";
            }
        }

        public static string PreferLanIpv4(IEnumerable<string> candidates)
        {
            var usable = candidates.Select(value =>
                    IPAddress.TryParse(value, out var address) ? address : null)
                .Where(address => address != null
                                  && address.AddressFamily == AddressFamily.InterNetwork
                                  && !IPAddress.IsLoopback(address))
                .Where(address =>
                {
                    var bytes = address.GetAddressBytes();
                    return !(bytes[0] == 0 || bytes[0] == 169 && bytes[1] == 254);
                }).ToArray();
            var lan = usable.FirstOrDefault(address =>
            {
                var bytes = address.GetAddressBytes();
                return bytes[0] == 10
                       || bytes[0] == 172 && bytes[1] >= 16 && bytes[1] <= 31
                       || bytes[0] == 192 && bytes[1] == 168;
            });
            return (lan ?? usable.FirstOrDefault())?.ToString() ?? "Unavailable";
        }

        /// <summary>
        /// Requesting exactly the estimated capacity means a segment needs a
        /// whole segment interval to arrive, so a drained buffer can never
        /// refill and every object stays frozen. Reserve headroom so transfers
        /// land early and buffer level can actually recover.
        /// </summary>
        public static float RequestBudgetMbps(double estimatedMbps, float safetyFactor) =>
            (float)(estimatedMbps * Mathf.Clamp(safetyFactor, 0.25f, 1f));

        /// <summary>
        /// Shares the safe link budget with transfers that are still active.
        /// An older segment already has enough parallel file requests to fill
        /// the link, so giving an overlapping selection the full budget cannot
        /// increase throughput; it only commits another oversized segment
        /// before the older transfer can update the bandwidth estimate.
        /// </summary>
        public static float RequestBudgetMbps(double estimatedMbps, float safetyFactor,
            int inFlightSegments) =>
            RequestBudgetMbps(estimatedMbps, safetyFactor)
            / (Math.Max(0, inFlightSegments) + 1);

        public static double GeometryPreparationPriority(int segmentId, float weight,
            float bufferLevel, bool hasPlayableContent)
        {
            // View importance must dominate geometry size and task arrival order.
            // Missing/starved objects receive additional urgency, while segment
            // recency only breaks otherwise-near ties.
            return Math.Max(0, weight) * 1_000_000.0
                   + (!hasPlayableContent ? 200_000.0 : 0)
                   + (bufferLevel < 0.1f ? 100_000.0 : 0)
                   + Math.Max(0, segmentId) * 100.0;
        }

        void ConfigureControllerInput()
        {
            // OpenXR exposes Quest Touch A and X as primary buttons. Y is the
            // unused left-hand secondary button, so it cycles the environment.
            startAction = new InputAction("Start stream", InputActionType.Button,
                "<XRController>{RightHand}/primaryButton");
            editUrlAction = new InputAction("Edit server URL", InputActionType.Button,
                "<XRController>{LeftHand}/primaryButton");
            cycleSkyboxAction = new InputAction("Cycle skybox", InputActionType.Button,
                "<XRController>{LeftHand}/secondaryButton");
            // B, the unused right-hand secondary button. The warm-up is a
            // deliberate, one-off operation, never automatic on launch.
            warmupAction = new InputAction("Warm geometry cache", InputActionType.Button,
                "<XRController>{RightHand}/secondaryButton");
            startAction.Enable();
            editUrlAction.Enable();
            cycleSkyboxAction.Enable();
            warmupAction.Enable();
        }

        void CreateStatusText()
        {
            hudRoot = new GameObject("QuestHud").transform;
            hudRoot.SetParent(xrCamera.transform, false);

            var canvasObject = new GameObject("QuestHudCanvas",
                typeof(RectTransform), typeof(Canvas), typeof(CanvasScaler));
            canvasObject.transform.SetParent(hudRoot, false);
            canvasObject.transform.localScale = Vector3.one
                                                * (0.001f * HudPhysicalScale / HudUiScale);
            hudPanel = canvasObject.GetComponent<RectTransform>();
            hudPanel.sizeDelta = new Vector2(1400, 1000) * HudUiScale;
            var canvas = canvasObject.GetComponent<Canvas>();
            canvas.renderMode = RenderMode.WorldSpace;
            canvas.worldCamera = xrCamera;
            canvas.sortingOrder = 1900;
            canvas.additionalShaderChannels |= AdditionalCanvasShaderChannels.TexCoord1
                                               | AdditionalCanvasShaderChannels.Normal
                                               | AdditionalCanvasShaderChannels.Tangent;
            var scaler = canvasObject.GetComponent<CanvasScaler>();
            scaler.uiScaleMode = CanvasScaler.ScaleMode.ConstantPixelSize;
            scaler.dynamicPixelsPerUnit = 2.5f;

            var panel = canvasObject.AddComponent<Image>();
            panel.color = new Color(0.018f, 0.026f, 0.052f, 0.985f);
            panel.raycastTarget = false;
            var shadow = canvasObject.AddComponent<Shadow>();
            shadow.effectColor = new Color(0, 0, 0, 0.55f);
            shadow.effectDistance = new Vector2(0, -8f * HudUiScale);
            shadow.useGraphicAlpha = true;
            var outline = canvasObject.AddComponent<Outline>();
            outline.effectColor = new Color(0.16f, 0.48f, 0.9f, 0.42f);
            outline.effectDistance = Vector2.one * 2f * HudUiScale;
            outline.useGraphicAlpha = true;

            var textObject = new GameObject("QuestStatus", typeof(RectTransform));
            textObject.transform.SetParent(canvasObject.transform, false);
            var textRect = textObject.GetComponent<RectTransform>();
            textRect.anchorMin = textRect.anchorMax = new Vector2(0.5f, 0.5f);
            textRect.pivot = new Vector2(0.5f, 0.5f);
            textRect.sizeDelta = new Vector2(1280, 900) * HudUiScale;
            statusText = textObject.AddComponent<TextMeshProUGUI>();
            var font = Resources.Load<TMP_FontAsset>("Fonts & Materials/LiberationSans SDF");
            if (font == null)
                throw new InvalidOperationException(
                    "TextMesh Pro Essentials are missing. Run VS4D > Configure Quest Project before building.");
            hudFontMaterial = new Material(font.material)
            {
                name = "VS4D Startup HUD SDF Material",
            };
            if (hudFontMaterial.HasProperty("_FaceDilate"))
                hudFontMaterial.SetFloat("_FaceDilate", 0.06f);
            if (hudFontMaterial.HasProperty("_OutlineSoftness"))
                hudFontMaterial.SetFloat("_OutlineSoftness", 0f);
            statusText.font = font;
            statusText.fontSharedMaterial = hudFontMaterial;
            statusText.fontSize = 35f * HudUiScale;
            statusText.fontStyle = FontStyles.Normal;
            statusText.alignment = TextAlignmentOptions.Center;
            statusText.textWrappingMode = TextWrappingModes.Normal;
            statusText.overflowMode = TextOverflowModes.Truncate;
            statusText.enableAutoSizing = false;
            statusText.extraPadding = true;
            statusText.richText = true;
            statusText.raycastTarget = false;
            statusText.color = Color.white;
        }

        /// <summary>
        /// Where the world-space panel sits in front of the camera. The Quest
        /// placement keeps the tutorial inside the FOV and beyond the
        /// uncomfortable near-focus region; on a phone that same panel covers
        /// only half the screen height, so it moves closer and lifts clear of
        /// the control bar along the bottom edge.
        /// </summary>
        Vector3 HudPlacement => Flatscreen
            ? new Vector3(0, 0.12f, 1.35f)
            : new Vector3(0, -0.15f, 2.1f);

        string HudSubtitle => Flatscreen
            ? "ANDROID FLAT-SCREEN CLIENT" : "QUEST 3 USER STUDY";

        string DeviceIpLabel => Flatscreen ? "Device IP" : "Quest IP";

        string QuickControls => Flatscreen
            ? "One finger: look around     Two fingers: walk\n"
              + "Buttons below: start the stream, server address, skybox, cache"
            : "Left thumbstick: move     Right thumbstick: turn\n"
              + "Move your head or body: view the performers from another angle\n"
              + "Right trigger: select questionnaire answers";

        string IdlePrompt => Flatscreen
            ? "Tap START STREAM below"
            : "Press A to start stream\nX: edit server address";

        string CompletionInstruction => Flatscreen
            ? "You can put the device down."
            : "Please remove the headset and return it to the experimenter.";

        void UpdateFlatscreenControls(bool idle)
        {
            // Look and locomotion must not run while a UI surface owns the
            // pointer, or dragging across the questionnaire would also spin the
            // camera behind the panel.
            if (flatInput != null) flatInput.Suspended = questionnaireActive;
            if (flatControls == null) return;
            var canStopHold = running && IsNevoHold && visualBaselineMediaCancellation != null;
            flatControls.SetVisible(idle && !running && IdleActionsAllowed,
                canStopHold && IdleActionsAllowed);
            flatControls.SetStartInteractable(!running && viewpointInitialized
                                              && keyboard == null && clientConfig.studyReady);
        }

        void Update()
        {
            logRelay?.Tick();
            if (running) SampleMemory();
            if (running && !closingWindow && PastSessionDeadline) _ = EndSessionWindow();
            PollInput();
            ApplyOfflineTrajectory();
            if (!questionnaireActive) SampleViewport();
            if (!clientConfig.IsBaseline) MaintainGeometryCache();
            MaintainIdleLaunchProfile();
            if (Time.unscaledTime >= nextIpRefresh) RefreshQuestIp();
            if (statusText != null)
            {
                // Once playback starts, culling all performers must leave an
                // empty stage. It must not resurrect the startup panel and
                // contaminate the clip being rated.
                var showHud = closingWindow || (streaming ? Time.unscaledTime < skyboxNoticeUntil
                                        : !(running && clientConfig.IsOfflineVisualBaseline));
                hudRoot.gameObject.SetActive(showHud && !questionnaireActive);
                UpdateFlatscreenControls(showHud);
                if (questionnaireActive)
                    return;
                if (experimentComplete)
                {
                    var completeTitleSize = Mathf.RoundToInt(52f * HudUiScale);
                    var completeSubtitleSize = Mathf.RoundToInt(24f * HudUiScale);
                    var completeHeadingSize = Mathf.RoundToInt(40f * HudUiScale);
                    var completeBodySize = Mathf.RoundToInt(30f * HudUiScale);
                    statusText.text = $"<size={completeTitleSize}><b>4D VIDEO STREAMING</b></size>\n"
                                      + $"<size={completeSubtitleSize}><color=#8FB9F2>{HudSubtitle}</color></size>\n\n"
                                      + $"<size={completeHeadingSize}><color=#75E6A4><b>EXPERIMENT COMPLETE</b></color></size>\n\n"
                                      + $"<size={completeBodySize}>All {clientConfig.studyTotalTrials} sessions and questionnaires are finished.\n"
                                      + "Thank you for participating.\n\n"
                                      + $"{CompletionInstruction}</size>";
                    hudRoot.localPosition = HudPlacement;
                    return;
                }
                // Cache verification/warm-up remains active and is reported to
                // Node, but it is operator telemetry rather than participant UI.
                var line = closingWindow ? "Session ended. Saving metrics..."
                    : !running && clientConfig.IsOfflineVisualBaseline && visualPlaybackError != null
                    ? $"{visualPlaybackError}\n{(Flatscreen ? "Tap START STREAM to retry" : "Press A to retry")}"
                    : !running && viewpointInitialized && keyboard == null
                    ? clientConfig.studyReady ? IdlePrompt
                        : "Server is preparing the next stream..."
                    : status;
                var serverIp = ServerHost(clientConfig.serverUrl);
                var sceneName = string.IsNullOrWhiteSpace(clientConfig.scene)
                    ? "Default" : clientConfig.scene;
                var methodName = string.IsNullOrWhiteSpace(clientConfig.studyMethod)
                    ? "-" : clientConfig.studyMethod;
                var methodDisplay = methodName.StartsWith("Method ",
                    StringComparison.OrdinalIgnoreCase) ? methodName : $"Method {methodName}";
                var sceneDisplay = sceneName.StartsWith("Scene ",
                    StringComparison.OrdinalIgnoreCase) ? sceneName : $"Scene {sceneName}";
                var titleSize = Mathf.RoundToInt(52f * HudUiScale);
                var subtitleSize = Mathf.RoundToInt(24f * HudUiScale);
                var infoSize = Mathf.RoundToInt(34f * HudUiScale);
                var guideTitleSize = Mathf.RoundToInt(27f * HudUiScale);
                var guideSize = Mathf.RoundToInt(29f * HudUiScale);
                var actionSize = Mathf.RoundToInt(34f * HudUiScale);
                statusText.text = $"<size={titleSize}><b>4D VIDEO STREAMING</b></size>\n"
                                  + $"<size={subtitleSize}><color=#8FB9F2>{HudSubtitle}</color></size>\n\n"
                                  + $"<size={infoSize}><b>{DeviceIpLabel}</b>  {questIp}     "
                                  + $"<b>Server IP</b>  {serverIp}\n"
                                  + $"<b>{methodDisplay}</b>     <b>{sceneDisplay}</b></size>\n\n"
                                  + $"<size={guideTitleSize}><color=#6EC8FF><b>QUICK CONTROLS</b></color></size>\n"
                                  + $"<size={guideSize}>{QuickControls}</size>\n\n"
                                  + $"<size={actionSize}><color=#FFD06A><b>{line}</b></color></size>";
                hudRoot.localPosition = HudPlacement;
            }
            if (closingWindow) return;
            if (clientConfig.IsOfflineVisualBaseline)
            {
                if (running && streaming && !IsNevoHold) TickVega(Time.unscaledDeltaTime);
                return;
            }
            if (clientConfig.IsTcpBaseline)
            {
                if (running && streaming) TickBaseline(Time.unscaledDeltaTime);
                return;
            }
            if (!running || !streaming || streamConfig == null) return;
            var elapsed = Time.unscaledDeltaTime;
            ApplyScheduledBandwidthPolicy(CurrentPresentationSegment());
            playbackAccumulator += elapsed;
            const float playbackTick = 0.1f;
            while (playbackAccumulator >= playbackTick)
            {
                playbackAccumulator -= playbackTick;
                TickBuffers(playbackTick);
                if (abr?.Buffers.PlaybackStarted == true)
                    playbackTime += playbackTick;
            }
            if (abr?.Buffers.PlaybackStarted != true) return;
            ApplyScheduledBandwidthPolicy(CurrentPresentationSegment());
            if (meshPlaybackStartedMs < 0)
            {
                meshPlaybackStartedMs = MarkPlaybackStart();
                Debug.Log($"Quest Mesh fixed presentation window started: "
                          + $"slots={streamConfig.TotalSegments * streamConfig.FramesPerSegment} "
                          + $"fps={streamConfig.FramesPerSegment / streamConfig.SegmentDuration:F2}");
            }
            var targetSlots = (long)streamConfig.TotalSegments * streamConfig.FramesPerSegment;
            if (meshPresentationSlots >= targetSlots)
            {
                if (meshPlaybackEndedMs < 0) meshPlaybackEndedMs = ElapsedMs();
                meshPlaybackComplete?.TrySetResult(true);
                return;
            }
            if (sessionWindow == null) sourceAccumulator += elapsed;
            var frameInterval = streamConfig.SegmentDuration / streamConfig.FramesPerSegment;
            var due = sessionWindow != null ? sessionWindow.DueForCallback(ElapsedMs(), WindowQuality) : (int)(sourceAccumulator / frameInterval);
            if (due > 0)
            {
                if (sessionWindow != null) meshPresentationSlots = meshPresentationQuality.PresentedFrames;
                due = (int)Math.Min(due, targetSlots - meshPresentationSlots);
                if (sessionWindow == null) sourceAccumulator -= due * frameInterval;
                sourceFrame = (int)((meshPresentationSlots + due - 1) % streamConfig.FramesPerSegment);
                PresentFrame(due - 1);
                sourceFrame = (sourceFrame + 1) % streamConfig.FramesPerSegment;
                meshPresentationSlots += due;
                if (meshPresentationSlots >= targetSlots)
                {
                    if (meshPlaybackEndedMs < 0) meshPlaybackEndedMs = ElapsedMs();
                    meshPlaybackComplete?.TrySetResult(true);
                }
            }
        }

        static string ServerHost(string serverUrl)
        {
            return Uri.TryCreate(serverUrl, UriKind.Absolute, out var endpoint)
                ? $"{endpoint.Host}:{endpoint.Port}" : serverUrl;
        }

        void MaintainIdleLaunchProfile()
        {
            if (experimentComplete || closingWindow || running || questionnaireActive || !viewpointInitialized
                || launchProfileRefreshBusy
                || Time.unscaledTime < nextLaunchProfileRefresh) return;
            nextLaunchProfileRefresh = Time.unscaledTime + 0.75f;
            launchProfileRefreshBusy = true;
            _ = RefreshIdleLaunchProfile();
        }

        async Task RefreshIdleLaunchProfile()
        {
            try
            {
                var profile = await api.GetQuestLaunchProfile(CancellationToken.None);
                clientConfig.scene = (profile.scene ?? "").Trim();
                clientConfig.sceneObjects = profile.sceneObjects ?? Array.Empty<string>();
                clientConfig.skybox = (profile.skybox ?? "").Trim();
                clientConfig.studyTrial = (profile.studyTrial ?? "").Trim();
                clientConfig.studyMethod = (profile.studyMethod ?? "").Trim();
                clientConfig.participantId = (profile.participantId ?? "").Trim();
                clientConfig.studyTrialIndex = Math.Max(0, profile.studyTrialIndex);
                clientConfig.studyTotalTrials = Math.Max(0, profile.studyTotalTrials);
                clientConfig.studyProtocolVersion = (profile.studyProtocolVersion ?? "").Trim();
                clientConfig.plannedDurationSeconds = Math.Max(0, profile.plannedDurationSeconds);
                clientConfig.offlineBenchmarkMode = profile.offlineBenchmarkMode;
                clientConfig.offlineTrajectoryBroadcastId =
                    (profile.offlineTrajectoryBroadcastId ?? "").Trim();
                clientConfig.studyReady = MayStartStudyTrial(
                    profile.studyReady, clientConfig.studyTrial);
                var key = clientConfig.scene + "\n" + clientConfig.skybox + "\n"
                          + string.Join("\n", clientConfig.sceneObjects);
                if (key != idlePresentationKey)
                {
                    idlePresentationKey = key;
                    startupEnvironment?.SelectSkybox(clientConfig.skybox);
                    startupEnvironment?.ShowPreviews(clientConfig.sceneObjects, clientConfig.scene);
                }
            }
            catch (Exception error)
            {
                clientConfig.studyReady = false;
                Debug.LogWarning($"Quest idle launch-profile refresh: {error.Message}");
            }
            finally { launchProfileRefreshBusy = false; }
        }

        bool MayStartStudyTrial(bool serverReady, string trial) =>
            serverReady && (string.IsNullOrWhiteSpace(trial)
                            || trial != completedStudyTrial);

        void CompleteStudyTrial()
        {
            if (!string.IsNullOrWhiteSpace(clientConfig.studyTrial))
                completedStudyTrial = clientConfig.studyTrial;
            experimentComplete = IsFinalStudyTrial(
                clientConfig.studyTrialIndex, clientConfig.studyTotalTrials);
            clientConfig.studyReady = false;
        }

        public static bool IsFinalStudyTrial(int trialIndex, int totalTrials) =>
            totalTrials > 0 && trialIndex >= totalTrials;

        void BeginQuestionnaire()
        {
            if (questionnaireActive) return;
            if (clientConfig.offlineBenchmarkMode)
            {
                if (!string.IsNullOrWhiteSpace(clientConfig.studyTrial)
                    && completedStudyTrial == clientConfig.studyTrial) return;
                CompleteStudyTrial();
                status = "Offline benchmark trial saved.\nWaiting for the next method...";
                Debug.Log("Quest offline benchmark: questionnaire skipped by protocol");
                return;
            }
            questionnaireActive = true;
            clientConfig.studyReady = false;
            questionnairePanel.Show(clientConfig.studyMethod, clientConfig.scene,
                (ratings, artifacts, timing) =>
                    _ = SubmitQuestionnaire(ratings, artifacts, timing));
        }

        async Task SubmitQuestionnaire(int[] ratings, string[] artifacts,
            QuestQuestionnairePanel.ResponseTiming timing)
        {
            questionnairePanel.SetSubmitting();
            var payload = new JObject
            {
                ["broadcastId"] = broadcastId,
                ["participantId"] = clientConfig.participantId,
                ["trialIndex"] = clientConfig.studyTrialIndex,
                ["totalTrials"] = clientConfig.studyTotalTrials,
                ["studyTrial"] = clientConfig.studyTrial,
                ["method"] = clientConfig.studyMethod,
                ["scene"] = clientConfig.scene,
                ["ratings"] = new JObject
                {
                    ["visualQuality"] = ratings[0],
                    ["geometryDepthFidelity"] = ratings[1],
                    ["temporalSmoothness"] = ratings[2],
                    ["overallQualityOfExperience"] = ratings[3],
                },
                ["artifacts"] = JArray.FromObject(artifacts),
                ["artifactSelectionLimit"] =
                    QuestQuestionnairePanel.MaximumArtifactSelections,
                ["responseTiming"] = JObject.FromObject(timing),
                ["clientSubmittedAt"] = DateTime.UtcNow.ToString("O"),
            };
            try
            {
                var directory = Path.Combine(Application.persistentDataPath, "questionnaires");
                Directory.CreateDirectory(directory);
                File.WriteAllText(Path.Combine(directory, $"{broadcastId}.json"),
                    payload.ToString(Formatting.Indented));
                await api.PostJson("/api/questionnaire", payload, CancellationToken.None);
                questionnaireActive = false;
                questionnairePanel.Hide();
                CompleteStudyTrial();
                status = "Questionnaire saved.\nWaiting for the next session...";
            }
            catch (Exception error)
            {
                questionnairePanel.SetError(error.Message);
                Debug.LogWarning($"Questionnaire upload failed: {error.Message}");
            }
        }

        // Kept as a method rather than doing buffer work from the renderer: the
        // controller owns playback time and the ABR owns object-buffer state.
        MckpAbr abr;
        void TickBuffers(float elapsed) => abr?.Buffers.Tick(elapsed);

        // Sample at a fixed cadence so render-load and download hitches do not
        // change the effective regression window. Missed samples are skipped,
        // not replayed with near-identical timestamps.
        void SampleViewport()
        {
            if (!viewpointInitialized || viewpointPredictor == null) return;
            var now = Time.unscaledTimeAsDouble;
            if (now < nextViewportSampleTime) return;
            nextViewportSampleTime = Math.Max(now, nextViewportSampleTime)
                                     + viewportSampleInterval;
            var actual = Pose6Dof.FromTransform(
                xrCamera.transform.position, xrCamera.transform.rotation);
            viewpointPredictor.Add(now, actual);
            PlaybackPosition(out var playbackSeconds, out var presentationSlot);
            if (sessionCameraSamples != null && !closingWindow && playbackSeconds > 0
                && playbackSeconds < clientConfig.plannedDurationSeconds)
                RecordWindowCamera(playbackSeconds);
            // The look-around phase before A is the only time this user's motion
            // can be observed without a run depending on the answer, so it is
            // where the predictor's window and damping get fitted. Sampling here
            // already ran pre-stream; this just keeps the history that the
            // rolling predictor window throws away.
            if (!streaming) viewpointTuner.Add(now, actual);
            if (clientConfig.fastSwitchingEnabled)
                RefreshOrbitWarmRecoveries(now);
            if (viewportTrace == null) return;
            var hasPrediction = viewpointPredictor.TryPredict(
                clientConfig.viewportPredictionWindowSec, out var predicted);
            viewportTrace.Record(now, actual, hasPrediction, predicted,
                startupEnvironment?.SelectedSkyboxName ?? "", streaming || (sessionWindow != null && !closingWindow),
                broadcastId ?? "", playbackSeconds, presentationSlot);
            QueueViewportTraceUpload();
        }

        void PlaybackPosition(out double seconds, out long slot)
        {
            seconds = -1;
            slot = -1;
            if (sessionWindow != null)
            {
                seconds = sessionWindow.SecondsAt(ElapsedMs());
                slot = Math.Min(sessionWindow.TargetSlots - 1, (long)(seconds * sessionWindow.Fps));
                return;
            }
            if (!streaming) return;
            if (clientConfig.IsOfflineVisualBaseline && vegaPlaybackStartedMs >= 0)
            {
                seconds = Math.Max(0, (ElapsedMs() - vegaPlaybackStartedMs) / 1000.0);
                slot = Math.Max(0, vegaPresentedSlots - 1);
            }
            else if (clientConfig.IsTcpBaseline && baselinePlaybackStartedMs >= 0)
            {
                seconds = Math.Max(0, (ElapsedMs() - baselinePlaybackStartedMs) / 1000.0);
                slot = Math.Max(0, baselineFreezes.PresentedFrames - 1);
            }
            else if (!clientConfig.IsBaseline && meshPlaybackStartedMs >= 0)
            {
                seconds = Math.Max(0, (ElapsedMs() - meshPlaybackStartedMs) / 1000.0);
                slot = Math.Max(0, meshPresentationSlots - 1);
            }
        }

        void ApplyOfflineTrajectory()
        {
            if (offlineTrajectory == null || xrCamera == null || locomotion == null)
                return;
            PlaybackPosition(out var seconds, out _);
            // Replay uses the same measurement clock as frame telemetry.
            var target = offlineTrajectory.Sample(Math.Max(0, seconds));
            var rig = locomotion.transform;
            var localPosition = rig.InverseTransformPoint(xrCamera.transform.position);
            var localRotation = Quaternion.Inverse(rig.rotation) * xrCamera.transform.rotation;
            var rigRotation = target.Rotation * Quaternion.Inverse(localRotation);
            var rigPosition = target.Position - rigRotation * localPosition;
            rig.SetPositionAndRotation(rigPosition, rigRotation);
        }

        void OpenViewportTrace()
        {
            if (!clientConfig.viewportTraceEnabled || !viewpointInitialized
                || viewportTrace != null) return;
            try
            {
                viewportTrace = new ViewportTraceLogger(
                    Time.unscaledTimeAsDouble,
                    clientConfig.viewportPredictionWindowSec,
                    viewpointPredictor.HistoryWindowSeconds,
                    clientConfig.viewportSampleRateHz,
                    clientConfig.runLabel);
            }
            catch (Exception error)
            {
                // Trace collection is diagnostic and must never stop a run.
                Debug.LogWarning($"viewport trace disabled: {error.Message}");
                viewportTrace = null;
            }
        }

        void QueueViewportTraceUpload(bool force = false)
        {
            if (viewportTrace == null || string.IsNullOrEmpty(broadcastId)) return;
            if (!force && viewportTrace.PendingUploadRows < ViewportUploadBatchRows) return;
            var rows = viewportTrace.TakeUploadRows(force ? 1000 : ViewportUploadBatchRows);
            if (rows.Length == 0) return;
            var traceBroadcastId = broadcastId;
            var token = cancellation?.Token ?? CancellationToken.None;
            uploadChain = uploadChain.ContinueWith(async _ =>
            {
                try
                {
                    await api.PostJson("/api/viewport-trace", new
                    {
                        broadcastId = traceBroadcastId,
                        header = ViewportTraceLogger.CsvHeader,
                        rows,
                    }, token);
                }
                catch (OperationCanceledException) { }
                catch (Exception error)
                {
                    Debug.LogWarning($"viewport trace upload: {error.Message}");
                }
            }, CancellationToken.None, TaskContinuationOptions.None, mainThread).Unwrap();
        }

        /// <summary>
        /// Fits the predictor to the pose history gathered while the user looked
        /// around, then freezes it for the run.
        ///
        /// Holding the latest pose is the fallback, not full extrapolation: on
        /// four measured Quest runs undamped prediction was worse than holding at
        /// every horizon (yaw MAE 5.20 vs 4.13 deg at a 0.5 s lead), so a run
        /// with no usable look-around history should not pay that cost. See
        /// ViewportPredictor.Damping for the measurements.
        /// </summary>
        void TuneViewpointPredictor()
        {
            if (viewpointPredictor == null) return;
            if (!clientConfig.viewportPredictionEnabled)
            {
                viewpointTuningSummary = "disabled";
                return;
            }
            var lead = clientConfig.viewportPredictionWindowSec;
            if (viewpointTuner != null
                && viewpointTuner.TrySelect(lead, out var tuned))
            {
                viewpointPredictor.Configure(tuned.WindowSeconds, tuned.Damping);
                viewpointTuningSummary = tuned.ToString();
                Debug.Log($"Quest viewpoint predictor tuned for a {lead:F2}s "
                          + $"horizon: {tuned}");
                return;
            }
            // Hold: the look-around was too short or too still to justify
            // extrapolating this user's motion.
            viewpointPredictor.Configure(clientConfig.viewportHistoryWindowSec, 0f);
            var samples = viewpointTuner?.SampleCount ?? 0;
            viewpointTuningSummary = $"holding (only {samples} look-around samples)";
            Debug.LogWarning($"Quest viewpoint predictor not tuned ({samples} "
                             + "look-around samples); holding the latest pose, "
                             + "which measured better than undamped prediction");
        }

        Pose6Dof OrbitSelectionPose()
        {
            var actual = Pose6Dof.FromTransform(
                xrCamera.transform.position, xrCamera.transform.rotation);
            if (clientConfig.viewportPredictionEnabled && viewpointPredictor != null
                && viewpointPredictor.TryPredict(
                    clientConfig.viewportPredictionWindowSec, out var predicted))
                return predicted;
            return actual;
        }

        // Only ORBIT ladder requests consume the prediction. Render telemetry
        // and TCP-baseline feedback deliberately retain the actual live pose.
        JObject OrbitViewpointJson(Pose6Dof? selectedPose = null)
        {
            if (!clientConfig.viewportPredictionEnabled)
                return viewpoint.CurrentJson();
            var pose = selectedPose ?? OrbitSelectionPose();
            return viewpoint.JsonForPose(pose.Position, pose.Rotation);
        }

        IReadOnlyDictionary<string, ViewPriority> OrbitViewPriorities(
            StreamManifest value, Pose6Dof predictedPose)
        {
            if (!clientConfig.orbitViewCullingEnabled || value == null
                || startupEnvironment == null) return null;
            var result = new Dictionary<string, ViewPriority>();
            var livePose = Pose6Dof.FromTransform(
                xrCamera.transform.position, xrCamera.transform.rotation);
            foreach (var name in value.Objects.Keys)
            {
                if (!volumetric.TryGetObjectBounds(name, out var bounds)
                    && !startupEnvironment.TryGetObjectBounds(name, out bounds))
                    continue;
                OrbitViewCulling.WorldSphere(volumetric.SceneRoot, bounds,
                    out var center, out var radius);
                var live = OrbitViewCulling.Classify(
                    livePose, center, radius, xrCamera.fieldOfView, xrCamera.aspect,
                    clientConfig.orbitCullMaxDistanceMetres,
                    clientConfig.orbitCullFovMarginDegrees);
                var predicted = OrbitViewCulling.Classify(
                    predictedPose, center, radius, xrCamera.fieldOfView, xrCamera.aspect,
                    clientConfig.orbitCullMaxDistanceMetres,
                    clientConfig.orbitCullFovMarginDegrees);
                result[name] = OrbitViewCulling.Conservative(live, predicted);
            }
            return result;
        }

        void RefreshOrbitWarmRecoveries(double now)
        {
            if (!streaming || clientConfig.IsBaseline
                || abr?.Buffers.PlaybackStarted != true || manifest == null
                || !clientConfig.orbitViewCullingEnabled) return;
            var priorities = OrbitViewPriorities(manifest, OrbitSelectionPose());
            if (priorities == null) return;
            MeshPresentationPosition(out var logicalSegment, out _);
            foreach (var pair in abr.Buffers.Buffers)
            {
                var buffer = pair.Value;
                if (!buffer.IsViewPolicyFrozen
                    || !priorities.TryGetValue(pair.Key, out var view)) continue;
                if (view.Culled)
                {
                    if (buffer.RecoveryPending)
                        buffer.Freeze(buffer.PolicyFreezeReason);
                    continue;
                }
                if (volumetric.HasActiveClip(pair.Key, logicalSegment))
                {
                    var activeRecoveryToken = buffer.RecoveryPending
                        ? buffer.CurrentRecoveryToken : buffer.BeginViewRecovery();
                    MeshPresentationPosition(out _, out var frame);
                    var interval = streamConfig.SegmentDuration
                                   / streamConfig.FramesPerSegment;
                    var playable = Math.Max(interval,
                        (streamConfig.FramesPerSegment - frame) * interval);
                    if (buffer.CompleteViewRecovery(activeRecoveryToken, playable))
                        Debug.Log($"Quest resumed active {pair.Key} at segment "
                                  + $"{logicalSegment} frame {frame}, "
                                  + $"buffer={playable:F2}s");
                    continue;
                }
                if (warmRecoveriesInFlight.Contains(pair.Key)
                    || warmRecoveryRetryAfter.GetValueOrDefault(pair.Key) > now
                    || !volumetric.HasStagedClip(pair.Key, logicalSegment)) continue;
                var token = buffer.RecoveryPending
                    ? buffer.CurrentRecoveryToken : buffer.BeginViewRecovery();
                if (token >= 0)
                {
                    warmRecoveriesInFlight.Add(pair.Key);
                    _ = RecoverWarmObject(pair.Key, logicalSegment, token);
                }
            }
        }

        async Task RecoverWarmObject(string objectName, int logicalSegment, int token)
        {
            var buffer = abr.Buffers.Get(objectName);
            var completed = false;
            try
            {
                MeshPresentationPosition(out _, out var frame);
                if (!await volumetric.PrimeRecoveredFrameAsync(
                        objectName, logicalSegment, frame)) return;
                MeshPresentationPosition(out var currentPresentationSegment, out frame);
                if (!buffer.IsRecoveryCurrent(token)
                    || logicalSegment != currentPresentationSegment
                    || !await volumetric.PrimeRecoveredFrameAsync(
                        objectName, logicalSegment, frame)
                    || !buffer.IsRecoveryCurrent(token)
                    || !volumetric.ActivateRecoveredFrame(
                        objectName, logicalSegment, frame)) return;
                var interval = streamConfig.SegmentDuration
                               / streamConfig.FramesPerSegment;
                var playable = Math.Max(interval,
                    (streamConfig.FramesPerSegment - frame) * interval);
                completed = buffer.CompleteViewRecovery(token, playable);
                if (completed)
                    Debug.Log($"Quest warm-resumed {objectName} at segment "
                              + $"{logicalSegment} frame {frame}, buffer={playable:F2}s");
            }
            catch (Exception error)
            {
                Debug.LogWarning($"Quest warm recovery {objectName}: {error.Message}");
            }
            finally
            {
                warmRecoveriesInFlight.Remove(objectName);
                if (!completed)
                {
                    buffer.CancelViewRecovery(token);
                    warmRecoveryRetryAfter[objectName] = Time.unscaledTimeAsDouble + 0.1;
                }
            }
        }

        void PollInput()
        {
            // The Input System path is the primary Quest/OpenXR path. Keep the
            // XR.CommonUsages checks as a fallback for older OpenXR runtimes.
            var aPressed = startAction?.WasPressedThisFrame() == true;
            var xPressed = editUrlAction?.WasPressedThisFrame() == true;
            var yPressed = cycleSkyboxAction?.WasPressedThisFrame() == true;
            var bPressed = warmupAction?.WasPressedThisFrame() == true;
            var right = InputDevices.GetDeviceAtXRNode(XRNode.RightHand);
            var left = InputDevices.GetDeviceAtXRNode(XRNode.LeftHand);
            right.TryGetFeatureValue(UnityEngine.XR.CommonUsages.primaryButton, out var a);
            right.TryGetFeatureValue(UnityEngine.XR.CommonUsages.secondaryButton, out var b);
            left.TryGetFeatureValue(UnityEngine.XR.CommonUsages.primaryButton, out var x);
            left.TryGetFeatureValue(UnityEngine.XR.CommonUsages.secondaryButton, out var y);
            aPressed |= a && !previousA;
            xPressed |= x && !previousX;
            yPressed |= y && !previousY;
            bPressed |= b && !previousB;
            previousA = a;
            previousX = x;
            previousY = y;
            previousB = b;
            if (questionnaireActive || closingWindow)
                return;
            if (experimentComplete)
                return;
            if (bPressed) TriggerSecondaryAction();
            if (yPressed) TriggerCycleSkybox();
            if (aPressed) TriggerStart();
            if (xPressed) TriggerEditUrl();
            PollServerUrlKeyboard();
        }

        // The four idle actions live in one place each because both the Quest
        // controller buttons and the flat-screen control bar invoke them, and a
        // phone reaching a different notion of "start" than A does would be an
        // experiment-level difference rather than a UI one.
        bool IdleActionsAllowed => !questionnaireActive && !closingWindow && !experimentComplete;

        void TriggerSecondaryAction()
        {
            if (!IdleActionsAllowed) return;
            if (running && IsNevoHold) visualBaselineMediaCancellation?.Cancel();
            else if (!running) ToggleWarmup();
        }

        void TriggerCycleSkybox()
        {
            if (!IdleActionsAllowed || startupEnvironment == null
                || !string.IsNullOrWhiteSpace(clientConfig.skybox)) return;
            var selected = startupEnvironment.CycleSkybox();
            skyboxNoticeUntil = Time.unscaledTime + 2.5f;
            Debug.Log($"Quest skybox selection: {selected}");
        }

        void TriggerStart()
        {
            if (!IdleActionsAllowed || running || !clientConfig.studyReady) return;
            runSetup = StartRun();
        }

        void TriggerEditUrl()
        {
            if (!IdleActionsAllowed || running || keyboard != null) return;
            if (!TouchScreenKeyboard.isSupported)
            {
                status = "The system keyboard is unavailable.";
                return;
            }
            status = "Opening the system keyboard...";
            keyboard = TouchScreenKeyboard.Open(clientConfig.serverUrl,
                TouchScreenKeyboardType.URL, false, false, false, false);
        }

        void PollServerUrlKeyboard()
        {
            if (keyboard == null) return;
            if (keyboard.status == TouchScreenKeyboard.Status.Done)
            {
                var value = keyboard.text.Trim().TrimEnd('/');
                if (!value.Contains("://")) value = "http://" + value;
                if (Uri.TryCreate(value, UriKind.Absolute, out var uri)
                    && (uri.Scheme == Uri.UriSchemeHttp || uri.Scheme == Uri.UriSchemeHttps)
                    && !string.IsNullOrWhiteSpace(uri.Host))
                {
                    clientConfig.SaveServerUrl(value);
                    api = new QuestApiClient(clientConfig.serverUrl);
                    status = Flatscreen
                        ? "URL saved. Tap START STREAM to connect."
                        : "URL saved. Press A to connect.";
                }
                else status = Flatscreen
                    ? "Invalid URL. Tap SERVER URL and use http://host:port"
                    : "Invalid URL. Press X and use http://host:port";
                keyboard = null;
            }
            else if (keyboard.status == TouchScreenKeyboard.Status.Canceled
                     || keyboard.status == TouchScreenKeyboard.Status.LostFocus)
            {
                keyboard = null;
                status = Flatscreen
                    ? "URL edit canceled. Tap SERVER URL to try again."
                    : "URL edit canceled. Press X to try again.";
            }
        }

        void ToggleWarmup()
        {
            if (warmupProgress?.Running == true)
            {
                warmupCancellation?.Cancel();
                status = "Stopping geometry warm-up...";
                return;
            }
            // Warming ~38 GB into app-scoped storage is wasted work: Android
            // erases it on uninstall. Ask for All-files access first so the
            // cache lands somewhere permanent.
            if (!AndroidStorageAccess.HasAllFilesAccess())
            {
                status = "Grant All-files access so the cache survives reinstalls.\n"
                         + "The cache is picked up automatically once you return.";
                Debug.LogWarning("Quest geometry warm-up: no All-files access; the cache would "
                                 + "be erased on uninstall. " + AndroidStorageAccess.AdbGrantCommand);
                if (RequestAllFilesAccessOnce()) return;
                status = "All-files access unavailable. Warming to app storage,\n"
                         + "which is erased on uninstall.";
            }
            StartWarmup();
        }

        void StartWarmup()
        {
            warmupCancellation?.Dispose();
            warmupCancellation = new CancellationTokenSource();
            warmupProgress = new GeometryWarmupProgress();
            warmup ??= new GeometryWarmup(api, clientConfig, volumetric);
            _ = warmup.Run(warmupProgress, warmupCancellation.Token);
        }

        bool RequestAllFilesAccessOnce()
        {
            if (requestedAllFilesAccess) return false;
            requestedAllFilesAccess = true;
            return AndroidStorageAccess.RequestAllFilesAccess();
        }

        /// <summary>
        /// Brings the geometry cache up without the press-B / quit / press-B
        /// dance. All-files access is granted from a system settings screen while
        /// the app is running, and the cache root is chosen once at startup, so
        /// the pre-warmed shared cache used to be invisible until a relaunch.
        /// This asks for access once, notices when it is granted, rebinds the
        /// cache in place, and then verifies it.
        /// </summary>
        void MaintainGeometryCache()
        {
            // Nothing to resolve until Initialize has built the caches; acting
            // earlier would spend the single rebind attempt on a null cache.
            if (running || volumetric == null || clientConfig == null) return;
            if (!volumetric.GeometryCacheReady) return;
            if (Time.unscaledTime < nextStorageCheck) return;
            nextStorageCheck = Time.unscaledTime + 2f;
            if (!volumetric.GeometryCacheOnSharedStorage)
            {
                if (!AndroidStorageAccess.HasAllFilesAccess())
                {
                    if (RequestAllFilesAccessOnce())
                        status = "Grant All-files access to reuse the warmed geometry cache.\n"
                                 + "It is picked up automatically once you return.";
                    return;
                }
                // Exactly one attempt once access exists: rebinding rescans the
                // whole cache tree, which is far too expensive to retry on a
                // timer when the root is never going to move.
                if (attemptedCacheRebind) return;
                attemptedCacheRebind = true;
                if (!volumetric.RebindGeometryCache()) return;
            }
            if (autoWarmupStarted || warmupProgress?.Running == true) return;
            autoWarmupStarted = true;
            // Only the cheap path runs unattended. Verifying entries that already
            // exist costs about a second; decoding a cold cache is ~20 minutes and
            // stays on the B button so it is never started by surprise.
            var snapshot = volumetric.GeometryCacheStatus();
            if (snapshot.EntryCount <= 0)
            {
                status = Flatscreen ? "Geometry cache is empty. Tap WARM CACHE to fill it."
                    : "Geometry cache is empty.\nPress B to warm it (this takes a while).";
                Debug.Log("Quest geometry cache is empty; skipping the automatic warm-up "
                          + "because a cold warm-up is long enough to want a deliberate start.");
                return;
            }
            Debug.Log($"Quest starting the automatic geometry warm-up: {snapshot.Summary}");
            StartWarmup();
        }

        BaselineFreezeCounter WindowQuality => clientConfig.IsOfflineVisualBaseline
            ? visualBaselineFreezes : clientConfig.IsTcpBaseline ? baselineFreezes : meshPresentationQuality;

        void BroadcastAccepted()
        {
            logRelay.BroadcastId = broadcastId;
            if (!benchmarkRequested && clientConfig.sessionWindowFps > 0
                && clientConfig.plannedDurationSeconds > 0)
            {
                sessionWindow = new SessionWindow(ElapsedMs(), clientConfig.plannedDurationSeconds,
                    clientConfig.sessionWindowFps);
                if (offlineTrajectory == null)
                {
                    sessionCameraSamples = new JArray();
                    RecordWindowCamera(0);
                }
            }
        }

        double MarkPlaybackStart()
        {
            var started = ElapsedMs();
            if (sessionWindow == null && clientConfig.offlineBenchmarkMode && offlineTrajectory == null
                && string.IsNullOrWhiteSpace(clientConfig.studyTrial) && clientConfig.plannedDurationSeconds > 0)
            {
                sessionCameraSamples = new JArray();
                RecordWindowCamera(0);
            }
            return started;
        }

        void RecordWindowCamera(double seconds)
        {
            if (sessionCameraSamples == null) return;
            var row = (JArray)viewpoint.CurrentJson()["extrinsic"];
            row.AddFirst(seconds);
            sessionCameraSamples.Add(row);
        }

        void ObserveFirstWindowFrame(bool advanced)
        {
            if (advanced && sessionWindow != null && !firstWindowFrameMs.HasValue)
                firstWindowFrameMs = ElapsedMs() - sessionWindow.StartMs;
        }

        async Task EndSessionWindow()
        {
            windowStopObservedMs = ElapsedMs();
            closingWindow = true;
            streaming = false;
            status = "Session ended. Saving metrics...";
            try
            {
                sessionMedia.Cancel();
                QueueViewportTraceUpload(force: true);
                await runSetup;
                if (windowMeshRequests != null) await windowMeshRequests;
                await uploadChain;
                if (cancellation.IsCancellationRequested) return;
                sessionWindow.Close(WindowQuality);
                if (clientConfig.IsOfflineVisualBaseline)
                {
                    vegaPresentedSlots = visualBaselineFreezes.PresentedFrames;
                    visualBaselineTargetFrames = sessionWindow.TargetSlots;
                    await FinishVega();
                }
                else if (clientConfig.IsTcpBaseline)
                {
                    baselineTargetPresentationFrames = sessionWindow.TargetSlots;
                    await FinishBaseline("session deadline reached");
                }
                else
                {
                    while (activeSegmentTasks > 0) await Task.Delay(25, cancellation.Token);
                    await Finish(cancellation.Token);
                }
            }
            catch (Exception error)
            {
                Debug.LogException(error);
                status = $"Session finalization failed: {error.Message}";
            }
            finally
            {
                running = streaming = closingWindow = false;
                sessionWindow = null;
                sessionCameraSamples = null;
                volumetric.ClearPresentedObjects();
                baselinePoints?.Clear();
                vegaRenderer?.Clear();
                nevoRenderer?.Clear();
            }
        }

        async Task RunWindowMesh(CancellationToken token)
        {
            try { await Task.WhenAll(SegmentLoop(token), BitrateReportLoop(token)); }
            catch (OperationCanceledException) when (token.IsCancellationRequested) { }
            catch (Exception error) { windowError = error.GetBaseException().Message; }
        }


        async Task StartMeshBroadcast(CancellationToken token)
        {
            broadcastId = await api.StartBroadcast(clientConfig.runLabel,
                token, pipeline: clientConfig.NormalizedPipeline, scene: clientConfig.scene,
                sceneObjects: clientConfig.sceneObjects, skybox: clientConfig.skybox,
                studyTrial: clientConfig.studyTrial,
                studyMethod: clientConfig.studyMethod,
                participantId: clientConfig.participantId,
                studyTrialIndex: clientConfig.studyTrialIndex,
                studyTotalTrials: clientConfig.studyTotalTrials,
                studyProtocolVersion: clientConfig.studyProtocolVersion,
                plannedDurationSeconds: clientConfig.plannedDurationSeconds,
                client: ClientStudyMetadata(),
                clientConfiguration: EffectiveClientConfiguration());
            BroadcastAccepted();
        }

        async Task StartRun()
        {
            running = true;
            // StartRun is reached from Update, so this is the Unity main thread.
            mainThread = TaskScheduler.FromCurrentSynchronizationContext();
            visualBaselineMediaCancellation?.Cancel();
            visualBaselineMediaCancellation?.Dispose();
            visualBaselineMediaCancellation = null;
            cancellation?.Cancel();
            cancellation?.Dispose();
            cancellation = new CancellationTokenSource();
            // Built once the stream config is known: the startup buffer depth is
            // expressed in segments and has to be converted with the server's
            // segment duration.
            abr = null;
            sessionMedia?.Dispose();
            sessionMedia = CancellationTokenSource.CreateLinkedTokenSource(cancellation.Token);
            var setupToken = sessionMedia.Token;
            windowMeshRequests = null;
            sessionCameraSamples = null;
            firstWindowFrameMs = null;
            windowError = null;
            startedAtMs = NowMs();
            peakUnityAllocatedBytes = 0;
            peakResidentTextureBytes = 0;
            lastSelectionBandwidthMbps = bandwidth.EstimatedMbps;
            currentSegment = sourceFrame = sequence = 0;
            warmRecoveryRetryAfter.Clear();
            warmRecoveriesInFlight.Clear();
            stagedManifestT = -1;
            inFlightNetworkSegments = activeSegmentTasks = 0;
            reservations = new List<TransferReservation>();
            playbackTime = 0;
            playbackAccumulator = sourceAccumulator = 0;
            segmentMetrics.Clear();
            bandwidthPolicyBySegment.Clear();
            presentationWeightsBySegment.Clear();
            lock (boundaryRecoveryGate) boundaryRecoveries.Clear();
            appliedBandwidthPolicySegment = -1;
            renderBatch.Clear();
            totalBitrateCounts.Clear();
            intervalBitrateCounts.Clear();
            manifest = null;
            previousManifest = null;
            baselineClient?.Dispose();
            baselineClient = null;
            vegaPlayer?.Dispose();
            vegaPlayer = null;
            nevoPlayer?.Dispose();
            nevoPlayer = null;
            vegaPendingSegment = null;
            nevoPendingSegment = null;
            visualBaselineFreezes.Reset();
            visualBaselineTargetFrames = 0;
            visualBaselineActiveSegment = -1;
            visualBaselineDownloadFailures = 0;
            visualSegmentFailures = 0;
            visualPlaybackError = null;
            visualBaselineSelection = Array.Empty<string>();
            visualBaselinePendingSelection = Array.Empty<string>();
            vegaPresentationAccumulator = 0;
            visualDisplayedSourceSlot = -1;
            visualSourceFramesDropped = 0;
            vegaDisplayedFrame = -1;
            vegaPresentedSlots = 0;
            vegaPresentationCallbacks = 0;
            vegaRenderScheduleDroppedFrames = 0;
            vegaEncodedBytesPresented = 0;
            vegaPlaybackStartedMs = -1;
            vegaPlaybackEndedMs = -1;
            vegaFinishRequested = false;
            vegaFrameMetrics.Clear();
            baselineHeader = null;
            baselinePresentationAccumulator = 0;
            baselineDisplayedFrame = -1;
            baselineAdvancedFrames = 0;
            baselinePresentationCallbacks = 0;
            baselineSourceFramesDropped = 0;
            baselineRenderScheduleDroppedFrames = 0;
            baselineTargetPresentationFrames = 0;
            baselineFirstFrameMs = -1;
            baselinePlaybackStartedMs = -1;
            baselinePlaybackEndedMs = -1;
            baselineInputEndLogged = false;
            baselineFinishRequested = false;
            baselineDisconnectReason = null;
            baselinePreviewsHidden = false;
            baselineFrameMetrics.Clear();
            baselineFreezes.Reset();
            meshPresentationQuality.Reset();
            baselineObjectAdvance.Reset();
            meshObjectAdvance.Reset();
            meshPresentationSlots = 0;
            meshRenderScheduleDroppedFrames = 0;
            meshPlaybackStartedMs = -1;
            meshPlaybackEndedMs = -1;
            meshPlaybackComplete = new TaskCompletionSource<bool>(
                TaskCreationOptions.RunContinuationsAsynchronously);
            mediaCancellation?.Dispose();
            mediaCancellation = null;
            applicationPauseCount = 0;
            offlineTrajectory = null;
            if (locomotion != null) locomotion.enabled = true;
            // Nothing retires the renderers when a run ends, so this run would
            // otherwise start with the previous one's last frame still standing
            // on the stage - through the connect, the startup buffer, and, when
            // the two runs use different pipelines, for the whole trial, since
            // neither renderer touches the other's objects. The user study runs
            // all conditions back to back in one headset session, so clear both
            // and restore the previews: every condition then starts from the
            // same stage the first one did.
            volumetric.ClearPresentedObjects();
            baselinePoints?.Clear();
            vegaRenderer?.Clear();
            nevoRenderer?.Clear();
            try
            {
                while (!viewpointInitialized)
                {
                    status = "Waiting for Quest head tracking...";
                    setupToken.ThrowIfCancellationRequested();
                    await Task.Yield();
                }
                status = "Loading required outdoor venue...";
                if (startupEnvironment != null)
                    await startupEnvironment.EnvironmentReady;
                status = "Loading server launch profile...";
                var launchProfile = await api.GetQuestLaunchProfile(setupToken);
                clientConfig.ApplyServerLaunchProfile(launchProfile);
                clientConfig.studyReady = MayStartStudyTrial(
                    clientConfig.studyReady, clientConfig.studyTrial);
                if (!clientConfig.studyReady)
                {
                    status = "Server is preparing the next stream...";
                    running = false;
                    return;
                }
                // Each logger owns one run's pending upload queue. Reusing it
                // allowed a late tail from the preceding broadcast to be posted
                // under the next broadcast and made playback time jump backward.
                viewportTrace?.Dispose();
                viewportTrace = null;
                OpenViewportTrace();
                if (clientConfig.offlineBenchmarkMode
                    && !string.IsNullOrWhiteSpace(
                        clientConfig.offlineTrajectoryBroadcastId))
                {
                    status = "Loading the shared benchmark trajectory...";
                    var payload = await api.GetOfflineTrajectory(
                        clientConfig.offlineTrajectoryBroadcastId,
                        setupToken);
                    offlineTrajectory = new OfflineViewpointTrajectory(payload, viewpoint);
                    if (locomotion != null) locomotion.enabled = false;
                    ApplyOfflineTrajectory();
                    Debug.Log($"Quest offline benchmark replay: "
                              + $"source={offlineTrajectory.SourceBroadcastId} "
                              + $"samples={offlineTrajectory.Count}");
                }
                else if (clientConfig.offlineBenchmarkMode)
                {
                    Debug.Log("Quest offline benchmark capture: live user viewpoint");
                }
                startupEnvironment?.SelectSkybox(clientConfig.skybox);
                startupEnvironment?.ShowPreviews(clientConfig.sceneObjects, clientConfig.scene);
                var bandwidthMode = clientConfig.groundTruthBandwidthMode
                    ? "ground-truth-trace"
                    : clientConfig.fullBandwidthMode ? "fixed-probe" : "adaptive";
                Debug.Log($"Quest server launch profile: "
                          + $"pipeline={clientConfig.NormalizedPipeline} "
                          + $"mediaPort={clientConfig.baselinePort} "
                          + $"bandwidth={bandwidthMode} "
                          + $"source={launchProfile.source}");
                status = "Connecting stream...";
                if (clientConfig.IsVega)
                {
                    await StartVega(setupToken);
                    return;
                }
                if (clientConfig.IsNeVo)
                {
                    await StartNeVo(setupToken);
                    return;
                }
                if (clientConfig.IsTcpBaseline)
                {
                    await StartBaseline(setupToken);
                    return;
                }
                streamConfig = await api.GetConfig(setupToken);
                ValidateConfig(streamConfig);
                abr = new MckpAbr(CreateBufferManager(),
                    clientConfig.geometryTextureAdaptationEnabled,
                    clientConfig.globalAllocationEnabled);
                var measureWindow = clientConfig.sessionWindowFps > 0 && !benchmarkRequested;
                if (measureWindow) await StartMeshBroadcast(setupToken);
                if (!clientConfig.groundTruthBandwidthMode
                    && clientConfig.bandwidthProbeMb > 0)
                {
                    status = $"Measuring media link ({clientConfig.bandwidthProbeMb} MB)...";
                    try
                    {
                        var measured = await api.MeasureBandwidthMbps(
                            clientConfig.bandwidthProbeMb, setupToken);
                        bandwidth.Seed(measured);
                        Debug.Log($"Quest bulk bandwidth probe: {measured:F1} Mbps "
                                  + $"({clientConfig.bandwidthProbeMb} MB)");
                    }
                    catch (Exception error)
                    {
                        Debug.LogWarning(clientConfig.fullBandwidthMode
                            ? $"Quest bandwidth probe failed; using configured "
                              + $"{bandwidth.EstimatedMbps:F1} Mbps full-bandwidth budget: {error.Message}"
                            : $"Quest bandwidth probe failed; using media samples: {error.Message}");
                    }
                }
                Debug.Log(clientConfig.groundTruthBandwidthMode
                    ? "Quest bandwidth mode: ground-truth trace oracle"
                    : clientConfig.fullBandwidthMode
                        ? $"Quest bandwidth mode: full ({bandwidth.EstimatedMbps:F1} Mbps bulk-probe budget; media down-samples disabled)"
                        : "Quest bandwidth mode: adaptive media goodput");
                if (!measureWindow) await StartMeshBroadcast(setupToken);
                // Applied here rather than at Initialize for two reasons: the
                // relay only files log lines once it has a broadcastId, so this is
                // the first point where "what took effect" reaches the run's own
                // log; and the decode gate is a pair of static setters read by the
                // first prepare, which is still seconds away.
                await ApplyDecodeTuning(setupToken);
                // Fitted here and not earlier: the horizon it is fitted against
                // arrives with the server launch profile, applied just above.
                TuneViewpointPredictor();
                Debug.Log($"Quest ORBIT viewpoint: prediction="
                          + $"{clientConfig.viewportPredictionEnabled} "
                          + $"horizon={clientConfig.viewportPredictionWindowSec:F2}s "
                          + $"tuning={viewpointTuningSummary}; "
                          + $"samples={clientConfig.viewportSampleRateHz:F0}Hz; "
                          + $"culling={clientConfig.orbitViewCullingEnabled} "
                          + $"maxDistance={clientConfig.orbitCullMaxDistanceMetres:F1}m "
                          + $"margin={clientConfig.orbitCullFovMarginDegrees:F1}deg "
                          + "mode=live-or-predicted");
                // Records which storage root this run's geometry cache resolved
                // to. A run reading from an empty cache pays a Draco decode per
                // segment, and that is otherwise invisible from the server.
                warmup ??= new GeometryWarmup(api, clientConfig, volumetric);
                await warmup.Report("run-start", null, setupToken);
                await api.PostJson("/api/viewpoint", new
                {
                    broadcastId, viewpoint = OrbitViewpointJson(), segId = 0
                }, setupToken);
                await WaitForInitialManifest(setupToken);
                // A benchmark run measures the decoder instead of streaming.
                // Deliberately mutually exclusive: the whole point is a decoder
                // with nothing else competing for it, which is the one condition
                // a live run can never provide.
                if (benchmarkRequested)
                {
                    status = $"Benchmarking decoders ({broadcastId})...";
                    await new DecodeBenchmark(api, clientConfig.serverUrl,
                            volumetric.ChunkScratchRoot, clientConfig.geometryScale)
                        .Run(manifest, setupToken);
                    status = "Decode benchmark complete.\nA: run again  X: edit URL";
                    streaming = false;
                    running = false;
                    return;
                }
                streaming = true;
                status = $"Streaming {broadcastId}";
                if (sessionWindow != null) windowMeshRequests = RunWindowMesh(setupToken);
                else _ = RunStreaming(cancellation.Token);
            }
            catch (Exception error)
            {
                if (sessionWindow != null && !cancellation.IsCancellationRequested)
                {
                    if (!closingWindow) windowError = error.GetBaseException().Message;
                    streaming = false;
                    return;
                }
                Debug.LogException(error);
                status = $"Start failed: {error.Message}\nA: retry  X: edit URL";
                streaming = false;
                running = false;
            }
        }

        string[] SelectVisualBaselineObjects(IEnumerable<string> available)
        {
            var availableSet = new HashSet<string>(available ?? Array.Empty<string>(),
                StringComparer.Ordinal);
            var requested = (clientConfig.sceneObjects == null
                    || clientConfig.sceneObjects.Length == 0
                ? availableSet : new HashSet<string>(clientConfig.sceneObjects,
                    StringComparer.Ordinal))
                .ToArray();
            var missing = requested.Where(name => !availableSet.Contains(name)).ToArray();
            if (missing.Length > 0)
                throw new InvalidDataException("Visual catalog lacks " + string.Join(", ", missing));
            if (!clientConfig.visualBaselineStreamingMode
                || !clientConfig.orbitViewCullingEnabled || startupEnvironment == null)
                return requested;

            var livePose = Pose6Dof.FromTransform(
                xrCamera.transform.position, xrCamera.transform.rotation);
            var predictedPose = OrbitSelectionPose();
            var selected = new List<string>();
            foreach (var name in requested)
            {
                if (!startupEnvironment.TryGetObjectBounds(name, out var bounds))
                {
                    selected.Add(name);
                    continue;
                }
                OrbitViewCulling.WorldSphere(volumetric.SceneRoot, bounds,
                    out var center, out var radius);
                var live = OrbitViewCulling.Classify(livePose, center, radius,
                    xrCamera.fieldOfView, xrCamera.aspect,
                    clientConfig.orbitCullMaxDistanceMetres,
                    clientConfig.orbitCullFovMarginDegrees);
                var predicted = OrbitViewCulling.Classify(predictedPose, center, radius,
                    xrCamera.fieldOfView, xrCamera.aspect,
                    clientConfig.orbitCullMaxDistanceMetres,
                    clientConfig.orbitCullFovMarginDegrees);
                if (!OrbitViewCulling.Conservative(live, predicted).Culled)
                    selected.Add(name);
            }
            return selected.ToArray();
        }

        Vector3 NevoSelectionPosition() => viewpoint.WorldPositionToOpen3d(
            OrbitSelectionPose().Position);

        void QueueVisualBaselineSegment(int logicalSegment)
        {
            if (!clientConfig.visualBaselineStreamingMode
                || visualBaselineMediaCancellation == null
                || (long)logicalSegment * VisualWindowFrames >= visualBaselineTargetFrames) return;
            if (clientConfig.IsNeVo)
            {
                if (nevoPendingSegment != null) return;
                visualBaselinePendingSelection = SelectVisualBaselineObjects(
                    nevoPlayer.Catalog.objects.Select(value => value.name));
                nevoPendingSegment = nevoPlayer.DownloadSegment(logicalSegment,
                    visualBaselineMediaCancellation.Token, visualBaselinePendingSelection,
                    null, NevoSelectionPosition(), VisualWindowFrames);
            }
            else
            {
                if (vegaPendingSegment != null) return;
                visualBaselinePendingSelection = SelectVisualBaselineObjects(
                    vegaPlayer.Catalog.objects.Select(value => value.name));
                vegaPendingSegment = vegaPlayer.DownloadSegment(logicalSegment,
                    visualBaselineMediaCancellation.Token, visualBaselinePendingSelection, windowFrames: VisualWindowFrames);
            }
            Debug.Log($"{clientConfig.NormalizedPipeline} fixed-quality segment "
                      + $"{logicalSegment} requested for viewpoint-selected objects: "
                      + (visualBaselinePendingSelection.Length == 0
                          ? "none" : string.Join(",", visualBaselinePendingSelection)));
        }

        void ActivateReadyVisualSegment(int targetSegment)
        {
            if (!clientConfig.visualBaselineStreamingMode
                || visualBaselineActiveSegment >= targetSegment) return;
            int readySegment;
            if (clientConfig.IsNeVo)
            {
                if (nevoPendingSegment == null)
                {
                    QueueVisualBaselineSegment(targetSegment);
                    return;
                }
                if (!nevoPendingSegment.IsCompleted) return;
                if (nevoPendingSegment.IsCanceled || nevoPendingSegment.IsFaulted)
                {
                    var error = nevoPendingSegment.Exception?.GetBaseException().Message
                                ?? "cancelled";
                    nevoPendingSegment = null;
                    RetryVisualSegment(targetSegment, error);
                    return;
                }
                var downloaded = nevoPendingSegment.Result;
                nevoPendingSegment = null;
                readySegment = downloaded.LogicalSegment;
                nevoPlayer.ActivateSegment(downloaded);
            }
            else
            {
                if (vegaPendingSegment == null)
                {
                    QueueVisualBaselineSegment(targetSegment);
                    return;
                }
                if (!vegaPendingSegment.IsCompleted) return;
                if (vegaPendingSegment.IsCanceled || vegaPendingSegment.IsFaulted)
                {
                    var error = vegaPendingSegment.Exception?.GetBaseException().Message
                                ?? "cancelled";
                    vegaPendingSegment = null;
                    RetryVisualSegment(targetSegment, error);
                    return;
                }
                var downloaded = vegaPendingSegment.Result;
                vegaPendingSegment = null;
                readySegment = downloaded.LogicalSegment;
                vegaPlayer.ActivateSegment(downloaded);
            }
            visualSegmentFailures = 0;
            visualBaselineActiveSegment = readySegment;
            visualBaselineSelection = visualBaselinePendingSelection;
            QueueVisualBaselineSegment(Math.Max(targetSegment, readySegment + 1));
        }

        void RetryVisualSegment(int segment, string error)
        {
            visualBaselineDownloadFailures++;
            var method = clientConfig.IsNeVo ? "NeVo" : "Vega";
            Debug.LogWarning($"{method} segment {segment} download failed: {error}");
            if (VisualOnDemand && ++visualSegmentFailures >= 3)
            {
                visualPlaybackError = $"{method} segment {segment} failed: {error}";
                return;
            }
            QueueVisualBaselineSegment(segment);
        }

        async Task StartVega(CancellationToken token)
        {
            if (!clientConfig.offlineBenchmarkMode)
                throw new InvalidOperationException(
                    "Vega uses the offline evaluation mode. Set "
                    + "offlineBenchmarkMode=true; it is intentionally unavailable to the user study.");
            if (clientConfig.HttpUsesBaselineEndpoint)
                throw new InvalidOperationException(
                    "Node HTTP and Vega asset HTTP cannot use the same host/port endpoint");
            // Deliberately delayed until Vega is selected so the current user
            // study never even creates the Gaussian component, loads its shader,
            // or attaches its command buffer during OpenXR startup.
            if (vegaRenderer == null)
                vegaRenderer = gameObject.AddComponent<VegaRenderer>();
            vegaRenderer.Initialize(volumetric.SceneRoot, xrCamera);
            broadcastId = await api.StartBroadcast(clientConfig.runLabel, token,
                "vega", clientConfig.baselineHost, clientConfig.baselinePort,
                "vega-quest/catalog.json", clientConfig.scene,
                clientConfig.sceneObjects, clientConfig.skybox,
                clientConfig.studyTrial, clientConfig.studyMethod,
                clientConfig.participantId, clientConfig.studyTrialIndex,
                clientConfig.studyTotalTrials, clientConfig.studyProtocolVersion,
                clientConfig.plannedDurationSeconds, ClientStudyMetadata(),
                EffectiveClientConfiguration());
            BroadcastAccepted();
            vegaPlayer = new VegaQuestPlayer(clientConfig.baselineHost,
                clientConfig.baselinePort, vegaRenderer);
            visualBaselineMediaCancellation =
                CancellationTokenSource.CreateLinkedTokenSource(token);
            var mediaToken = visualBaselineMediaCancellation.Token;
            await vegaPlayer.LoadCatalog(mediaToken);
            Debug.Log($"Vega Quest catalog loaded: version={vegaPlayer.Catalog.version} "
                      + $"positionEncoding={vegaPlayer.Catalog.positionEncoding} "
                      + $"colorDecoder={vegaPlayer.Catalog.colorDecoder}");
            if (clientConfig.visualBaselineStreamingMode) TuneViewpointPredictor();
            visualBaselineSelection = SelectVisualBaselineObjects(
                vegaPlayer.Catalog.objects.Select(value => value.name));
            var firstSegment = await vegaPlayer.DownloadSegment(0, mediaToken,
                visualBaselineSelection, windowFrames: VisualWindowFrames);
            vegaPlayer.ActivateSegment(firstSegment);
            visualBaselineActiveSegment = 0;
            visualBaselineTargetFrames = clientConfig.visualBaselineStreamingMode
                ? Math.Max(1, (long)Math.Round(clientConfig.plannedDurationSeconds
                                               * vegaPlayer.Catalog.fps))
                : VisualLoopFrames;
            await api.PostJson("/api/baseline/session", new
            {
                broadcastId,
                pipeline = "vega",
                baselinePort = clientConfig.baselinePort,
                datasetManifest = "vega-quest/catalog.json",
                width = 0,
                height = 0,
                fpsNumerator = vegaPlayer.Catalog.fps,
                fpsDenominator = 1,
                blockSize = 0,
                objectCount = vegaPlayer.Catalog.objects.Count(value =>
                    clientConfig.sceneObjects == null || clientConfig.sceneObjects.Length == 0
                    || clientConfig.sceneObjects.Contains(value.name)),
                streamCount = 1,
                format = vegaPlayer.IsNeural
                    ? "vega-original-gov-hashgrid-mlp-anisotropic-3dgs-v2"
                    : "quantized-anisotropic-3dgs-depth-bin-sorted-v3",
                colorApproximation = vegaPlayer.IsNeural ? null : "source-view-weighted-rgb",
                neuralColorDecoder = vegaPlayer.IsNeural
                    ? vegaPlayer.Catalog.colorDecoder : null,
                playbackPolicy = VisualPlaybackPolicy,
                expectedPresentationFrames = visualBaselineTargetFrames,
            }, token);
            vegaPlaybackStartedMs = MarkPlaybackStart();
            streaming = true;
            QueueVisualBaselineSegment(1);
            status = clientConfig.visualBaselineStreamingMode
                ? $"Streaming Vega fixed-quality segments ({broadcastId})"
                : $"Vega offline evaluation ({broadcastId})";
            Debug.Log(clientConfig.visualBaselineStreamingMode
                ? $"Vega Quest streaming: {visualBaselineTargetFrames} slots, {VisualLoopFrames}-frame loops, "
                  + (vegaPlayer.IsNeural
                      ? "original GOV hash-grid/MLP decode from live center-eye pose"
                      : "portable baked-color approximation")
                : $"Vega Quest playback: {VisualLoopFrames} frames, prebuffered, live stereo viewpoint, "
                  + "object frustum culling, center-eye GPU depth-bin sorting");
        }

        async Task StartNeVo(CancellationToken token)
        {
            if (!clientConfig.offlineBenchmarkMode)
                throw new InvalidOperationException(
                    "NeVo uses the offline evaluation mode. Set "
                    + "offlineBenchmarkMode=true; it is intentionally unavailable to the user study.");
            if (clientConfig.HttpUsesBaselineEndpoint)
                throw new InvalidOperationException(
                    "Node HTTP and NeVo asset HTTP cannot use the same host/port endpoint");
            // Created only for the explicit NeVo launch profile. Ordinary study
            // startup neither loads these textures nor creates billboard objects.
            if (nevoRenderer == null)
                nevoRenderer = gameObject.AddComponent<NevoRenderer>();
            nevoRenderer.Initialize(volumetric.SceneRoot, xrCamera);
            broadcastId = await api.StartBroadcast(clientConfig.runLabel, token,
                "nevo", clientConfig.baselineHost, clientConfig.baselinePort,
                IsNevoHold ? NevoQuestPlayer.HoldManifest : "nevo-quest/catalog.json", clientConfig.scene,
                clientConfig.sceneObjects, clientConfig.skybox,
                clientConfig.studyTrial, clientConfig.studyMethod,
                clientConfig.participantId, clientConfig.studyTrialIndex,
                clientConfig.studyTotalTrials, clientConfig.studyProtocolVersion,
                clientConfig.plannedDurationSeconds, ClientStudyMetadata(),
                EffectiveClientConfiguration());
            BroadcastAccepted();
            nevoPlayer = new NevoQuestPlayer(clientConfig.baselineHost,
                clientConfig.baselinePort, nevoRenderer);
            visualBaselineMediaCancellation =
                CancellationTokenSource.CreateLinkedTokenSource(token);
            var mediaToken = visualBaselineMediaCancellation.Token;
            if (IsNevoHold)
            {
                var player = nevoPlayer;
                try
                {
                    if (clientConfig.sceneObjects?.Length != 1 || clientConfig.sceneObjects[0] != "UMA0"
                        || offlineTrajectory != null || !string.IsNullOrEmpty(clientConfig.studyTrial))
                        throw new InvalidOperationException("UMA0 hold requires a standalone live-pose launch");
                    startupEnvironment?.HidePreview("UMA0");
                    var probe = new RerfDiagnostic(api, broadcastId, mediaToken);
                    await probe.Measure("catalog", async () =>
                    {
                        await player.LoadCatalog(mediaToken);
                        if (!player.IsHoldCatalog) throw new InvalidOperationException("Expected UMA0 keyframe catalog");
                    });
                    await player.HoldFirstFrame(probe, mediaToken);
                    streaming = true;
                    await probe.Mark("hold", "active");
                    await Task.Delay(Timeout.Infinite, mediaToken);
                }
                catch (OperationCanceledException) when (mediaToken.IsCancellationRequested) { }
                finally
                {
                    if (nevoPlayer == player)
                    {
                        player.Dispose();
                        nevoPlayer = null;
                        streaming = running = false;
                        startupEnvironment?.ShowPreviews(clientConfig.sceneObjects, clientConfig.scene);
                    }
                }
                return;
            }
            await nevoPlayer.LoadCatalog(mediaToken);
            if (nevoPlayer.IsHoldCatalog)
                throw new InvalidOperationException("Use play nevo --hold-first-frame with this media server");
            if (clientConfig.visualBaselineStreamingMode) TuneViewpointPredictor();
            visualBaselineSelection = SelectVisualBaselineObjects(
                nevoPlayer.Catalog.objects.Select(value => value.name));
            var firstSegment = await nevoPlayer.DownloadSegment(0, mediaToken,
                visualBaselineSelection, viewerPosition: NevoSelectionPosition(), windowFrames: VisualWindowFrames);
            nevoPlayer.ActivateSegment(firstSegment);
            visualBaselineActiveSegment = 0;
            visualBaselineTargetFrames = clientConfig.visualBaselineStreamingMode
                ? Math.Max(1, (long)Math.Round(clientConfig.plannedDurationSeconds
                                               * nevoPlayer.Catalog.fps))
                : VisualLoopFrames;
            await api.PostJson("/api/baseline/session", new
            {
                broadcastId,
                pipeline = "nevo",
                baselinePort = clientConfig.baselinePort,
                datasetManifest = nevoPlayer.IsRadianceField ? "nevo-rerf/catalog.json" :
                    nevoPlayer.IsReRFProxy ? "nevo-proxy/catalog.json" : "nevo-quest/catalog.json",
                catalogSha256 = nevoPlayer.CatalogSha256,
                width = 0,
                height = 0,
                fpsNumerator = nevoPlayer.Catalog.fps,
                fpsDenominator = 1,
                blockSize = 0,
                objectCount = nevoPlayer.Catalog.objects.Count(value =>
                    clientConfig.sceneObjects == null || clientConfig.sceneObjects.Length == 0
                    || clientConfig.sceneObjects.Contains(value.name)),
                streamCount = 1,
                format = nevoPlayer.IsRadianceField ? "rerf-device-volume-v3" :
                    nevoPlayer.IsReRFProxy ? "rerf-sized-png-display-v4" : "rerf-nearest-yaw-billboard-v2",
                colorApproximation = nevoPlayer.IsRadianceField ? null : "precomputed-multiview-rerf-rgba",
                playbackPolicy = VisualPlaybackPolicy,
                expectedPresentationFrames = visualBaselineTargetFrames,
            }, token);
            vegaPlaybackStartedMs = MarkPlaybackStart();
            streaming = true;
            QueueVisualBaselineSegment(1);
            status = clientConfig.visualBaselineStreamingMode
                ? $"Streaming NeVo fixed-quality segments ({broadcastId})"
                : $"NeVo offline evaluation ({broadcastId})";
            Debug.Log(nevoPlayer.IsRadianceField ? $"NeVo ReRF: {visualBaselineTargetFrames} slots, on-device stereo volume rendering"
                : clientConfig.visualBaselineStreamingMode
                ? $"NeVo Quest streaming: {visualBaselineTargetFrames} slots, {VisualLoopFrames}-frame loops, "
                  + "predicted object and nearest-yaw selection, fixed-quality ReRF sprites"
                : $"NeVo Quest playback: {VisualLoopFrames} ReRF frames from the nearest headset yaw, "
                  + "prebuffered as camera-facing sprites at corpus world positions");
        }

        void TickVega(float elapsed)
        {
            if ((clientConfig.IsNeVo ? nevoPlayer == null : vegaPlayer == null)
                || vegaFinishRequested) return;
            var sourceFps = VisualFps;
            var interval = 1.0 / Math.Max(1, sourceFps);
            var due = 0;
            if (sessionWindow != null)
            {
                if (visualPlaybackError != null) return;
                due = sessionWindow.DueForCallback(ElapsedMs(), WindowQuality);
                if (due == 0) return;
            }
            else if (vegaDisplayedFrame < 0) due = 1;
            else
            {
                vegaPresentationAccumulator += elapsed;
                if (vegaPresentationAccumulator < interval) return;
                due = Math.Max(1, (int)(vegaPresentationAccumulator / interval));
                vegaPresentationAccumulator -= (float)(due * interval);
            }
            var remaining = visualBaselineTargetFrames - vegaPresentedSlots;
            due = (int)Math.Min(due, remaining);
            if (due <= 0)
            {
                if (sessionWindow == null) CompleteVega();
                return;
            }
            var dueSlot = visualBaselineFreezes.PresentedFrames + due - 1;
            var targetSegment = (int)(dueSlot / VisualWindowFrames);
            ActivateReadyVisualSegment(targetSegment);
            var targetSlot = clientConfig.visualBaselineStreamingMode
                ? VisualSourceWindow.LatestReadySlot(dueSlot, visualBaselineActiveSegment, VisualWindowFrames)
                : dueSlot;
            var nextFrame = (int)(targetSlot % VisualLoopFrames);
            var advanced = targetSlot > visualDisplayedSourceSlot;
            var started = DateTime.UtcNow.Ticks;
            var presentedUnits = 0;
            long encodedBytes = 0, exportBytes = 0;
            var visibleObjects = clientConfig.IsNeVo
                ? nevoPlayer.VisibleObjectCount : vegaRenderer.VisibleObjectCount;
            if (advanced && clientConfig.IsNeVo)
            {
                try
                {
                    advanced = nevoPlayer.TryPresent(nextFrame,out var presented);
                    if (advanced)
                    {
                        presentedUnits = presented.Objects;
                        encodedBytes = presented.EncodedBytes;
                        exportBytes = presented.ExportBytes;
                        visibleObjects = presented.VisibleObjects;
                    }
                }
                catch (Exception error)
                {
                    advanced = false;
                    visualPlaybackError = $"NeVo frame {nextFrame} failed: {error.GetBaseException().Message}";
                }
            }
            else if (advanced)
            {
                var presented = vegaPlayer.Present(nextFrame);
                presentedUnits = presented.PointCount;
                encodedBytes = presented.EncodedBytes;
                exportBytes = presented.ExportBytes;
                visibleObjects = presented.VisibleObjects;
            }
            if (PastSessionDeadline) return;
            var uploadTicks = DateTime.UtcNow.Ticks - started;
            long sourceDrops = advanced ? Math.Max(0, targetSlot - visualDisplayedSourceSlot - 1) : 0;
            visualSourceFramesDropped += sourceDrops;
            if (advanced)
            {
                if (vegaDisplayedFrame < 0)
                    foreach (var name in clientConfig.sceneObjects ?? Array.Empty<string>())
                        startupEnvironment?.HidePreview(name);
                visualDisplayedSourceSlot = targetSlot;
                vegaDisplayedFrame = nextFrame;
            }
            ObserveFirstWindowFrame(advanced);
            visualBaselineFreezes.Observe(advanced, sessionWindow == null ? interval : 1 / sessionWindow.Fps, due);
            vegaPresentedSlots = visualBaselineFreezes.PresentedFrames;
            vegaPresentationCallbacks++;
            vegaRenderScheduleDroppedFrames += Math.Max(0, due - 1);
            if (advanced) vegaEncodedBytesPresented += encodedBytes;
            vegaFrameMetrics.Add(new JObject
            {
                ["frameId"] = advanced ? (int?)nextFrame
                    : vegaDisplayedFrame >= 0 ? vegaDisplayedFrame : (int?)null,
                ["logicalSegment"] = targetSegment,
                ["activeLogicalSegment"] = visualBaselineActiveSegment,
                ["sourceLoopFrame"] = nextFrame,
                ["displayedSourceLoopFrame"] = advanced ? (int?)nextFrame
                    : vegaDisplayedFrame >= 0 ? vegaDisplayedFrame : (int?)null,
                ["presentationSlot"] = vegaPresentedSlots - 1,
                ["presentationSlotsElapsed"] = due,
                ["expectedSourceFrame"] = dueSlot,
                ["displayedSourceSlot"] = visualDisplayedSourceSlot >= 0 ? (long?)visualDisplayedSourceSlot : null,
                ["elapsedMs"] = ElapsedMs(),
                ["playbackElapsedMs"] = ElapsedMs() - (sessionWindow?.StartMs ?? vegaPlaybackStartedMs),
                ["clientFrameDeltaMs"] = Time.unscaledDeltaTime * 1000.0f,
                ["presentedUtcTicks"] = DateTime.UtcNow.Ticks,
                ["gpuUploadTicks"] = uploadTicks,
                ["advanced"] = advanced,
                ["repeated"] = !advanced,
                ["repeatedPresentationSlots"] = advanced ? Math.Max(0, due - 1) : due,
                ["renderScheduleDroppedFramesBefore"] = Math.Max(0, due - 1),
                ["sourceFramesDroppedBefore"] = sourceDrops,
                ["residualPointCount"] = clientConfig.IsNeVo ? 0 : presentedUnits,
                ["mergedPointCount"] = clientConfig.IsNeVo ? 0 : presentedUnits,
                ["renderedObjectCount"] = clientConfig.IsNeVo ? presentedUnits : 0,
                ["visibleObjectCount"] = visibleObjects,
                ["viewpointSelectedObjects"] = new JArray(visualBaselineSelection),
                ["rerfProxyTransport"] = clientConfig.IsNeVo && nevoPlayer.IsReRFProxy,
                ["rerfFieldBytesDownloaded"] = clientConfig.IsNeVo && nevoPlayer.IsReRFProxy ? (long?)nevoPlayer.FieldTransferBytes : null,
                ["rerfOnDevice"] = clientConfig.IsNeVo && nevoPlayer.IsRadianceField,
                ["rerfSegmentFiles"] = clientConfig.IsNeVo && nevoPlayer.IsRadianceField && vegaDisplayedFrame >= 0
                    ? JObject.FromObject(nevoPlayer.Catalog.objects.Where(o => visualBaselineSelection.Contains(o.name))
                        .ToDictionary(o => o.name, o => o.frames[vegaDisplayedFrame].file)) : null,
                ["viewpointSelectedViews"] = clientConfig.IsNeVo && !nevoPlayer.IsRadianceField
                    ? JObject.FromObject(nevoPlayer.ActiveViews) : null,
                ["payloadBytes"] = encodedBytes,
                ["questAssetBytes"] = exportBytes,
                ["vegaNeuralDecoder"] = clientConfig.IsVega && vegaPlayer.IsNeural,
                ["neuralDecodeDispatches"] = clientConfig.IsVega
                    ? vegaRenderer.NeuralDecodeDispatches : 0,
                ["viewpoint"] = viewpoint.CurrentJson(),
            });
            if (vegaFrameMetrics.Count >= 30) _ = UploadVegaFrames();
            if (sessionWindow == null && (visualPlaybackError != null || vegaPresentedSlots >= visualBaselineTargetFrames)) CompleteVega();
        }

        void CompleteVega()
        {
            if (vegaFinishRequested) return;
            vegaFinishRequested = true;
            vegaPlaybackEndedMs = ElapsedMs();
            _ = FinishVega();
        }

        async Task UploadVegaFrames()
        {
            if (vegaFrameMetrics.Count == 0) return;
            var rows = vegaFrameMetrics.ToArray();
            vegaFrameMetrics.Clear();
            try { await api.PostJson("/api/baseline/frames", new { broadcastId, frames = rows },
                cancellation?.Token ?? CancellationToken.None); }
            catch (Exception error) when (cancellation?.IsCancellationRequested != true)
            { Debug.LogWarning($"Offline visual telemetry upload failed: {error.Message}"); }
        }

        async Task StopVisualBaselineDownloads()
        {
            visualBaselineMediaCancellation?.Cancel();
            var pendingVega = vegaPendingSegment;
            var pendingNevo = nevoPendingSegment;
            vegaPendingSegment = null;
            nevoPendingSegment = null;
            try
            {
                if (pendingNevo != null)
                {
                    var unused = await pendingNevo;
                    unused?.Dispose();
                }
                if (pendingVega != null) await pendingVega;
            }
            catch (OperationCanceledException) { }
            catch (Exception error)
            {
                Debug.LogWarning($"Visual baseline download cleanup: "
                                 + error.GetBaseException().Message);
            }
        }

        async Task FinishVega()
        {
            if (!running) return;
            running = false;
            streaming = false;
            await StopVisualBaselineDownloads();
            await UploadVegaFrames();
            var offlinePipeline = clientConfig.IsNeVo ? "nevo" : "vega";
            var sourceFps = VisualFps;
            var downloadedBytes = clientConfig.IsNeVo
                ? nevoPlayer.DownloadedBytes : vegaPlayer.DownloadedBytes;
            var uploadedBytes = clientConfig.IsNeVo
                ? nevoPlayer.UploadedBytes : vegaRenderer.UploadedBytes;
            var playbackSeconds = visualBaselineTargetFrames
                                  / (double)Math.Max(1, sourceFps);
            var wallSeconds = sessionWindow?.DurationSeconds ?? Math.Max(0, vegaPlaybackEndedMs - vegaPlaybackStartedMs) / 1000.0;
            var measuredSeconds = Math.Max(1e-6, wallSeconds);
            var presentationSeconds = sessionWindow?.DurationSeconds ?? playbackSeconds;
            var advancedFrames = vegaPresentedSlots - visualBaselineFreezes.RepeatedFrames;
            try
            {
                await api.PostJson("/api/results", new
                {
                    broadcastId,
                    pipeline = offlinePipeline,
                    clientConfiguration = EffectiveClientConfiguration(),
                    sessionCameraSamples,
                    summary = new
                    {
                        metricSchemaVersion = 3,
                        playbackPolicy = VisualPlaybackPolicy,
                        sourceFps,
                        achievedRenderFps = clientConfig.IsVega && vegaPlayer.IsNeural
                            ? vegaRenderer.NeuralDecodeDispatches / measuredSeconds
                            : vegaPresentationCallbacks / measuredSeconds,
                        presentationCallbackFps = vegaPresentationCallbacks / measuredSeconds,
                        scheduledPresentationCallbackFps =
                            vegaPresentationCallbacks / presentationSeconds,
                        neuralDecodeFps = clientConfig.IsVega && vegaPlayer.IsNeural
                            ? vegaRenderer.NeuralDecodeDispatches / measuredSeconds : (double?)null,
                        neuralDecodedSplats = clientConfig.IsVega && vegaPlayer.IsNeural
                            ? vegaRenderer.NeuralDecodedSplats : (long?)null,
                        contentAdvanceFps = advancedFrames / presentationSeconds,
                        weightedContentAdvanceFps = advancedFrames / presentationSeconds,
                        startupDelayMs = sessionWindow != null ? firstWindowFrameMs : vegaPlaybackStartedMs,
                        sessionDurationSeconds = wallSeconds,
                        deadlineObservedMs = DeadlineObservedMs,
                        mediaError = windowError ?? visualPlaybackError,
                        plannedDurationSeconds = playbackSeconds,
                        actualDurationSeconds = wallSeconds,
                        playbackDurationSeconds = sessionWindow?.DurationSeconds ?? vegaPresentedSlots / (double)sourceFps,
                        unpresentedSourceFrames = Math.Max(0, visualBaselineTargetFrames - advancedFrames),
                        expectedPresentationFrames = visualBaselineTargetFrames,
                        presentedFrames = vegaPresentedSlots,
                        presentationCallbacks = vegaPresentationCallbacks,
                        advancedFrames,
                        repeatedFrames = visualBaselineFreezes.RepeatedFrames,
                        sourceFramesDropped = visualSourceFramesDropped,
                        renderScheduleDroppedFrames = vegaRenderScheduleDroppedFrames,
                        droppedFrames = vegaRenderScheduleDroppedFrames,
                        freezeCount = visualBaselineFreezes.FreezeEvents,
                        freezeRatio = visualBaselineFreezes.FreezeRatio,
                        freezeDurationSeconds = visualBaselineFreezes.FreezeSeconds,
                        longestFreezeSeconds = visualBaselineFreezes.LongestFreezeSeconds,
                        rerfCompletedAndPartialBytes = clientConfig.IsNeVo && nevoPlayer.IsReRFProxy ? (long?)nevoPlayer.FieldTransferBytes : null,
                        rerfRequiredSegmentBytes = clientConfig.IsNeVo && nevoPlayer.IsReRFProxy ? nevoPlayer.RequiredSegmentBytes : null,
                        receivedBytes = downloadedBytes,
                        encodedBytesPresented = vegaEncodedBytesPresented,
                        gpuUploadedBytes = uploadedBytes,
                        gaussianColorMode = clientConfig.IsNeVo ? null
                            : vegaPlayer.IsNeural
                                ? "original-big-tiny-hash-sh4-mlp-live-view"
                                : "view-independent-source-rgb",
                        viewpointRendering = clientConfig.IsNeVo
                            ? (nevoPlayer.IsRadianceField ? "live-stereo-device-rerf-raymarch-v1" : "live-stereo-camera-facing-rerf-sprites-v1")
                            : vegaPlayer.IsNeural
                                ? "live-center-eye-neural-color-stereo-depth-bin-3dgs-v1"
                                : "center-eye-depth-bin-sorted-anisotropic-3dgs-v2",
                        renderingApproximation = clientConfig.IsNeVo
                            ? nevoPlayer.Catalog?.renderingApproximation : null,
                        visualBaselineStreamingMode = clientConfig.visualBaselineStreamingMode,
                        segmentDurationSeconds = VisualWindowFrames / (double)sourceFps,
                        sourceLoopFrames = VisualLoopFrames,
                        segmentDownloadFailures = visualBaselineDownloadFailures,
                        abrEnabled = false,
                        completed = sessionWindow != null || vegaPresentedSlots >= visualBaselineTargetFrames,
                        completionReason = sessionWindow != null ? "session deadline reached" : visualPlaybackError ?? (clientConfig.visualBaselineStreamingMode
                            ? "completed fixed-duration looping segment stream"
                            : $"completed {VisualLoopFrames}-frame offline evaluation"),
                    }
                }, cancellation.Token);
            }
            catch (Exception error)
            { Debug.LogWarning($"{offlinePipeline} summary upload failed: {error.Message}"); }
            if (visualPlaybackError != null)
            {
                Debug.LogError(visualPlaybackError);
                status = visualPlaybackError;
                return;
            }
            BeginQuestionnaire();
            status = clientConfig.visualBaselineStreamingMode
                ? $"{(clientConfig.IsNeVo ? "NeVo" : "Vega")} "
                  + $"{playbackSeconds:g}-second stream saved."
                : $"{(clientConfig.IsNeVo ? "NeVo" : "Vega")} {VisualLoopFrames}-frame offline evaluation saved.";
        }

        async Task StartBaseline(CancellationToken token)
        {
            var pipeline = clientConfig.NormalizedPipeline;
            if (clientConfig.HttpUsesBaselineEndpoint)
                throw new InvalidOperationException(
                    $"HTTP server and {pipeline} TCP media endpoint resolve to the same port. "
                    + "Use the Node HTTP port (normally 3000) for serverUrl and "
                    + "keep baselinePort on the media port (normally 12345).");
            broadcastId = await api.StartBroadcast(clientConfig.runLabel, token,
                pipeline, clientConfig.baselineHost, clientConfig.baselinePort,
                clientConfig.baselineDatasetManifest, clientConfig.scene,
                clientConfig.sceneObjects, clientConfig.skybox,
                clientConfig.studyTrial, clientConfig.studyMethod,
                clientConfig.participantId, clientConfig.studyTrialIndex,
                clientConfig.studyTotalTrials,
                clientConfig.studyProtocolVersion, clientConfig.plannedDurationSeconds,
                ClientStudyMetadata(), EffectiveClientConfiguration());
            BroadcastAccepted();
            status = "Connecting stream...";
            // VolumetricRenderer resolved this Unity-owned path during startup
            // on the main thread. Baseline decoding runs on its own thread and
            // must only use the resulting plain string.
            var baselineScratchRoot = volumetric.ChunkScratchRoot;
            if (string.IsNullOrWhiteSpace(baselineScratchRoot))
                throw new InvalidOperationException(
                    "Baseline media scratch storage is unavailable");
            baselineClient = new BaselineStreamClient(
                clientConfig.baselineHost,
                clientConfig.baselinePort,
                Mathf.Max(1, Mathf.RoundToInt(clientConfig.baselineConnectionTimeoutSeconds * 1000)),
                clientConfig.maxBaselineReceiveBufferBytes,
                clientConfig.baselineAbrBandwidthMbps,
                Path.Combine(baselineScratchRoot, "livo"));
            baselineHeader = await baselineClient.Start(token);
            var expected = pipeline == "metastream" ? BaselineMode.MetaStream
                : pipeline == "deltastream" ? BaselineMode.DeltaStream
                : pipeline == "vivo" ? BaselineMode.ViVo
                : pipeline == "livo" ? BaselineMode.LiVo : BaselineMode.NAVA;
            if (baselineHeader.Mode != expected)
                throw new InvalidDataException(
                    $"Configured {pipeline}, but TCP server published {baselineHeader.Mode}");
            var baselineSourceFps = (double)baselineHeader.FpsNumerator
                                    / baselineHeader.FpsDenominator;
            baselineTargetPresentationFrames = clientConfig.plannedDurationSeconds > 0
                ? Math.Max(1, (long)Math.Round(
                    clientConfig.plannedDurationSeconds * baselineSourceFps))
                : long.MaxValue;
            // Publish LiVo's complete frustum immediately so the server can
            // cull and encode segment zero before any RGB-D media is sent.
            if (expected == BaselineMode.LiVo)
            {
                viewpoint.CurrentFrustum(out var initialPosition, out var initialForward,
                    out var initialUp, out var initialFov, out var initialAspect,
                    out var initialNear, out var initialFar);
                baselineClient.SendLivoFeedback(ulong.MaxValue, 0, 0,
                    initialPosition, initialForward, baselineClient.EstimatedBandwidthMbps,
                    initialUp, initialFov, initialAspect, initialNear, initialFar);
            }
            await api.PostJson("/api/baseline/session", new
            {
                broadcastId,
                pipeline,
                baselinePort = clientConfig.baselinePort,
                datasetManifest = clientConfig.baselineDatasetManifest,
                tileCatalog = clientConfig.baselineTileCatalog,
                calibrationHash = baselineHeader.CalibrationHash,
                width = baselineHeader.Width,
                height = baselineHeader.Height,
                fpsNumerator = baselineHeader.FpsNumerator,
                fpsDenominator = baselineHeader.FpsDenominator,
                blockSize = baselineHeader.BlockSize,
                objectCount = baselineHeader.Objects.Length,
                streamCount = baselineHeader.Objects.Sum(value => value.Cameras.Length),
                tileAbr = baselineHeader.TileAbr != null,
                tileGrid = baselineHeader.TileAbr?.Grid ?? 0,
                representationCount = baselineHeader.TileAbr?.RepresentationRatios?.Length ?? 0,
                pointSplatSize = clientConfig.pointSplatSize,
                abrBandwidthMbps = clientConfig.baselineAbrBandwidthMbps,
                adaptiveAbrBandwidth = true,
                maxReceiveBufferBytes = clientConfig.maxBaselineReceiveBufferBytes,
                playbackPolicy = TcpPlaybackPolicy,
                expectedPresentationFrames = baselineTargetPresentationFrames == long.MaxValue
                    ? (long?)null : baselineTargetPresentationFrames,
            }, token);
            streaming = true;
            status = $"Streaming ({broadcastId})";
            Debug.Log($"Baseline connected: pipeline={pipeline} "
                      + $"streams={baselineHeader.Objects.Sum(value => value.Cameras.Length)} "
                      + $"calibration={baselineHeader.CalibrationHash}");
        }

        void TickBaseline(float elapsed)
        {
            if (baselineClient == null || baselineHeader == null || baselineFinishRequested) return;
            if (baselineClient.Failure != null && !baselineInputEndLogged)
            {
                var error = baselineClient.Failure;
                baselineInputEndLogged = true;
                baselineDisconnectReason = error.Message;
                // TCP EOF normally arrives before the decoder drains its bounded
                // queue. It ends input, not the presentation window. Continue on
                // the fixed clock and turn unavailable source frames into repeats.
                Debug.LogWarning($"Baseline input ended; presentation will drain/hold "
                                 + $"to its fixed source-time boundary: {error.Message}");
            }
            var fps = (double)baselineHeader.FpsNumerator / baselineHeader.FpsDenominator;
            var interval = 1.0 / Math.Max(1.0, fps);
            if (baselineTargetPresentationFrames <= 0)
            {
                var duration = clientConfig.plannedDurationSeconds > 0
                    ? clientConfig.plannedDurationSeconds
                    : streamConfig != null
                        ? streamConfig.TotalSegments * streamConfig.SegmentDuration : 0;
                baselineTargetPresentationFrames = duration > 0
                    ? Math.Max(1, (long)Math.Round(duration * fps)) : long.MaxValue;
            }

            if (sessionWindow != null)
            {
                var slots = sessionWindow.DueForCallback(ElapsedMs(), WindowQuality);
                if (slots == 0) return;
                baselinePlaybackStartedMs = sessionWindow.StartMs;
                baselineClient.TrySnapshotAfter(baselineDisplayedFrame, baselineFreezes.PresentedFrames + slots - 1, out var available);
                PresentBaselineSlot(available, interval, slots);
                return;
            }

            // Startup is reported separately and does not consume source time.
            // Once either a frame exists or decoding has definitively produced
            // nothing, every method receives the same number of 30 Hz slots.
            if (baselinePlaybackStartedMs < 0)
            {
                if (baselineClient.TrySnapshotAfter(-1, 0, out var first))
                {
                    baselinePlaybackStartedMs = MarkPlaybackStart();
                    PresentBaselineSlot(first, interval, 1);
                }
                else if (baselineClient.DecodeComplete)
                {
                    baselinePlaybackStartedMs = MarkPlaybackStart();
                    PresentBaselineSlot(null, interval, 1);
                }
                else return;
                if (baselineTargetPresentationFrames == long.MaxValue
                    && baselineClient.DecodeComplete)
                    CompleteBaselinePresentation();
                if (baselineFreezes.PresentedFrames >= baselineTargetPresentationFrames)
                    CompleteBaselinePresentation();
                return;
            }

            baselinePresentationAccumulator += elapsed;
            if (baselinePresentationAccumulator < interval) return;
            var due = Math.Max(1, (int)(baselinePresentationAccumulator / interval));
            baselinePresentationAccumulator -= (float)(due * interval);
            var remaining = baselineTargetPresentationFrames - baselineFreezes.PresentedFrames;
            if (remaining <= 0) { CompleteBaselinePresentation(); return; }
            due = (int)Math.Min(due, remaining);
            baselineClient.TrySnapshotAfter(baselineDisplayedFrame, baselineFreezes.PresentedFrames + due - 1, out var frame);
            PresentBaselineSlot(frame, interval, due);
            if (baselineTargetPresentationFrames == long.MaxValue
                && baselineClient.DecodeComplete && frame == null)
                CompleteBaselinePresentation();
            if (baselineFreezes.PresentedFrames >= baselineTargetPresentationFrames)
                CompleteBaselinePresentation();
        }

        void PresentBaselineSlot(BaselineDecodedFrame frame, double interval, int due)
        {
            var advanced = frame != null;
            var sourceDropped = 0L;
            var uploadTicks = 0L;
            var presentedAt = DateTime.UtcNow.Ticks;
            if (advanced)
            {
                var previous = baselineDisplayedFrame;
                sourceDropped = Math.Max(0, (long)frame.FrameId - previous - 1);
                var uploadStart = DateTime.UtcNow.Ticks;
                baselinePoints.Present(frame);
                if (PastSessionDeadline) return;
                baselineSourceFramesDropped += sourceDropped;
                presentedAt = DateTime.UtcNow.Ticks;
                uploadTicks = presentedAt - uploadStart;
                baselineDisplayedFrame = (long)frame.FrameId;
                baselineAdvancedFrames++;
                if (baselineFirstFrameMs < 0) baselineFirstFrameMs = ElapsedMs();
                if (!baselinePreviewsHidden && frame.Objects != null)
                {
                    foreach (var obj in frame.Objects) startupEnvironment?.HidePreview(obj.Name);
                    baselinePreviewsHidden = true;
                    Debug.Log($"Quest baseline first frame visible: frame={frame.FrameId} "
                              + $"points={baselinePoints.PointCount}; startup previews hidden");
                }
            }
            else if (!baselinePreviewsHidden && baselineClient.DecodeComplete)
            {
                foreach (var name in clientConfig.sceneObjects ?? Array.Empty<string>())
                    startupEnvironment?.HidePreview(name);
                baselinePreviewsHidden = true;
            }

            var scheduleDrops = Math.Max(0, due - 1);
            baselinePresentationCallbacks++;
            baselineRenderScheduleDroppedFrames += scheduleDrops;
            var objectAdvances = baselineHeader.Objects.ToDictionary(
                item => item.Name, _ => advanced);
            var strictAdvanced = baselineObjectAdvance.Observe(objectAdvances);
            ObserveFirstWindowFrame(strictAdvanced);
            baselineFreezes.Observe(strictAdvanced, sessionWindow == null ? interval : 1 / sessionWindow.Fps, due);
            var playbackSlotEnd = baselineFreezes.PresentedFrames - 1;
            var record = new JObject
            {
                ["frameId"] = advanced ? (long?)frame.FrameId : baselineDisplayedFrame >= 0
                    ? baselineDisplayedFrame : (long?)null,
                ["presentationSlot"] = playbackSlotEnd,
                ["presentationSlotsElapsed"] = due,
                ["expectedSourceFrame"] = playbackSlotEnd,
                ["elapsedMs"] = ElapsedMs(),
                ["playbackElapsedMs"] = ElapsedMs() - baselinePlaybackStartedMs,
                ["clientFrameDeltaMs"] = Time.unscaledDeltaTime * 1000.0f,
                ["presentedUtcTicks"] = presentedAt,
                ["gpuUploadTicks"] = uploadTicks,
                ["estimatedBandwidthMbps"] = baselineClient.EstimatedBandwidthMbps,
                ["advanced"] = advanced,
                ["repeated"] = !advanced,
                ["repeatedPresentationSlots"] = advanced ? scheduleDrops : due,
                ["renderScheduleDroppedFramesBefore"] = scheduleDrops,
                ["sourceFramesDroppedBefore"] = sourceDropped,
                ["viewpoint"] = viewpoint.CurrentJson(),
            };
            if (advanced)
            {
                record["sourceTimestampNs"] = frame.SourceTimestampNs;
                record["receivedUtcTicks"] = frame.ReceivedTicks;
                record["receiveTicks"] = frame.ReceiveDurationTicks;
                record["protocolTicks"] = frame.ProtocolDurationTicks;
                record["decodeUpdateTicks"] = frame.DecodeDurationTicks;
                record["payloadBytes"] = frame.PayloadBytes;
                record["residualPointCount"] = frame.PointCount;
                record["mergedPointCount"] = baselinePoints.PointCount;
            }
            baselineFrameMetrics.Add(record);
            if (baselineFrameMetrics.Count >= 30) _ = UploadBaselineFrames();

            if (baselineDisplayedFrame < 0) return;
            var playbackSeconds = baselineFreezes.PresentedFrames * interval;
            var measuredFps = (float)(baselineAdvancedFrames / Math.Max(playbackSeconds, 0.001));
            var repeats = (uint)Math.Min((long)uint.MaxValue, baselineFreezes.RepeatedFrames);
            if (baselineHeader.Mode == BaselineMode.LiVo)
            {
                viewpoint.CurrentFrustum(out var position, out var forward, out var up,
                    out var fov, out var aspect, out var near, out var far);
                baselineClient.SendLivoFeedback((ulong)baselineDisplayedFrame, measuredFps,
                    repeats, position, forward, baselineClient.EstimatedBandwidthMbps,
                    up, fov, aspect, near, far);
            }
            else
            {
                viewpoint.CurrentPose(out var position, out var forward);
                baselineClient.SendFeedback((ulong)baselineDisplayedFrame, measuredFps,
                    repeats, position, forward, baselineClient.EstimatedBandwidthMbps);
            }
        }

        void CompleteBaselinePresentation()
        {
            if (baselineFinishRequested) return;
            baselineFinishRequested = true;
            baselinePlaybackEndedMs = ElapsedMs();
            _ = FinishBaseline("completed fixed source-time presentation window");
        }

        async Task UploadBaselineFrames()
        {
            if (baselineFrameMetrics.Count == 0 || cancellation?.IsCancellationRequested == true) return;
            var frames = baselineFrameMetrics.ToArray();
            baselineFrameMetrics.Clear();
            try
            {
                await api.PostJson("/api/baseline/frames",
                    new { broadcastId, frames }, cancellation.Token);
            }
            catch (Exception error) when (cancellation?.IsCancellationRequested != true)
            {
                Debug.LogWarning($"Baseline telemetry upload failed: {error.Message}");
            }
        }

        async Task FinishBaseline(string reason)
        {
            if (!running) return;
            running = false;
            streaming = false;
            var uploadedBytes = baselinePoints?.UploadedBytes ?? 0;
            if (clientConfig.NormalizedPipeline == "livo")
            {
                baselinePoints?.Clear();
                startupEnvironment?.ShowPreviews(clientConfig.sceneObjects, clientConfig.scene);
            }
            BeginQuestionnaire();
            status = reason;
            await UploadBaselineFrames();
            try
            {
                var sourceFps = baselineHeader == null ? 30.0
                    : (double)baselineHeader.FpsNumerator / baselineHeader.FpsDenominator;
                var playbackDuration = sessionWindow?.DurationSeconds ?? baselineFreezes.PresentedFrames
                                       / Math.Max(1.0, sourceFps);
                var playbackWallDuration = baselinePlaybackStartedMs < 0 ? 0
                    : Math.Max(0, (baselinePlaybackEndedMs >= 0
                        ? baselinePlaybackEndedMs : ElapsedMs())
                        - baselinePlaybackStartedMs) / 1000.0;
                await api.PostJson("/api/results", new
                {
                    broadcastId,
                    pipeline = clientConfig.NormalizedPipeline,
                    clientConfiguration = EffectiveClientConfiguration(),
                    sessionCameraSamples,
                    summary = new
                    {
                        metricSchemaVersion = 3,
                        playbackPolicy = TcpPlaybackPolicy,
                        achievedSourceFps = baselineClient?.DecodedFrames /
                            Math.Max(sessionWindow?.DurationSeconds ?? ElapsedMs() / 1000.0, 0.001),
                        achievedRenderFps = baselinePresentationCallbacks /
                            Math.Max(playbackDuration, 0.001),
                        contentAdvanceFps = baselineObjectAdvance.StrictAdvancedFrames /
                            Math.Max(playbackDuration, 0.001),
                        perObjectAdvanceFps = baselineObjectAdvance.PerObjectFps(
                            playbackDuration),
                        weightedContentAdvanceFps = baselineObjectAdvance.WeightedFps(
                            playbackDuration),
                        weightedAdvancedFrames = baselineObjectAdvance.WeightedAdvancedFrames,
                        weightingPolicy = "atomic-scene-frame-v1",
                        presentationCallbackFps = baselinePresentationCallbacks /
                            Math.Max(playbackDuration, 0.001),
                        sourceFps,
                        startupDelayMs = sessionWindow != null ? firstWindowFrameMs : baselineFirstFrameMs < 0
                            ? (double?)null : baselineFirstFrameMs,
                        plannedDurationSeconds = clientConfig.plannedDurationSeconds,
                        actualDurationSeconds = sessionWindow?.DurationSeconds ?? playbackWallDuration,
                        deadlineObservedMs = DeadlineObservedMs,
                        mediaError = windowError,
                        playbackDurationSeconds = playbackDuration,
                        sessionDurationSeconds = sessionWindow?.DurationSeconds ?? ElapsedMs() / 1000.0,
                        expectedPresentationFrames = baselineTargetPresentationFrames == long.MaxValue
                            ? (long?)null : baselineTargetPresentationFrames,
                        presentedFrames = baselineFreezes.PresentedFrames,
                        presentationCallbacks = baselinePresentationCallbacks,
                        advancedFrames = baselineObjectAdvance.StrictAdvancedFrames,
                        perObjectAdvancedFrames = baselineObjectAdvance.AdvancedFrames,
                        repeatedFrames = baselineFreezes.RepeatedFrames,
                        unpresentedSourceFrames = baselineTargetPresentationFrames == long.MaxValue
                            ? (long?)null : Math.Max(0,
                                baselineTargetPresentationFrames
                                - baselineObjectAdvance.StrictAdvancedFrames),
                        sourceFramesDropped = baselineSourceFramesDropped,
                        renderScheduleDroppedFrames = baselineRenderScheduleDroppedFrames,
                        droppedFrames = baselineRenderScheduleDroppedFrames,
                        freezeCount = baselineFreezes.FreezeEvents,
                        freezeRatio = baselineFreezes.FreezeRatio,
                        freezeDurationSeconds = baselineFreezes.FreezeSeconds,
                        longestFreezeSeconds = baselineFreezes.LongestFreezeSeconds,
                        receivedBytes = baselineClient?.ReceivedBytes ?? 0,
                        gpuUploadedBytes = uploadedBytes,
                        applicationPauseCount,
                        completed = baselineTargetPresentationFrames == long.MaxValue
                            ? baselineClient?.DecodeComplete == true
                            : baselineFreezes.PresentedFrames >= baselineTargetPresentationFrames,
                        completionReason = reason,
                        disconnectReason = baselineDisconnectReason,
                    }
                }, cancellation.Token);
            }
            catch (Exception error) { Debug.LogWarning($"Baseline summary upload failed: {error.Message}"); }
            baselineClient?.Dispose();
            baselineClient = null;
        }

        async Task RunStreaming(CancellationToken token)
        {
            try
            {
                mediaCancellation = CancellationTokenSource.CreateLinkedTokenSource(token);
                var mediaToken = mediaCancellation.Token;
                var bitrateReports = BitrateReportLoop(mediaToken);
                var segmentRequests = SegmentLoop(mediaToken);
                var playbackDone = meshPlaybackComplete.Task;
                var first = await Task.WhenAny(segmentRequests, playbackDone);
                if (first == segmentRequests)
                {
                    // All media may arrive well before its buffered source time
                    // has been shown. Do not finish until the last fixed clock slot.
                    await segmentRequests;
                    while (!playbackDone.IsCompleted)
                    {
                        token.ThrowIfCancellationRequested();
                        await Task.Delay(25, token);
                    }
                    streaming = false;
                    status = "Presentation complete. Finalizing trial telemetry...";
                }
                else
                {
                    // The source-time window is authoritative. Slow exact-manifest
                    // generation or downloads become visible stalls; they do not
                    // extend the condition or continue consuming resources behind
                    // the questionnaire.
                    streaming = false;
                    status = "Presentation complete. Finalizing trial telemetry...";
                    mediaCancellation.Cancel();
                    try { await segmentRequests; }
                    catch (OperationCanceledException) when (mediaToken.IsCancellationRequested) { }
                }
                // The participant-facing transition follows the fixed
                // presentation boundary, not telemetry/network cleanup. This
                // also keeps the shaped Network 1 control path from appearing
                // as a frozen final frame before the questionnaire.
                BeginQuestionnaire();
                mediaCancellation.Cancel();
                try { await bitrateReports; }
                catch (OperationCanceledException) when (mediaToken.IsCancellationRequested) { }
                while (activeSegmentTasks > 0)
                {
                    token.ThrowIfCancellationRequested();
                    await Task.Delay(25, token);
                }
                await Finish(token);
            }
            catch (OperationCanceledException) when (token.IsCancellationRequested)
            {
                // Headset pause and object destruction deliberately cancel a run.
            }
            catch (Exception error)
            {
                Debug.LogException(error);
                cancellation?.Cancel();
                streaming = false;
                running = false;
                status = $"Run failed: {error.Message}\nA: retry  X: edit URL";
            }
        }

        static void ValidateConfig(StreamConfig value)
        {
            if (value == null || value.SegmentDuration <= 0 || value.FramesPerSegment <= 0
                || value.SegmentIntervalMs <= 0 || value.TotalSegments <= 0
                || value.UpdateIntervalSegments <= 0)
                throw new InvalidDataException("server returned an invalid stream config");
        }

        /// <summary>
        /// Exclusive upper bound for media requests. Before playback, only the
        /// configured startup depth is fetched. Once playback starts, one new
        /// segment replenishes the segment currently being consumed. This keeps
        /// startup delay from turning into an unbounded decoded-clip backlog.
        /// </summary>
        public static int RequestSegmentLimit(bool playbackStarted,
            long presentedFrames, int framesPerSegment, int startupSegments,
            int totalSegments)
        {
            if (totalSegments <= 0) return 0;
            // Zero is the no-frame-buffer ablation: request the current segment
            // but never intentionally keep a future segment ahead of playback.
            if (startupSegments <= 0)
            {
                if (!playbackStarted) return Math.Min(totalSegments, 1);
                var currentUnbuffered = Math.Max(0, presentedFrames)
                                        / Math.Max(1, framesPerSegment);
                return (int)Math.Min(totalSegments, currentUnbuffered + 1);
            }
            var lead = startupSegments;
            if (!playbackStarted) return Math.Min(totalSegments, lead);
            var current = Math.Max(0, presentedFrames)
                          / Math.Max(1, framesPerSegment);
            return (int)Math.Min(totalSegments, current + lead + 1);
        }

        void MeshPresentationPosition(out int segment, out int frame)
        {
            var frames = Math.Max(1, streamConfig?.FramesPerSegment ?? 1);
            var totalFrames = Math.Max(1L,
                (long)(streamConfig?.TotalSegments ?? 1) * frames);
            var slot = Math.Min(totalFrames - 1, Math.Max(0, meshPresentationSlots));
            segment = (int)(slot / frames);
            frame = (int)(slot % frames);
        }

        int CurrentPresentationSegment()
        {
            var frames = Math.Max(1, streamConfig?.FramesPerSegment ?? 1);
            var segments = Math.Max(1, streamConfig?.TotalSegments ?? 1);
            return (int)Math.Min(segments - 1,
                Math.Max(0, meshPresentationSlots) / frames);
        }

        void RecordBandwidthPolicy(int segmentId, AbrSelection selection)
        {
            bandwidthPolicyBySegment[segmentId] = selection.Skipped
                .Where(item => item.Frozen
                               && item.Reason
                               == ObjectBuffer.BandwidthDeficitPolicyReason)
                .Select(item => item.ObjectName)
                .ToHashSet();
            // Segment zero can be selected during the same update in which the
            // startup clock is waiting. Permit the newly recorded decision to
            // replace an empty policy that was applied just before it arrived.
            if (segmentId == CurrentPresentationSegment())
                appliedBandwidthPolicySegment = -1;
        }

        void ApplyScheduledBandwidthPolicy(int presentationSegment)
        {
            if (abr == null || appliedBandwidthPolicySegment == presentationSegment) return;
            bandwidthPolicyBySegment.TryGetValue(presentationSegment, out var frozen);
            IEnumerable<string> frozenNames = frozen != null
                ? frozen : Array.Empty<string>();
            abr.Buffers.ApplyBandwidthDeficitPolicy(frozenNames);
            appliedBandwidthPolicySegment = presentationSegment;
            var frozenLabel = string.Join(",", frozenNames.OrderBy(name => name));
            Debug.Log($"Quest applied bandwidth policy segment {presentationSegment}: "
                      + $"frozen=[{frozenLabel}]");
            foreach (var stale in bandwidthPolicyBySegment.Keys
                         .Where(segment => segment < presentationSegment).ToArray())
                bandwidthPolicyBySegment.Remove(stale);
        }

        /// <summary>
        /// Builds the buffer manager for this run, converting the configured
        /// startup depth from segments into the seconds the manager works in.
        /// </summary>
        ObjectBufferManager CreateBufferManager()
        {
            if (!clientConfig.frameBufferEnabled)
            {
                Debug.Log("Quest startup frame buffer disabled: playback begins "
                          + "immediately and requests track the current segment");
                return new ObjectBufferManager(0, 0);
            }
            var segments = Math.Max(1, clientConfig.startupBufferSegments);
            var target = segments * streamConfig.SegmentDuration;
            // The grace fallback exists so a permanently missing object cannot
            // hold playback forever, but it must outlast the arrival of the
            // segments the target asks for or it starts playback at the old
            // one-segment depth and the target never takes effect. Requests are
            // paced one per interval, so the last of them cannot land earlier
            // than `segments` intervals in; one extra interval covers the
            // transfer itself.
            var grace = target + streamConfig.SegmentIntervalMs / 1000f;
            Debug.Log($"Quest startup buffer: {segments} segment(s) = {target:F1}s "
                      + $"(grace {grace:F1}s)");
            return new ObjectBufferManager(target, grace);
        }

        /// <summary>
        /// Layers the server's decode tuning over what the APK was built with.
        ///
        /// The knobs behind this are a throughput/CPU/memory trade with no
        /// settled answer yet, and the headset is not the machine anyone is
        /// sitting at, so they have to be changeable without a Unity rebuild.
        /// Anything the server omits keeps the client's own value.
        /// </summary>
        async Task ApplyDecodeTuning(CancellationToken token)
        {
            DecodeTuning tuning = null;
            try
            {
                tuning = await api.GetDecodeTuning(token);
            }
            catch (Exception error)
            {
                // An older server has no such route. Not worth failing a run
                // over: the client's own settings are a complete configuration.
                Debug.LogWarning($"Quest decode tuning unavailable, keeping built-in "
                                 + $"settings: {error.Message}");
            }
            benchmarkRequested = tuning?.RunBenchmark ?? false;
            if (tuning != null && !tuning.IsEmpty)
            {
                if (tuning.MaxVideoDecoders != null)
                    TextureChunkDecoder.ConfigureWorkers(tuning.MaxVideoDecoders.Value);
                if (tuning.VideoOperatingRate != null || tuning.VideoPriority != null)
                {
                    TextureChunkDecoder.ConfigureHints(
                        tuning.VideoOperatingRate ?? clientConfig.videoOperatingRate,
                        tuning.VideoPriority ?? clientConfig.videoPriority);
                }
                Debug.Log($"Quest decode tuning from server: {tuning}");
            }
            // Logged either way, so a run's log always states what it ran with
            // rather than only when something overrode it.
            Debug.Log($"Quest texture decode settings: {TextureChunkDecoder.DescribeSettings()}"
                      + $" (client config: {clientConfig.Provenance})");
        }

        async Task SegmentLoop(CancellationToken token)
        {
            var next = NowMs();
            while (currentSegment < streamConfig.TotalSegments && !token.IsCancellationRequested)
            {
                var requestLimit = RequestSegmentLimit(
                    abr?.Buffers.PlaybackStarted == true, meshPresentationSlots,
                    streamConfig.FramesPerSegment,
                    clientConfig.frameBufferEnabled
                        ? clientConfig.startupBufferSegments : 0,
                    streamConfig.TotalSegments);
                if (currentSegment >= requestLimit)
                {
                    await Task.Delay(25, token);
                    // The wait is playback pacing, not a late request tick. The
                    // newly eligible segment should launch immediately.
                    next = NowMs();
                    continue;
                }
                if (inFlightNetworkSegments
                    >= Math.Max(1, clientConfig.maxInflightSegments))
                {
                    // Backpressure is preferable to permanently skipping this
                    // source-time interval. If it ultimately arrives after its
                    // presentation slot, the renderer rejects it as stale.
                    await Task.Delay(25, token);
                    next = NowMs();
                    continue;
                }
                var delay = next - NowMs();
                if (delay > 1) await Task.Delay((int)delay, token);
                next += streamConfig.SegmentIntervalMs;
                await ProcessSegment(currentSegment++, token);
                if (next < NowMs())
                {
                    // Do not issue several logical segments back-to-back after
                    // a delayed Unity frame or HTTP continuation. Catch-up
                    // bursts immediately exhaust the two-transfer window and
                    // manufacture client-overload skips.
                    next = NowMs() + streamConfig.SegmentIntervalMs;
                    Debug.LogWarning("Quest segment clock resynchronized after a late tick");
                }
            }
        }

        async Task<StreamManifest> WaitForExactManifest(int segmentId,
            CancellationToken token, float? budgetMbps = null)
        {
            var deadline = NowMs() + 120_000;
            Exception lastError = null;
            while (NowMs() < deadline)
            {
                token.ThrowIfCancellationRequested();
                status = segmentId == 0 ? "Waiting for the initial ladder..."
                    : $"Waiting for exact segment {segmentId + 1}/{streamConfig.TotalSegments}...";
                try
                {
                    var exact = await api.GetManifest(segmentId, broadcastId, token, budgetMbps);
                    if (exact?.Segment == null || exact.Segment.T != segmentId)
                        throw new InvalidDataException(
                            $"requested manifest t={segmentId}, received t={exact?.Segment?.T}");
                    if (manifest == null || exact.Segment.T != manifest.Segment.T)
                    {
                        previousManifest = manifest;
                        manifest = exact;
                    }
                    else if (budgetMbps.HasValue) manifest = exact;
                    return exact;
                }
                catch (OperationCanceledException) when (token.IsCancellationRequested) { throw; }
                catch (Exception error)
                {
                    lastError = error;
                    await Task.Delay(250, token);
                }
            }
            throw new TimeoutException($"server did not publish exact manifest t={segmentId} "
                                       + $"within two minutes: {lastError?.Message}");
        }

        async Task WaitForInitialManifest(CancellationToken token) =>
            manifest = await WaitForExactManifest(0, token);

        async Task<double> SelectionBandwidthMbps(CancellationToken token)
        {
            if (!clientConfig.groundTruthBandwidthMode)
                return bandwidth.EstimatedMbps;
            var deadline = NowMs() + 5_000;
            Exception lastError = null;
            while (NowMs() < deadline)
            {
                token.ThrowIfCancellationRequested();
                try
                {
                    var sample = await api.GetGroundTruthBandwidth(broadcastId, token);
                    if (sample == null || sample.broadcastId != broadcastId
                        || sample.bandwidthMbps <= 0
                        || double.IsNaN(sample.bandwidthMbps)
                        || double.IsInfinity(sample.bandwidthMbps))
                        throw new InvalidDataException(
                            "ground-truth bandwidth endpoint returned an invalid sample");
                    lastSelectionBandwidthMbps = sample.bandwidthMbps;
                    Debug.Log($"Quest ground-truth bandwidth: "
                              + $"{sample.bandwidthMbps:F2} Mbps at trace "
                              + $"t={sample.elapsedSeconds:F3}s");
                    return sample.bandwidthMbps;
                }
                catch (OperationCanceledException) when (token.IsCancellationRequested) { throw; }
                catch (Exception error)
                {
                    lastError = error;
                    await Task.Delay(100, token);
                }
            }
            throw new TimeoutException(
                $"ground-truth bandwidth was unavailable for {broadcastId}: "
                + lastError?.Message);
        }

        async Task ProcessSegment(int segmentId, CancellationToken token)
        {
            var exactManifest = clientConfig.IsMeshReduce ? null : await WaitForExactManifest(segmentId, token);
            var stalls = abr.Buffers.TakeSegmentSnapshot();
            var selectionPose = OrbitSelectionPose();
            var selectionBandwidthMbps = await SelectionBandwidthMbps(token);
            var priorInflightSegments = Math.Max(0, inFlightNetworkSegments);
            lastSelectionBandwidthMbps = selectionBandwidthMbps;
            var safeMbps = RequestBudgetMbps(selectionBandwidthMbps, clientConfig.bandwidthSafetyFactor);
            var encodedRates = exactManifest?.BitrateSource == "encoded";
            // A cached legacy bootstrap menu can precede the first encoded-rate menu.
            var useEncodedBudget = encodedRates && reservations.Count == priorInflightSegments;
            var outstandingBytes = reservations.Sum(r => r.Remaining);
            var requestBudgetMbps = useEncodedBudget
                ? TransferReservation.AvailableMbps(safeMbps, outstandingBytes, streamConfig.SegmentDuration)
                : RequestBudgetMbps(selectionBandwidthMbps, clientConfig.bandwidthSafetyFactor, priorInflightSegments);
            if (priorInflightSegments > 0)
                Debug.Log($"Quest overlap budget segment {segmentId}: "
                          + $"{requestBudgetMbps:F1} Mbps with "
                          + $"{priorInflightSegments} prior transfer(s)");
            if (clientConfig.IsMeshReduce)
                exactManifest = await WaitForExactManifest(segmentId, token, requestBudgetMbps);
            if (exactManifest.Segment.T == stagedManifestT)
                throw new InvalidDataException($"refusing stale temporal manifest t={stagedManifestT}");
            var priorities = OrbitViewPriorities(exactManifest, selectionPose);
            var selection = clientConfig.IsMeshReduce
                ? abr.SelectMeshReduce(exactManifest, requestBudgetMbps, priorities)
                : abr.Select(exactManifest, requestBudgetMbps, priorities);
            presentationWeightsBySegment[segmentId] = selection.Weights.ToDictionary(
                pair => pair.Key, pair => pair.Value);
            var clientOverloadSkip = inFlightNetworkSegments >= clientConfig.maxInflightSegments;
            RecordBandwidthPolicy(segmentId, selection);
            if (!clientOverloadSkip) RecordSelections(selection);
            status = $"Streaming {broadcastId}\nDownloading segment {segmentId + 1}/{streamConfig.TotalSegments} "
                     + $"({selection.Combo.Count} object(s))";
            var viewpointJson = segmentId % streamConfig.UpdateIntervalSegments == 0
                ? OrbitViewpointJson(selectionPose) : null;
            var selectionJson = SelectionJson(segmentId, selection, stalls,
                exactManifest, selectionBandwidthMbps, requestBudgetMbps,
                priorInflightSegments,
                clientOverloadSkip);
            selectionJson["requestBudgetPolicy"] = useEncodedBudget ? "outstanding-bytes" : "transfer-count";
            selectionJson["safeSceneMbps"] = safeMbps;
            selectionJson["outstandingBytesAtSelection"] = outstandingBytes;
            await api.PostJson($"/api/segment/{segmentId}", new
            {
                broadcastId, segmentId, timestamp = ElapsedMs(), playbackTime,
                estimatedBandwidth = selectionBandwidthMbps,
                // What this client will actually spend. The ladder keeps its
                // published floor affordable against this, not against the raw
                // estimate, so the headroom does not push the scene into the
                // ABR's deficit path.
                bandwidthBudget = requestBudgetMbps,
                safeSceneMbps = safeMbps,
                outstandingBytesAtSelection = outstandingBytes,
                inflightSegmentsAtSelection = priorInflightSegments,
                isEmpty = false,
                viewpoint = viewpointJson, selection = selectionJson,
            }, token);
            segmentMetrics.Add(new JObject
            {
                ["segmentId"] = segmentId, ["timestamp"] = ElapsedMs(),
                ["manifestT"] = exactManifest.Segment.T,
                ["manifestSourceSegment"] = exactManifest.Segment.SourceSegment,
                ["playbackTime"] = playbackTime,
                ["selectedBitrate"] = clientOverloadSkip ? 0 : selection.TotalBitrate,
                ["budget"] = requestBudgetMbps,
                ["outstandingBytesAtSelection"] = outstandingBytes,
                ["inflightSegmentsAtSelection"] = priorInflightSegments,
                ["estimatedBandwidth"] = selectionBandwidthMbps,
                ["bandwidthEstimationMode"] = clientConfig.groundTruthBandwidthMode
                    ? "ground-truth-trace" : "causal-goodput",
                ["segmentStallDurationSec"] = stalls.TotalStallSeconds,
                ["frozenObjects"] = JArray.FromObject(selection.FrozenObjects),
            });
            if (clientOverloadSkip)
            {
                foreach (var name in selection.Combo.Keys) abr.Buffers.Get(name).Skip();
                Debug.LogWarning($"Quest skipped segment {segmentId}: "
                                 + $"{inFlightNetworkSegments} prior segment transfers are still active");
                return;
            }
            // Recorded only once the transfer is actually launched: a skipped
            // segment stages nothing, so the next one is entitled to this same
            // revision rather than waiting out the retries for nothing.
            stagedManifestT = exactManifest.Segment.T;
            inFlightNetworkSegments++;
            activeSegmentTasks++;
            var ledger = reservations;
            // Encoded rates exclude the 12-byte Draco bundle header and its frame offsets.
            var expected = (long)Math.Round(selection.TotalBitrate * 125000.0 * streamConfig.SegmentDuration)
                + selection.Combo.Count * (12L + 4L * streamConfig.FramesPerSegment);
            var reservation = encodedRates ? new TransferReservation(expected) : null;
            if (reservation != null) ledger.Add(reservation);
            var networkReleased = false;
            void ReleaseNetworkSlot()
            {
                if (networkReleased) return;
                networkReleased = true;
                if (reservation != null) ledger.Remove(reservation);
                inFlightNetworkSegments = Math.Max(0, inFlightNetworkSegments - 1);
            }
            _ = DownloadSegment(segmentId, selection, exactManifest,
                selectionBandwidthMbps, token,
                ReleaseNetworkSlot, reservation).ContinueWith(task =>
            {
                ReleaseNetworkSlot();
                activeSegmentTasks--;
                if (task.IsFaulted) Debug.LogException(task.Exception);
            }, mainThread);
        }

        JObject SelectionJson(int segmentId, AbrSelection selection, SegmentStallSnapshot stalls,
            StreamManifest sourceManifest, double selectionBandwidthMbps,
            float requestBudgetMbps,
            int priorInflightSegments, bool clientOverloadSkip = false)
        {
            var objects = new JObject();
            foreach (var pair in selection.Combo)
            {
                stalls.PerObject.TryGetValue(pair.Key, out var stall);
                sourceManifest.Objects.TryGetValue(pair.Key, out var sourceObject);
                ViewPriority view = null;
                selection.Viewpoints?.TryGetValue(pair.Key, out view);
                objects[pair.Key] = new JObject
                {
                    ["decision"] = clientOverloadSkip ? "skip" : "download",
                    ["reason"] = clientOverloadSkip ? "client-inflight-cap" : null,
                    ["recovery"] = selection.RecoveryTokens.ContainsKey(pair.Key),
                    ["warm"] = selection.WarmObjects.Contains(pair.Key),
                    ["repId"] = clientOverloadSkip ? null : pair.Value.Id,
                    ["manifestT"] = sourceManifest.Segment.T,
                    ["manifestSourceSegment"] = sourceManifest.Segment.SourceSegment,
                    ["sourceStartNumber"] = sourceObject?.StartNumber,
                    ["textureAssets"] = JArray.FromObject(
                        ManifestTextureAssets(pair.Value.Paths)),
                    ["geometryPattern"] = pair.Value.Paths.GeometryUrlPattern
                                          ?? pair.Value.Paths.GeometryDrcPattern,
                    ["weight"] = selection.Weights[pair.Key],
                    ["preparePriority"] = !clientConfig.objectSchedulingEnabled ? 0 : GeometryPreparationPriority(segmentId,
                        selection.Weights[pair.Key], abr.Buffers.Get(pair.Key).Level,
                        abr.Buffers.Get(pair.Key).HasPlayableContent)
                        + (selection.RecoveryTokens.ContainsKey(pair.Key)
                            ? 2_000_000.0 : 0),
                    ["bitrate"] = pair.Value.Predicted.BitrateMbps,
                    ["quality"] = clientConfig.IsMeshReduce ? JValue.CreateNull() : new JValue(pair.Value.Predicted.Quality),
                    ["bufferLevel"] = abr.Buffers.Get(pair.Key).Level,
                    ["bufferState"] = abr.Buffers.Get(pair.Key).State.ToString().ToUpperInvariant(),
                    ["segmentStallDurationSec"] = stall?.StallSeconds ?? 0,
                    ["inLiveFov"] = view == null ? null : view.LiveInFov,
                    ["liveDistanceMetres"] = view == null ? null : view.LiveDistance,
                    ["inPredictedFov"] = view == null ? null : view.InFov,
                    ["predictedDistanceMetres"] = view == null ? null : view.Distance,
                    ["viewCulled"] = view == null ? null : view.Culled,
                };
            }
            foreach (var skip in selection.Skipped)
            {
                ViewPriority view = null;
                selection.Viewpoints?.TryGetValue(skip.ObjectName, out view);
                objects[skip.ObjectName] = new JObject
                {
                    ["decision"] = skip.Frozen ? "freeze" : "skip", ["reason"] = skip.Reason,
                    ["weight"] = skip.Weight, ["repId"] = null, ["bitrate"] = 0,
                    ["bufferLevel"] = abr.Buffers.Get(skip.ObjectName).Level,
                    ["bufferState"] = abr.Buffers.Get(skip.ObjectName).State.ToString().ToUpperInvariant(),
                    ["inLiveFov"] = view == null ? null : view.LiveInFov,
                    ["liveDistanceMetres"] = view == null ? null : view.LiveDistance,
                    ["inPredictedFov"] = view == null ? null : view.InFov,
                    ["predictedDistanceMetres"] = view == null ? null : view.Distance,
                    ["viewCulled"] = view == null ? null : view.Culled,
                };
            }
            var starvedObjects = stalls.PerObject
                .Where(x => x.Value.IsStalling
                            && abr.Buffers.Get(x.Key).HasPlayableContent)
                .Select(x => x.Key).ToArray();
            var missingObjects = abr.Buffers.Buffers
                .Where(x => !x.Value.HasPlayableContent
                            && x.Value.State == ObjectPlaybackState.Missing)
                .Select(x => x.Key).ToArray();
            var frozenObjects = selection.FrozenObjects.Concat(starvedObjects)
                .Distinct().ToArray();
            return new JObject
            {
                ["segmentId"] = segmentId,
                ["manifestT"] = sourceManifest.Segment.T,
                ["manifestSourceSegment"] = sourceManifest.Segment.SourceSegment,
                ["manifestFrameCount"] = sourceManifest.Segment.FrameCount,
                ["bufferLevels"] = JObject.FromObject(abr.Buffers.Buffers.ToDictionary(x => x.Key, x => x.Value.Level)),
                ["minBufferLevel"] = abr.Buffers.MinimumLevel,
                ["bitrateBudget"] = requestBudgetMbps,
                ["inflightSegmentsAtSelection"] = priorInflightSegments,
                ["totalBitrate"] = clientOverloadSkip ? 0 : selection.TotalBitrate,
                ["totalQuality"] = clientConfig.IsMeshReduce ? JValue.CreateNull()
                    : new JValue(clientOverloadSkip ? 0 : selection.TotalQuality),
                ["algorithm"] = clientConfig.IsMeshReduce ? "meshreduce-scene-svm" : "mckp-realtime-quest",
                ["ablationVariant"] = clientConfig.ablationVariant,
                ["geometryTextureAdaptationEnabled"] =
                    clientConfig.geometryTextureAdaptationEnabled,
                ["globalAllocationEnabled"] = clientConfig.globalAllocationEnabled,
                ["objectSchedulingEnabled"] = clientConfig.objectSchedulingEnabled,
                ["fastSwitchingEnabled"] = clientConfig.fastSwitchingEnabled,
                ["frameBufferEnabled"] = clientConfig.frameBufferEnabled,
                ["estimatedBandwidth"] = selectionBandwidthMbps,
                ["bandwidthEstimationMode"] = clientConfig.groundTruthBandwidthMode
                    ? "ground-truth-trace" : "causal-goodput",
                ["playbackTime"] = playbackTime,
                ["segmentStallDurationSec"] = stalls.TotalStallSeconds,
                ["segmentStallEvents"] = stalls.TotalStallCount,
                ["missingCount"] = missingObjects.Length,
                ["missingObjects"] = JArray.FromObject(missingObjects),
                ["starvedCount"] = starvedObjects.Length,
                ["starvedObjects"] = JArray.FromObject(starvedObjects),
                ["clientOverloadSkip"] = clientOverloadSkip,
                ["deficit"] = selection.Deficit,
                ["frozenCount"] = frozenObjects.Length,
                ["frozenObjects"] = JArray.FromObject(frozenObjects),
                ["objects"] = objects,
            };
        }

        static string[] ManifestTextureAssets(RepresentationPaths paths)
        {
            if (paths?.TextureUrls?.Count > 0) return paths.TextureUrls.ToArray();
            if (paths?.TextureMp4s?.Count > 0) return paths.TextureMp4s.ToArray();
            var single = paths?.TextureUrl ?? paths?.TextureMp4;
            return string.IsNullOrWhiteSpace(single) ? Array.Empty<string>() : new[] { single };
        }

        void RecordSelections(AbrSelection selection)
        {
            foreach (var pair in selection.Combo)
            {
                Increment(totalBitrateCounts, pair.Key, pair.Value.Id);
                Increment(intervalBitrateCounts, pair.Key, pair.Value.Id);
            }
        }

        static void Increment(Dictionary<string, Dictionary<string, int>> target,
            string objectName, string repId)
        {
            if (!target.TryGetValue(objectName, out var reps))
                target[objectName] = reps = new Dictionary<string, int>();
            reps[repId] = reps.GetValueOrDefault(repId) + 1;
        }

        async Task DownloadSegment(int segmentId, AbrSelection selection,
            StreamManifest sourceManifest, double selectionBandwidthMbps,
            CancellationToken token,
            Action networkFinished, TransferReservation reservation)
        {
            var transferWatch = new Stopwatch();
            var estimatorActive = false;
            long downloadTimeMs = 0;
            long prepareTimeMs = 0;
            var stagedObjects = 0;
            var root = Path.Combine(Application.temporaryCachePath, "vs4d-segments", $"segment_{segmentId:D4}");
            Directory.CreateDirectory(root);
            var results = new List<ObjectDownload>();
            try
            {
                var jobs = new List<DownloadJob>();
                var geometryJobs = new List<DownloadJob>();
                foreach (var pair in selection.Combo)
                {
                    var objectData = sourceManifest.Objects[pair.Key];
                    var sourceObjectName = string.IsNullOrWhiteSpace(objectData.SourceObject)
                        ? pair.Key : objectData.SourceObject;
                    var objectRoot = Path.Combine(root, Safe(pair.Key), Safe(pair.Value.Id));
                    var textureUrls = MediaPaths.TextureUrls(clientConfig.serverUrl, pair.Value.Paths);
                    var geometryCacheKey = MediaPaths.GeometryCacheKey(
                        pair.Value, objectData.StartNumber);
                    var geometryCached = volumetric.HasGeometryCache(
                        sourceObjectName, geometryCacheKey);
                    var geometryPrefetch = geometryCached
                        ? volumetric.PrefetchGeometry(sourceObjectName, geometryCacheKey) : null;
                    var objectBuffer = abr.Buffers.Get(pair.Key);
                    var recoveryToken = selection.RecoveryTokens.TryGetValue(
                        pair.Key, out var selectedRecoveryToken)
                        ? selectedRecoveryToken : -1;
                    var warm = selection.WarmObjects.Contains(pair.Key);
                    var preparePriority = clientConfig.objectSchedulingEnabled
                        ? GeometryPreparationPriority(segmentId,
                            selection.Weights.GetValueOrDefault(pair.Key), objectBuffer.Level,
                            objectBuffer.HasPlayableContent)
                          + (recoveryToken >= 0 ? 2_000_000.0 : 0)
                        : 0;
                    var result = new ObjectDownload(pair.Key, sourceObjectName, pair.Value.Id,
                        objectData.StartNumber, streamConfig.FramesPerSegment, textureUrls.Count,
                        geometryCacheKey, geometryCached, geometryPrefetch, preparePriority,
                        recoveryToken, warm, sourceManifest.Segment.T,
                        sourceManifest.Segment.SourceSegment);
                    results.Add(result);
                    for (var textureIndex = 0; textureIndex < textureUrls.Count; textureIndex++)
                    {
                        jobs.Add(new DownloadJob(textureUrls[textureIndex],
                            Path.Combine(objectRoot, $"texture_part_{textureIndex:D2}.mp4"),
                            result, -textureIndex - 1));
                        result.RequestedFiles++;
                    }
                    // Keep requesting the original Draco payload even on a
                    // decoded-cache hit, but use one framed response instead
                    // of sixty small HTTP requests. The payload bytes are
                    // unchanged and the larger transfer can fill the link.
                    var bundleUrl = MediaPaths.GeometryBundleUrl(clientConfig.serverUrl,
                        pair.Value, objectData.StartNumber, streamConfig.FramesPerSegment);
                    var bundlePath = Path.Combine(objectRoot, "geometry.v4db");
                    geometryJobs.Add(new DownloadJob(bundleUrl, bundlePath, result,
                        frame: 0, geometryBundle: true));
                    result.RequestedFiles++;
                }
                var cacheStatus = volumetric.GeometryCacheStatus();
                var cachedLabels = results.Where(x => x.GeometryCacheHit)
                    .Select(x => $"{x.ObjectName}/{x.GeometryCacheKey}").ToArray();
                var missingLabels = results.Where(x => !x.GeometryCacheHit)
                    .Select(x => $"{x.ObjectName}/{x.GeometryCacheKey}").ToArray();
                Debug.Log($"Quest geometry cache segment {segmentId}: "
                          + $"hits={cachedLabels.Length}/{results.Count}, "
                          + $"cached=[{string.Join(",", cachedLabels)}], "
                          + $"uncached=[{string.Join(",", missingLabels)}], "
                          + cacheStatus.Summary);
                // Preserve atomic object readiness through the network stage as
                // well: request both texture and geometry for the most urgent
                // objects before low-weight objects. This is still uncapped and
                // every selected object remains in the concurrent work list.
                jobs.AddRange(geometryJobs);
                jobs = clientConfig.objectSchedulingEnabled
                    ? jobs.OrderByDescending(job => job.Result.PreparePriority)
                        .ThenBy(job => job.GeometryBundle ? 1 : 0).ToList()
                    : jobs.OrderBy(job => job.Result.ObjectName, StringComparer.Ordinal)
                        .ThenBy(job => job.GeometryBundle ? 1 : 0)
                        .ThenBy(job => job.Frame).ToList();
                // Measure HTTP transfer only. The old window ended after Draco
                // decoding, cache writes, and mesh staging, so CPU/storage time
                // was incorrectly reported as slow network throughput.
                if (!clientConfig.groundTruthBandwidthMode)
                {
                    bandwidth.DownloadStarted(NowMs());
                    estimatorActive = true;
                }
                transferWatch.Start();
                var downloadTasks = new List<Task>(jobs.Count);
                var tasksByObject = results.ToDictionary(x => x, _ => new List<Task>());
                var prepareTasksByObject = results.ToDictionary(x => x, _ => new List<Task>());
                foreach (var job in jobs)
                {
                    var downloadTask = DownloadOne(job);
                    downloadTasks.Add(downloadTask);
                    tasksByObject[job.Result].Add(downloadTask);
                    // Cached geometry is already being read ahead. Only its
                    // texture parts gate staging; geometry downloads continue
                    // as traffic/estimator input outside the critical path.
                    if (!job.Result.GeometryCacheHit || job.Frame < 0)
                        prepareTasksByObject[job.Result].Add(downloadTask);
                }

                // Start urgent objects first, then prepare all objects
                // concurrently. Shared decoder/cache semaphores enforce the
                // actual Quest capacity without multiplying per-object latency
                // into a nine-object segment backlog.
                var prepareOrder = clientConfig.objectSchedulingEnabled
                    ? results.OrderByDescending(result => result.PreparePriority).ToArray()
                    : results.OrderBy(result => result.ObjectName,
                        StringComparer.Ordinal).ToArray();
                var prepareTask = Task.WhenAll(prepareOrder.Select(PrepareOne));

                async Task<bool> PrepareOne(ObjectDownload result)
                {
                    if (result.GeometryCacheHit
                        && await result.GeometryPrefetch == null)
                    {
                        // The atomic cache normally makes this impossible,
                        // but corruption must fall back to the Draco bundle
                        // that is already downloading in parallel.
                        result.GeometryCacheHit = false;
                        result.GeometryPrefetch = null;
                        await Task.WhenAll(tasksByObject[result]);
                    }
                    else await Task.WhenAll(prepareTasksByObject[result]);
                    return await PrepareDownloadedObject(segmentId, result);
                }

                await Task.WhenAll(downloadTasks);
                transferWatch.Stop();
                downloadTimeMs = transferWatch.ElapsedMilliseconds;
                if (estimatorActive)
                {
                    // The achieved segment goodput has to reach the estimate in
                    // every mode. The startup probe measures an idle link; nine
                    // simultaneous objects do not achieve it, and pinning the
                    // budget at the probe made every segment ~2x oversized.
                    //
                    // fullBandwidthMode leaves the per-chunk callback off, so
                    // report the segment total in one lump; otherwise the bytes
                    // are already in. Either way this goes through the busy
                    // period rather than a per-segment window, which is what
                    // keeps it correct when two logical segments share the link
                    // - the case the old inFlightNetworkSegments <= 1 gate used
                    // to discard, and with it every congestion sample the run
                    // ever produced.
                    if (clientConfig.fullBandwidthMode)
                        bandwidth.BytesDelivered(results.Sum(x => x.Bytes));
                    bandwidth.DownloadFinished(NowMs(), streamConfig.SegmentIntervalMs);
                    estimatorActive = false;
                }
                networkFinished();
                Debug.Log($"Quest network segment {segmentId}: "
                          + $"{results.Sum(x => x.Bytes) / 1_000_000.0:F1} MB in "
                          + $"{downloadTimeMs} ms, selectionEstimate="
                          + $"{selectionBandwidthMbps:F1} Mbps");

                var prepared = await prepareTask;
                stagedObjects = prepared.Count(x => x);
                prepareTimeMs = results.Count == 0 ? 0 : results.Max(x => x.PrepareTimeMs);
                Debug.Log($"Quest priority prepare segment {segmentId}: "
                          + $"staged={stagedObjects}/{results.Count}, "
                          + $"slowestObject={prepareTimeMs} ms");

                async Task DownloadOne(DownloadJob job)
                {
                    await downloadGate.WaitAsync(token);
                    try
                    {
                        DownloadResult downloaded = null;
                        const int attempts = 4;
                        for (var attempt = 1; attempt <= attempts; attempt++)
                        {
                            try
                            {
                                downloaded = await api.Download(job.Url, job.Path,
                                    clientConfig.fullBandwidthMode
                                        || clientConfig.groundTruthBandwidthMode
                                        ? null : bandwidth.BytesDelivered, token,
                                    reservation == null ? (Action<Func<long>>)null
                                        : read => reservation.Progress(job, read));
                                break;
                            }
                            catch when (attempt < attempts)
                            {
                                await Task.Delay(250, token);
                            }
                        }
                        if (downloaded == null) throw new IOException($"download retries exhausted: {job.Url}");
                        reservation?.Completed(downloaded.Bytes);
                        job.Result.Bytes += downloaded.Bytes;
                        if (job.GeometryBundle) job.Result.GeometryBundlePath = downloaded.Path;
                        else job.Result.TexturePaths[-job.Frame - 1] = downloaded.Path;
                        job.Result.Successes++;
                    }
                    catch (Exception error) { Debug.LogWarning($"download {job.Url}: {error.Message}"); }
                    finally { downloadGate.Release(); }
                }
            }
            finally
            {
                networkFinished();
                if (estimatorActive)
                {
                    transferWatch.Stop();
                    downloadTimeMs = transferWatch.ElapsedMilliseconds;
                    bandwidth.DownloadFinished(NowMs(), streamConfig.SegmentIntervalMs);
                }
                var bytes = results.Sum(x => x.Bytes);
                var cacheStatus = volumetric.GeometryCacheStatus();
                var assetProvenance = new JObject();
                foreach (var pair in selection.Combo)
                {
                    sourceManifest.Objects.TryGetValue(pair.Key, out var sourceObject);
                    assetProvenance[pair.Key] = new JObject
                    {
                        ["representationId"] = pair.Value.Id,
                        ["sourceStartNumber"] = sourceObject?.StartNumber,
                        ["textureAssets"] = JArray.FromObject(
                            ManifestTextureAssets(pair.Value.Paths)),
                        ["geometryPattern"] = pair.Value.Paths.GeometryUrlPattern
                                              ?? pair.Value.Paths.GeometryDrcPattern,
                    };
                }
                try
                {
                    await api.PostJson($"/api/segment/{segmentId}/download-complete", new
                    {
                        broadcastId, segmentId, downloadTimeMs,
                        manifestT = sourceManifest.Segment.T,
                        manifestSourceSegment = sourceManifest.Segment.SourceSegment,
                        manifestFrameCount = sourceManifest.Segment.FrameCount,
                        assetProvenance,
                        downloadSizeBytes = bytes,
                        prepareTimeMs, stagedObjects, requestedObjects = results.Count,
                        measuredBandwidthMbps = downloadTimeMs > 0
                            ? bytes * 8.0 / downloadTimeMs / 1000.0 : 0,
                        estimatedBandwidth = selectionBandwidthMbps,
                        bandwidthEstimationMode = clientConfig.groundTruthBandwidthMode
                            ? "ground-truth-trace" : "causal-goodput",
                        geometryCacheHits = results.Count(x => x.GeometryCacheHit),
                        geometryCacheRequested = results.Count,
                        geometryCacheEntries = cacheStatus.EntryCount,
                        geometryCacheBytes = cacheStatus.CachedBytes,
                        geometryCacheMaxBytes = cacheStatus.MaximumBytes,
                        geometryCacheCached = results.Where(x => x.GeometryCacheHit)
                            .Select(x => $"{x.ObjectName}/{x.GeometryCacheKey}").ToArray(),
                        geometryCacheUncached = results.Where(x => !x.GeometryCacheHit)
                            .Select(x => $"{x.ObjectName}/{x.GeometryCacheKey}").ToArray(),
                        isLate = downloadTimeMs > streamConfig.SegmentIntervalMs,
                        usedFallback = false, cancelledAtPresentationBoundary = token.IsCancellationRequested,
                        timestamp = ElapsedMs(),
                    }, CancellationToken.None);
                }
                catch (Exception error)
                {
                    Debug.LogWarning($"download completion telemetry: {error.Message}");
                }
                // Recursive deletion of a segment's download tree is storage
                // work, not frame work; never do it on the Unity main thread.
                _ = Task.Run(() =>
                {
                    try { if (Directory.Exists(root)) Directory.Delete(root, true); }
                    catch (Exception error) { Debug.LogWarning($"temporary cleanup: {error.Message}"); }
                });
            }
        }

        async Task<bool> PrepareDownloadedObject(int segmentId, ObjectDownload result)
        {
            var watch = Stopwatch.StartNew();
            try
            {
                // Decoding reads byte arrays, so the bundle goes straight to
                // memory. Materializing sixty .drc files per object per segment
                // cost a write and a read back of every geometry frame.
                if (!result.GeometryCacheHit && !string.IsNullOrEmpty(result.GeometryBundlePath))
                    result.GeometryBundle = await Task.Run(() =>
                        GeometryBundle.ReadIndex(
                            result.GeometryBundlePath, result.GeometryFrameCount));
                var geometrySuccess = result.GeometryBundle?.FrameCount ?? 0;
                var ratio = result.GeometryFrameCount == 0
                    ? 0f : geometrySuccess / (float)result.GeometryFrameCount;
                var texturesComplete = result.TexturePaths.All(x => x != null);
                var deliveredRatio = result.RequestedFiles == 0
                    ? 1f : result.Successes / (float)result.RequestedFiles;
                result.Success = texturesComplete && (result.GeometryCacheHit
                    || (ratio >= 0.9f && deliveredRatio >= 0.9f));
                if (!result.Success)
                {
                    status = $"Download incomplete: {result.ObjectName} "
                             + $"({result.Successes}/{result.RequestedFiles} files)";
                    abr.Buffers.Get(result.ObjectName).Skip();
                    return false;
                }
                var textureCacheKey = MediaPaths.RepresentationCacheKey(
                    result.RepId, result.StartNumber);
                Debug.Log($"Quest preparing {result.ObjectName}/{result.RepId}: "
                          + $"priority={result.PreparePriority:F0}, "
                          + $"geometryCache={result.GeometryCacheHit}");
                var clip = await volumetric.Prepare(result.ObjectName,
                    result.SourceObjectName, result.RepId,
                    textureCacheKey, result.GeometryCacheKey,
                    result.GeometryBundle, result.TexturePaths, result.GeometryPrefetch,
                    result.PreparePriority, result.ManifestT,
                    result.ManifestSourceSegment, result.StartNumber);
                // Decoding is finished, so the bundle file is no longer needed.
                result.GeometryBundle = null;
                var buffer = abr.Buffers.Get(result.ObjectName);
                MeshPresentationPosition(out var presentationSegment,
                    out var presentationFrame);
                if (result.RecoveryToken >= 0
                    && (!buffer.IsRecoveryCurrent(result.RecoveryToken)
                        || segmentId < presentationSegment))
                {
                    volumetric.ReleaseTextureBytes(clip.Release());
                    buffer.Skip();
                    Debug.Log($"Quest discarded superseded recovery {result.ObjectName} "
                              + $"segment {segmentId}: presentation={presentationSegment}");
                    return false;
                }
                var staged = result.Warm && buffer.IsViewPolicyFrozen
                    ? await volumetric.StageWarmAsync(clip, segmentId)
                    : await volumetric.StageAsync(clip, segmentId);
                if (!staged)
                {
                    // The incoming segment never became atomically playable;
                    // retain the previously presented clip and do not claim
                    // buffer credit for it.
                    abr.Buffers.Get(result.ObjectName).Skip();
                    return false;
                }
                if (result.RecoveryToken >= 0)
                {
                    if (!clientConfig.fastSwitchingEnabled)
                    {
                        // The clip is ready, but this ablation forbids replacing
                        // the held visual mid-segment. PresentFrame clears the
                        // freeze at frame zero, where the ordinary commit path
                        // can activate this staged clip atomically.
                        lock (boundaryRecoveryGate)
                        {
                            if (!boundaryRecoveries.TryGetValue(segmentId, out var pending))
                                boundaryRecoveries[segmentId] = pending = new();
                            pending[result.ObjectName] = result.RecoveryToken;
                        }
                        Debug.Log($"Quest staged boundary-only recovery "
                                  + $"{result.ObjectName} segment {segmentId}");
                        return true;
                    }
                    // Requests deliberately run ahead of presentation. Keep a
                    // future recovery staged, but never replace the held object
                    // with future media. The per-frame recovery poll activates
                    // it if it is still the exact segment when its slot arrives.
                    MeshPresentationPosition(out presentationSegment,
                        out presentationFrame);
                    if (segmentId != presentationSegment)
                    {
                        Debug.Log($"Quest staged future recovery {result.ObjectName} "
                                  + $"segment {segmentId}; presentation is "
                                  + $"segment {presentationSegment}");
                        return true;
                    }
                    // The view freeze remains in force across download, decode,
                    // and staging. Prime the exact global frame, then recheck the
                    // generation before replacing the stale active clip.
                    var recoveryFrame = Math.Min(clip.FrameCount - 1,
                        Math.Max(0, presentationFrame));
                    var ready = await volumetric.PrimeRecoveredFrameAsync(
                        result.ObjectName, segmentId, recoveryFrame);
                    MeshPresentationPosition(out presentationSegment,
                        out presentationFrame);
                    recoveryFrame = Math.Min(clip.FrameCount - 1,
                        Math.Max(0, presentationFrame));
                    if (!ready || !buffer.IsRecoveryCurrent(result.RecoveryToken)
                        || segmentId != presentationSegment
                        || !await volumetric.PrimeRecoveredFrameAsync(
                            result.ObjectName, segmentId, recoveryFrame)
                        || !buffer.IsRecoveryCurrent(result.RecoveryToken)
                        || !volumetric.ActivateRecoveredFrame(
                            result.ObjectName, segmentId, recoveryFrame))
                    {
                        buffer.Skip();
                        Debug.LogWarning($"Quest recovery held {result.ObjectName} frozen: "
                                         + $"segment={segmentId} frame={recoveryFrame} "
                                         + "was not atomically ready/current");
                        return false;
                    }
                    var recoveryFrameInterval = streamConfig.SegmentDuration
                                                / streamConfig.FramesPerSegment;
                    var playableSeconds = Math.Max(recoveryFrameInterval,
                        (clip.FrameCount - recoveryFrame) * recoveryFrameInterval);
                    if (!buffer.CompleteViewRecovery(
                            result.RecoveryToken, playableSeconds))
                    {
                        buffer.Skip();
                        Debug.LogWarning($"Quest recovery token expired after staging "
                                         + $"{result.ObjectName} segment {segmentId}");
                        return false;
                    }
                    Debug.Log($"Quest resumed {result.ObjectName} atomically at "
                              + $"segment {segmentId} frame {recoveryFrame}, "
                              + $"buffer={playableSeconds:F2}s");
                }
                status = $"Streaming {broadcastId}\nLoaded {volumetric.VisualCount} object(s)";
                Debug.Log($"Quest staged {result.ObjectName}/{result.RepId}: "
                          + $"{clip.FrameCount} mesh frames, "
                          + $"textureChunks={clip.ChunkCount}, "
                          + $"textureMB={clip.TextureBytes / 1_000_000.0:F1}, "
                          + $"geometryMB={clip.GeometryBytes / 1_000_000.0:F1}, "
                          + $"preparePriority={result.PreparePriority:F0}");
                if (result.RecoveryToken < 0)
                    buffer.Add(streamConfig.SegmentDuration);
                return true;
            }
            catch (Exception error)
            {
                result.Success = false;
                status = $"Mesh prepare failed: {result.ObjectName}: {error.Message}";
                Debug.LogWarning($"prepare {result.ObjectName}/{result.RepId}: {error.Message}");
                return false;
            }
            finally
            {
                watch.Stop();
                result.PrepareTimeMs = watch.ElapsedMilliseconds;
            }
        }

        void PresentFrame(int dropped)
        {
            var slots = dropped + 1;
            var presentationSlot = meshPresentationSlots + slots - 1;
            var presentationSegment = (int)(presentationSlot
                / streamConfig.FramesPerSegment);
            var presentationFrame = (int)(presentationSlot
                % streamConfig.FramesPerSegment);
            ApplyScheduledBandwidthPolicy(presentationSegment);
            ApplyBoundaryRecoveries(presentationSegment, presentationFrame);
            var presented = clientConfig.IsMeshReduce
                ? volumetric.PresentScene(presentationSegment, presentationFrame,
                    streamConfig.FramesPerSegment, abr.Buffers.Buffers, clientConfig.sceneObjects)
                : volumetric.Present(presentationSegment, presentationFrame, abr.Buffers.Buffers);
            if (PastSessionDeadline) return;
            presentationWeightsBySegment.TryGetValue(presentationSegment, out var weights);
            var objectAdvances = presented.ToDictionary(
                pair => pair.Key, pair => pair.Value.State == "ok");
            var strictSceneAdvanced = meshObjectAdvance.Observe(objectAdvances, weights);
            var nonPolicyStall = presented.Values.Any(value =>
                value.State != "ok" && value.FreezeReason != "policy");
            meshRenderScheduleDroppedFrames += dropped;
            ObserveFirstWindowFrame(objectAdvances.Values.Any(value => value));
            meshPresentationQuality.Observe(strictSceneAdvanced,
                sessionWindow == null ? streamConfig.SegmentDuration / streamConfig.FramesPerSegment : 1 / sessionWindow.Fps, slots);
            var record = new JObject
            {
                ["sequence"] = sequence++, ["timestampMs"] = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds(),
                ["monotonicMs"] = NowMs(), ["elapsedMs"] = ElapsedMs(),
                ["clientFrameDeltaMs"] = Time.unscaledDeltaTime * 1000.0f,
                ["logicalSegmentId"] = presentationSegment,
                ["presentationSlot"] = sessionWindow == null ? presentationSlot : meshPresentationQuality.PresentedFrames - 1,
                ["presentationSlotsElapsed"] = slots,
                ["expectedSourceFrame"] = presentationSlot,
                ["playbackElapsedMs"] = meshPlaybackStartedMs < 0
                    ? (double?)null : ElapsedMs() - (sessionWindow?.StartMs ?? meshPlaybackStartedMs),
                ["nonPolicyStall"] = nonPolicyStall,
                ["strictSceneStall"] = !strictSceneAdvanced,
                ["repeatedPresentationSlots"] = strictSceneAdvanced ? dropped : slots,
                ["renderScheduleDroppedFramesBefore"] = dropped,
                ["sourceFrame"] = sourceFrame, ["droppedFramesBefore"] = dropped,
                ["camera"] = viewpoint.CurrentJson(), ["objects"] = JObject.FromObject(presented),
            };
            renderBatch.Add(record);
            if (renderBatch.Count >= 30)
            {
                var frames = renderBatch.ToArray();
                renderBatch.Clear();
                // UnityWebRequest has to be created and sent on the Unity main
                // thread. A plain ContinueWith runs on TaskScheduler.Default, so
                // every render-frame upload threw on a pool thread; the chain is
                // only awaited in Finish, so the faults stayed invisible and a
                // run killed before Finish lost the telemetry entirely. That is
                // why render_frames.jsonl was never written. Catching here keeps
                // the chain unfaulted so one failure cannot poison the rest.
                uploadChain = uploadChain.ContinueWith(async _ =>
                {
                    try
                    {
                        await api.PostJson("/api/render-frames",
                            new { broadcastId, frames }, cancellation.Token);
                    }
                    catch (OperationCanceledException) { }
                    catch (Exception error)
                    {
                        Debug.LogWarning($"render frame upload: {error.Message}");
                    }
                }, CancellationToken.None, TaskContinuationOptions.None, mainThread).Unwrap();
            }
        }

        void ApplyBoundaryRecoveries(int presentationSegment, int presentationFrame)
        {
            if (clientConfig.fastSwitchingEnabled || presentationFrame != 0) return;
            Dictionary<string, int> pending = null;
            lock (boundaryRecoveryGate)
            {
                if (boundaryRecoveries.TryGetValue(presentationSegment, out var found))
                    pending = new Dictionary<string, int>(found);
                foreach (var stale in boundaryRecoveries.Keys
                             .Where(segment => segment <= presentationSegment).ToArray())
                    boundaryRecoveries.Remove(stale);
            }
            if (pending == null) return;
            foreach (var pair in pending)
            {
                var buffer = abr.Buffers.Get(pair.Key);
                if (!volumetric.HasStagedClip(pair.Key, presentationSegment)
                    || !buffer.CompleteViewRecovery(
                        pair.Value, streamConfig.SegmentDuration)) continue;
                Debug.Log($"Quest boundary-resumed {pair.Key} at segment "
                          + $"{presentationSegment} frame 0");
            }
        }

        async Task BitrateReportLoop(CancellationToken token)
        {
            while (!token.IsCancellationRequested && currentSegment < streamConfig.TotalSegments)
            {
                await Task.Delay(2000, token);
                var snapshot = intervalBitrateCounts.ToDictionary(
                    pair => pair.Key, pair => new Dictionary<string, int>(pair.Value));
                intervalBitrateCounts.Clear();
                await api.PostJson("/api/bitrate-counts-interval", new
                {
                    segmentId = currentSegment, timestamp = ElapsedMs(), intervalMs = 2000,
                    countsPerObject = snapshot,
                    estimatedBandwidth = clientConfig.groundTruthBandwidthMode
                        ? lastSelectionBandwidthMbps : bandwidth.EstimatedMbps,
                }, token);
            }
        }

        async Task Finish(CancellationToken token)
        {
            // Stop producing run-scoped render/viewport rows before draining
            // their final batches, otherwise Update can append a partial old
            // broadcast batch while these awaits are in progress.
            streaming = false;
            QueueViewportTraceUpload(force: true);
            if (renderBatch.Count > 0)
            {
                var frames = renderBatch.ToArray(); renderBatch.Clear();
                await api.PostJson("/api/render-frames", new { broadcastId, frames }, token);
            }
            await uploadChain;
            var aggregateCounts = new Dictionary<string, int>();
            foreach (var objectCounts in totalBitrateCounts.Values)
            foreach (var pair in objectCounts)
                aggregateCounts[pair.Key] = aggregateCounts.GetValueOrDefault(pair.Key) + pair.Value;
            SampleMemory();
            var completedRecoveries = abr.Buffers.Buffers.Values.Sum(
                buffer => buffer.CompletedRecoveries);
            var totalRecoverySeconds = abr.Buffers.Buffers.Values.Sum(
                buffer => buffer.TotalRecoverySeconds);
            var longestRecoverySeconds = abr.Buffers.Buffers.Values
                .Select(buffer => buffer.LongestRecoverySeconds).DefaultIfEmpty(0).Max();
            await api.PostJson("/api/bitrate-counts-final", new
            {
                totalSegments = currentSegment,
                bitrateRequestCounts = aggregateCounts,
                bitrateRequestCountsPerObject = totalBitrateCounts,
            }, token);
            var meshDuration = sessionWindow?.DurationSeconds ?? meshPresentationSlots
                / Math.Max(1.0, streamConfig.FramesPerSegment / streamConfig.SegmentDuration);
            var meshSlots = meshPresentationQuality.PresentedFrames;
            var meshTarget = sessionWindow?.TargetSlots ?? (long)streamConfig.TotalSegments * streamConfig.FramesPerSegment;
            var metrics = new JObject
            {
                ["clientMode"] = "quest", ["broadcastId"] = broadcastId,
                ["clientConfiguration"] = JObject.FromObject(EffectiveClientConfiguration()),
                ["sessionCameraSamples"] = sessionCameraSamples,
                ["segments"] = JArray.FromObject(segmentMetrics),
                ["bitrateRequestCountsPerObject"] = JObject.FromObject(totalBitrateCounts),
                ["summary"] = new JObject
                {
                    ["metricSchemaVersion"] = 3,
                    ["playbackPolicy"] = ClockPlaybackPolicy,
                    ["sourceFps"] = streamConfig.FramesPerSegment
                                    / streamConfig.SegmentDuration,
                    ["totalSegments"] = currentSegment,
                    ["estimatedBandwidthFinal"] = clientConfig.groundTruthBandwidthMode
                        ? lastSelectionBandwidthMbps : bandwidth.EstimatedMbps,
                    ["framesPresented"] = meshSlots,
                    ["presentedFrames"] = meshSlots,
                    ["presentationCallbacks"] = sequence,
                    ["expectedPresentationFrames"] = meshTarget,
                    ["advancedFrames"] = meshObjectAdvance.StrictAdvancedFrames,
                    ["perObjectAdvancedFrames"] = JObject.FromObject(
                        meshObjectAdvance.AdvancedFrames),
                    ["repeatedFrames"] = meshPresentationQuality.RepeatedFrames,
                    ["unpresentedSourceFrames"] = meshPresentationQuality.RepeatedFrames,
                    ["renderScheduleDroppedFrames"] = meshRenderScheduleDroppedFrames,
                    ["droppedFrames"] = meshRenderScheduleDroppedFrames,
                    ["freezeCount"] = meshPresentationQuality.FreezeEvents,
                    ["freezeRatio"] = meshPresentationQuality.FreezeRatio,
                    ["freezeDurationSeconds"] = meshPresentationQuality.FreezeSeconds,
                    ["longestFreezeSeconds"] = meshPresentationQuality.LongestFreezeSeconds,
                    ["recoveryCount"] = completedRecoveries,
                    ["meanRecoverySeconds"] = completedRecoveries == 0 ? 0
                        : totalRecoverySeconds / completedRecoveries,
                    ["longestRecoverySeconds"] = longestRecoverySeconds,
                    ["perObjectRecovery"] = JObject.FromObject(
                        abr.Buffers.Buffers.ToDictionary(pair => pair.Key, pair => new
                        {
                            count = pair.Value.CompletedRecoveries,
                            totalSeconds = pair.Value.TotalRecoverySeconds,
                            meanSeconds = pair.Value.CompletedRecoveries == 0 ? 0
                                : pair.Value.TotalRecoverySeconds
                                  / pair.Value.CompletedRecoveries,
                            longestSeconds = pair.Value.LongestRecoverySeconds,
                        })),
                    ["peakUnityAllocatedBytes"] = peakUnityAllocatedBytes,
                    ["peakResidentTextureBytes"] = peakResidentTextureBytes,
                    ["plannedDurationSeconds"] = clientConfig.plannedDurationSeconds,
                    ["playbackDurationSeconds"] = meshDuration,
                    ["actualDurationSeconds"] = sessionWindow?.DurationSeconds ?? (meshPlaybackStartedMs < 0 ? 0
                        : Math.Max(0, (meshPlaybackEndedMs >= 0
                            ? meshPlaybackEndedMs : ElapsedMs()) - meshPlaybackStartedMs) / 1000.0),
                    ["sessionDurationSeconds"] = sessionWindow?.DurationSeconds ?? ElapsedMs() / 1000.0,
                    ["deadlineObservedMs"] = DeadlineObservedMs,
                    ["mediaError"] = windowError,
                    ["startupDelayMs"] = sessionWindow != null ? firstWindowFrameMs : meshPlaybackStartedMs,
                    ["achievedRenderFps"] = sequence / Math.Max(0.001, meshDuration),
                    ["presentationCallbackFps"] = sequence / Math.Max(0.001, meshDuration),
                    ["contentAdvanceFps"] = meshObjectAdvance.StrictAdvancedFrames / Math.Max(0.001, meshDuration),
                    ["perObjectAdvanceFps"] = JObject.FromObject(meshObjectAdvance.PerObjectFps(meshDuration)),
                    ["weightedContentAdvanceFps"] = meshObjectAdvance.WeightedFps(meshDuration),
                    ["weightedAdvancedFrames"] = meshObjectAdvance.WeightedAdvancedFrames,
                    ["weightingPolicy"] = clientConfig.IsMeshReduce ? "uniform-object-v1"
                        : "manifest-viewpoint-weight-normalized-per-callback-v1",
                    ["applicationPauseCount"] = applicationPauseCount,
                    ["completed"] = meshSlots >= meshTarget,
                    ["completionReason"] = sessionWindow == null ? "completed fixed source-time presentation window" : "session deadline reached",
                    ["viewportPredictionEnabled"] = clientConfig.viewportPredictionEnabled,
                    ["viewportHistoryWindowSec"] = clientConfig.viewportHistoryWindowSec,
                    ["viewportPredictionWindowSec"] = clientConfig.viewportPredictionWindowSec,
                    // What the pre-stream look-around actually chose. Without
                    // these the trace's prediction error cannot be interpreted,
                    // because the predictor is no longer the same across runs.
                    ["viewportTunedHistoryWindowSec"] = viewpointPredictor?.HistoryWindowSeconds,
                    ["viewportTunedDamping"] = viewpointPredictor?.Damping,
                    ["viewportTuning"] = viewpointTuningSummary,
                    ["viewportTraceFile"] = viewportTrace?.CsvPath,
                    ["viewportSamples"] = viewportTrace?.Rows ?? 0,
                    ["viewportServerEvaluationUrl"] = string.IsNullOrEmpty(broadcastId)
                        ? null : $"/viewport-evaluation/{broadcastId}",
                    ["orbitViewCullingEnabled"] = clientConfig.orbitViewCullingEnabled,
                    ["orbitCullMaxDistanceMetres"] = clientConfig.orbitCullMaxDistanceMetres,
                    ["orbitCullFovMarginDegrees"] = clientConfig.orbitCullFovMarginDegrees,
                    // Recorded so an A/B over startup buffer depth is readable
                    // from the results file alone.
                    ["startupBufferSegments"] = clientConfig.frameBufferEnabled
                        ? Math.Max(1, clientConfig.startupBufferSegments) : 0,
                    ["ablationVariant"] = clientConfig.ablationVariant,
                    ["geometryTextureAdaptationEnabled"] =
                        clientConfig.geometryTextureAdaptationEnabled,
                    ["globalAllocationEnabled"] = clientConfig.globalAllocationEnabled,
                    ["objectSchedulingEnabled"] = clientConfig.objectSchedulingEnabled,
                    ["fastSwitchingEnabled"] = clientConfig.fastSwitchingEnabled,
                    ["frameBufferEnabled"] = clientConfig.frameBufferEnabled,
                }
            };
            if (viewportTrace != null
                && viewportTrace.TryGetMeanAbsoluteError(
                    out var positionMae, out var yawMae))
            {
                ((JObject)metrics["summary"])["viewportMaePositionMetres"] = positionMae;
                ((JObject)metrics["summary"])["viewportMaeYawDegrees"] = yawMae;
                Debug.Log($"Quest viewport prediction MAE at "
                          + $"{clientConfig.viewportPredictionWindowSec}s lead: "
                          + $"position {positionMae:F3} m, yaw {yawMae:F2} deg");
            }
            viewportTrace?.Flush();
            await api.PostJson("/api/results", metrics, token);
            var results = Path.Combine(Application.persistentDataPath, "results");
            Directory.CreateDirectory(results);
            File.WriteAllText(Path.Combine(results, $"{broadcastId}.json"), metrics.ToString(Formatting.Indented));
            running = false;
            volumetric.ClearPresentedObjects();
            foreach (var name in clientConfig.sceneObjects ?? Array.Empty<string>())
                startupEnvironment?.HidePreview(name);
            BeginQuestionnaire();
            status = $"Completed {currentSegment} segments";
        }

        void SampleMemory()
        {
            peakUnityAllocatedBytes = Math.Max(
                peakUnityAllocatedBytes, Profiler.GetTotalAllocatedMemoryLong());
            peakResidentTextureBytes = Math.Max(
                peakResidentTextureBytes, volumetric?.ResidentTextureBytes ?? 0);
        }

        void OnApplicationPause(bool paused)
        {
            // Quest invokes this when the proximity sensor puts the headset to
            // sleep and when a system surface temporarily takes focus. Those
            // are suspensions, not user requests to abandon a 90-segment run.
            // Cancelling here used to leave the final rendered meshes visible
            // while permanently stopping the segment clock and every download,
            // which looked like a reproducible stream failure after the
            // headset's short auto-sleep delay.
            Debug.LogWarning($"Quest lifecycle: application pause={paused}; "
                             + $"running={running} streaming={streaming} "
                             + $"nextSegment={currentSegment}");
            if (paused && running) applicationPauseCount++;
            if (!paused)
            {
                // Do not fit a motion line across time spent asleep.
                viewpointPredictor?.Reset();
                nextViewportSampleTime = 0;
                OpenViewportTrace();
                if (running && streaming)
                    status = $"Streaming {broadcastId}\nResumed after headset pause";
                return;
            }
            // TCP baseline senders have their own connection clocks and cannot
            // be resumed reliably after Android suspends the socket. Preserve
            // their established stop-on-pause behavior; this recovery is for
            // the HTTP ORBIT mesh pipeline whose segment clock can re-anchor.
            if (clientConfig?.IsBaseline == true && sessionWindow == null)
            {
                if (!running) return;
                cancellation?.Cancel();
                baselineClient?.Dispose();
                baselineClient = null;
                vegaPlayer?.Dispose();
                vegaPlayer = null;
                nevoPlayer?.Dispose();
                nevoPlayer = null;
                streaming = false;
                running = false;
                status = Flatscreen ? "Run stopped after pause. Tap START STREAM for a new broadcast."
                    : "Run stopped after headset pause. Press A for a new broadcast.";
                return;
            }
            // Keep the broadcast, media requests, and trace alive. Unity stops
            // Update while suspended; on resume SegmentLoop's late-tick guard
            // advances once and re-anchors its clock instead of issuing a burst.
            viewportTrace?.Flush();
            if (running)
                status = "Streaming suspended while headset is paused...";
        }

        void OnDestroy()
        {
            Application.onBeforeRender -= ApplyOfflineTrajectory;
            logRelay?.Unsubscribe();
            cancellation?.Cancel();
            viewportTrace?.Dispose();
            viewportTrace = null;
            baselineClient?.Dispose();
            vegaPlayer?.Dispose();
            vegaPlayer = null;
            nevoPlayer?.Dispose();
            nevoPlayer = null;
            startAction?.Disable();
            startAction?.Dispose();
            editUrlAction?.Disable();
            editUrlAction?.Dispose();
            cycleSkyboxAction?.Disable();
            cycleSkyboxAction?.Dispose();
            warmupAction?.Disable();
            warmupAction?.Dispose();
            if (hudFontMaterial != null) Destroy(hudFontMaterial);
            questionnairePanel?.Hide();
            warmupCancellation?.Cancel();
        }

        object ClientStudyMetadata() => new
        {
            applicationVersion = Application.version,
            buildGuid = Application.buildGUID,
            unityVersion = Application.unityVersion,
            platform = Application.platform.ToString(),
            deviceModel = SystemInfo.deviceModel,
            operatingSystem = SystemInfo.operatingSystem,
            processorCount = SystemInfo.processorCount,
            systemMemoryMb = SystemInfo.systemMemorySize,
            graphicsDevice = SystemInfo.graphicsDeviceName,
            graphicsApi = SystemInfo.graphicsDeviceType.ToString(),
            graphicsMemoryMb = SystemInfo.graphicsMemorySize,
        };

        object EffectiveClientConfiguration() => new
        {
            pipeline = clientConfig.NormalizedPipeline,
            sessionWindowFps = clientConfig.sessionWindowFps,
            baselinePort = clientConfig.IsBaseline ? clientConfig.baselinePort : 0,
            baselineAbrBandwidthMbps = clientConfig.baselineAbrBandwidthMbps,
            pointSplatSize = clientConfig.pointSplatSize,
            maxBaselineReceiveBufferBytes = clientConfig.maxBaselineReceiveBufferBytes,
            textureMemoryBudgetMb = clientConfig.textureMemoryBudgetMb,
            geometryWindowFrames = clientConfig.geometryWindowFrames,
            textureChunkLeadFrames = clientConfig.textureChunkLeadFrames,
            downloadConcurrency = clientConfig.downloadConcurrency,
            maxInflightSegments = clientConfig.maxInflightSegments,
            startupBufferSegments = clientConfig.startupBufferSegments,
            initialBandwidthMbps = clientConfig.initialBandwidthMbps,
            bandwidthProbeMb = clientConfig.bandwidthProbeMb,
            fullBandwidthMode = clientConfig.fullBandwidthMode,
            groundTruthBandwidthMode = clientConfig.groundTruthBandwidthMode,
            ablationVariant = clientConfig.ablationVariant,
            geometryTextureAdaptationEnabled =
                clientConfig.geometryTextureAdaptationEnabled,
            globalAllocationEnabled = clientConfig.globalAllocationEnabled,
            objectSchedulingEnabled = clientConfig.objectSchedulingEnabled,
            fastSwitchingEnabled = clientConfig.fastSwitchingEnabled,
            frameBufferEnabled = clientConfig.frameBufferEnabled,
            bandwidthSafetyFactor = clientConfig.bandwidthSafetyFactor,
            maxVideoDecoders = clientConfig.maxVideoDecoders,
            geometryDecoderThreads = clientConfig.geometryDecoderThreads,
            videoOperatingRate = clientConfig.videoOperatingRate,
            videoPriority = clientConfig.videoPriority,
            worldScale = clientConfig.worldScale,
            geometryScale = clientConfig.geometryScale,
            viewportPredictionEnabled = clientConfig.viewportPredictionEnabled,
            viewportHistoryWindowSec = clientConfig.viewportHistoryWindowSec,
            viewportPredictionWindowSec = clientConfig.viewportPredictionWindowSec,
            viewportSampleRateHz = clientConfig.viewportSampleRateHz,
            viewportTraceEnabled = clientConfig.viewportTraceEnabled,
            orbitViewCullingEnabled = clientConfig.orbitViewCullingEnabled,
            orbitCullMaxDistanceMetres = clientConfig.orbitCullMaxDistanceMetres,
            orbitCullFovMarginDegrees = clientConfig.orbitCullFovMarginDegrees,
            offlineBenchmarkMode = clientConfig.offlineBenchmarkMode,
            visualBaselineStreamingMode = clientConfig.visualBaselineStreamingMode,
            offlineTrajectoryBroadcastId = clientConfig.offlineTrajectoryBroadcastId,
            displayMode = clientConfig.NormalizedDisplayMode,
            flatscreen = Flatscreen,
        };

        static string Safe(string value) => new(value.Select(c => char.IsLetterOrDigit(c) || "._-".Contains(c) ? c : '-').ToArray());
        static double NowMs() => Time.realtimeSinceStartupAsDouble * 1000.0;
        double ElapsedMs() => NowMs() - startedAtMs;

        sealed class DownloadJob
        {
            public readonly string Url, Path;
            public readonly ObjectDownload Result;
            public readonly int Frame;
            public readonly bool GeometryBundle;
            public DownloadJob(string url, string path, ObjectDownload result, int frame,
                bool geometryBundle = false)
            {
                Url = url; Path = path; Result = result; Frame = frame;
                GeometryBundle = geometryBundle;
            }
        }

        sealed class ObjectDownload
        {
            public readonly string ObjectName, SourceObjectName, RepId;
            public readonly int StartNumber;
            public readonly int ManifestT, ManifestSourceSegment;
            public readonly string GeometryCacheKey;
            public string GeometryBundlePath;
            public bool GeometryCacheHit;
            public Task<GeometryFrameReader> GeometryPrefetch;
            public readonly double PreparePriority;
            public readonly int GeometryFrameCount;
            public readonly int RecoveryToken;
            public readonly bool Warm;
            public GeometryBundleIndex GeometryBundle;
            public readonly string[] TexturePaths;
            public long Bytes, PrepareTimeMs;
            public int Successes, RequestedFiles; public bool Success;
            public ObjectDownload(string name, string sourceName, string rep,
                int startNumber, int frames,
                int textureParts, string geometryCacheKey, bool geometryCacheHit,
                Task<GeometryFrameReader> geometryPrefetch, double preparePriority,
                int recoveryToken = -1, bool warm = false,
                int manifestT = -1, int manifestSourceSegment = -1)
            {
                ObjectName = name;
                SourceObjectName = sourceName;
                RepId = rep;
                StartNumber = startNumber;
                ManifestT = manifestT;
                ManifestSourceSegment = manifestSourceSegment;
                GeometryCacheKey = geometryCacheKey;
                GeometryCacheHit = geometryCacheHit;
                GeometryPrefetch = geometryPrefetch;
                PreparePriority = preparePriority;
                RecoveryToken = recoveryToken;
                Warm = warm;
                GeometryFrameCount = frames;
                TexturePaths = new string[textureParts];
            }
        }

    }
}
