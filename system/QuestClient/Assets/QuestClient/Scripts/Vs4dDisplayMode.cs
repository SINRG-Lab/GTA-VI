using UnityEngine;
using UnityEngine.XR;

namespace Vs4d.Quest
{
    /// <summary>
    /// The single owner of "is this run VR or flat-screen", so the locomotion,
    /// the startup gate, the HUD, and the questionnaire cannot disagree about
    /// it. Everything that branches on the display reads this component.
    ///
    /// The answer deliberately is not available on the first frame in "auto":
    /// see <see cref="QuestClientConfig.ResolveFlatscreen"/>. Consumers must
    /// therefore treat "not yet resolved" as "keep waiting" rather than as XR.
    /// Once resolved the choice is frozen for the process, because switching
    /// pose sources part-way through a run would re-anchor the dataset.
    /// </summary>
    public sealed class Vs4dDisplayMode : MonoBehaviour
    {
        /// <summary>
        /// How long "auto" waits for an XR device before it settles on the
        /// flat-screen client. OpenXR on Quest reports an active device within
        /// a few frames; a phone never will, and pays this once at startup.
        /// </summary>
        public const float AutoDetectGraceSeconds = 2f;

        string configured = "auto";
        float deadline;

        public bool Resolved { get; private set; }
        public bool Flatscreen { get; private set; }

        /// <summary>True only once the mode is known and is flat-screen.</summary>
        public bool FlatscreenActive => Resolved && Flatscreen;

        public void Initialize(string displayMode)
        {
            configured = QuestClientConfig.NormalizeDisplayMode(displayMode);
            deadline = Time.unscaledTime + AutoDetectGraceSeconds;
            Evaluate();
        }

        void Update()
        {
            if (!Resolved) Evaluate();
        }

        void Evaluate()
        {
            var xrDeviceActive = XRSettings.isDeviceActive;
            var graceElapsed = Time.unscaledTime >= deadline;
            if (configured == "auto" && !xrDeviceActive && !graceElapsed) return;
            Flatscreen = QuestClientConfig.ResolveFlatscreen(configured,
                xrDeviceActive, graceElapsed);
            Resolved = true;
            if (Flatscreen) ApplyFlatscreenDisplayPolicy();
            // Auto-detecting flat-screen on a headset would silently disable
            // head tracking, so that case warns rather than logs: the run's
            // client_log.jsonl is the only renderer-side view an operator has.
            var message = $"Quest display mode: {(Flatscreen ? "flat-screen" : "XR")} "
                          + $"(configured '{configured}', XR device active {xrDeviceActive})";
            if (Flatscreen && configured == "auto") Debug.LogWarning(message);
            else Debug.Log(message);
        }

        /// <summary>
        /// Two things a headset gets for free and a phone does not.
        ///
        /// The screen must not sleep: Android would blank it part-way through a
        /// run and the app loses focus, which the client treats as a suspension.
        /// And rendering must not run free: the bootstrap turns vSync off for
        /// the Quest compositor, which on a phone means an idle startup scene
        /// rendering flat out and thermally throttling the decoder before the
        /// first segment is even requested. The display refresh rate is the same
        /// ceiling the compositor imposes in XR.
        /// </summary>
        static void ApplyFlatscreenDisplayPolicy()
        {
            Screen.sleepTimeout = SleepTimeout.NeverSleep;
            var refreshRate = Screen.currentResolution.refreshRateRatio.value;
            var target = refreshRate > 1 ? Mathf.RoundToInt((float)refreshRate) : 60;
            Application.targetFrameRate = target;
            Debug.Log("Quest flat-screen display policy: never sleep, "
                      + $"render capped at {target} fps");
        }
    }
}
