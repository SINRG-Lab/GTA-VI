using System;
using System.Collections.Generic;
using System.Linq;
using TMPro;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem;
using UnityEngine.InputSystem.XR;
using UnityEngine.UI;
using UnityEngine.XR.Interaction.Toolkit;
using UnityEngine.XR.Interaction.Toolkit.Inputs.Readers;
using UnityEngine.XR.Interaction.Toolkit.Interactors;
using UnityEngine.XR.Interaction.Toolkit.Interactors.Visuals;
using UnityEngine.XR.Interaction.Toolkit.UI;

namespace Vs4d.Quest
{
    /// <summary>
    /// Two-page, world-space Quest questionnaire. It uses normal Unity UI
    /// controls driven by XR Interaction Toolkit's native tracked-device UI
    /// event pipeline and the OpenXR right-controller aim pose.
    /// </summary>
    public sealed class QuestQuestionnairePanel : MonoBehaviour
    {
        public sealed class ResponseTiming
        {
            public double TotalSeconds;
            public double RatingsPageSeconds;
            public double ArtifactsPageSeconds;
            public int RatingSelections;
            public int ArtifactSelections;
        }
        // Render at higher pixel density, then scale back to the same physical
        // size. This keeps dynamic text and curved edges clean on Quest 3.
        const float UiScale = 2.5f;
        const float PhysicalScale = 1.25f;
        public const int MaximumArtifactSelections = 2;
        const string ArtifactSelectionPrompt =
            "Select up to TWO most severe issues. Choose None if nothing applied.";
        static readonly Vector2 CanvasSize = new(1400, 900);

        public static readonly (string id, string label)[] ArtifactOptions =
        {
            ("surface_geometry_degradation", "Blurry surfaces or blocky / 'melted' body shapes"),
            ("missing_parts", "Holes or missing parts of a person"),
            ("quality_flicker", "Flickering or popping between quality levels"),
            ("freezing", "Freezing or a person standing still / disappearing"),
            ("mixed_quality_parts", "Different parts of the same performer showed different quality"),
            ("client_low_fps", "Low frame rate or the whole view stuttering / getting stuck"),
            ("view_dependent_degradation", "Quality got worse when I moved closer or changed angle"),
            ("none", "None of the above"),
        };

        static readonly string[] QuestionLabels =
        {
            "<b>C1  VISUAL QUALITY</b>\nHow sharp, detailed, and accurate were the colors on the performers' surfaces?",
            "<b>C2  GEOMETRY & DEPTH FIDELITY</b>\nHow solid, complete, and correctly shaped did performers look as you moved around them?",
            "<b>C3  TEMPORAL SMOOTHNESS</b>\nHow smooth was playback—without freezing, stuttering, or visible jumps in quality?",
            "<b>C4  OVERALL EXPERIENCE</b>\nOverall, how would you rate your experience watching this clip?",
        };

        static readonly Color PanelColor = new(0.018f, 0.026f, 0.052f, 0.985f);
        static readonly Color CardColor = new(0.065f, 0.085f, 0.135f, 1f);
        static readonly Color SelectedColor = new(0.08f, 0.46f, 0.68f, 1f);
        static readonly Color GoldColor = new(1f, 0.72f, 0.16f, 1f);
        static readonly Color PrimaryColor = new(0.12f, 0.42f, 0.82f, 1f);
        static readonly Color DisabledColor = new(0.16f, 0.18f, 0.23f, 1f);

        sealed class HitTarget
        {
            public RectTransform Rect;
            public Image Background;
            public Button Button;
            public Func<Color> BaseColor;
            public Func<bool> CanInteract;
        }

        Camera xrCamera;
        bool flatPointer;
        RectTransform canvasRect;
        GameObject pageRatings;
        GameObject pageArtifacts;
        GameObject rightControllerRay;
        XRUIInputModule xrInputModule;
        XRRayInteractor uiRayInteractor;
        TMP_FontAsset questionnaireFont;
        Material laserMaterial;
        Material questionnaireFontMaterial;
        Material reticleMaterial;
        Texture2D roundedTexture;
        Texture2D ratingStarTexture;
        Texture2D reticleTexture;
        Sprite roundedSprite;
        Sprite ratingStarSprite;
        TMP_Text titleRatings;
        TMP_Text titleArtifacts;
        TMP_Text feedbackRatings;
        TMP_Text feedbackArtifacts;
        TMP_Text submitText;
        readonly List<HitTarget> targets = new();
        readonly List<BaseInputModule> suspendedInputModules = new();
        readonly int[] ratings = new int[4];
        readonly HashSet<string> artifacts = new();
        readonly Image[,] starIcons = new Image[4, 5];
        readonly QuestUiIconGraphic[] artifactMarks = new QuestUiIconGraphic[ArtifactOptions.Length];
        Action<int[], string[], ResponseTiming> submit;
        bool built;
        bool submitting;
        double shownAt;
        double artifactsFirstShownAt = -1;
        int ratingSelections;
        int artifactSelections;

        public bool Active { get; private set; }

        public void Initialize(Camera camera)
        {
            xrCamera = camera;
        }

        /// <summary>
        /// Builds the panel for a known display. The pointer plumbing differs
        /// between a tracked controller ray and a screen-space touch, so this
        /// waits for the resolved display mode - still at startup, long before
        /// a run can end, so the first questionnaire does not pay the cost.
        /// </summary>
        public void Prepare(bool flatscreenPointer)
        {
            flatPointer = flatscreenPointer;
            if (!built) Build();
            Hide();
        }

        public void Show(string method, string scene,
            Action<int[], string[], ResponseTiming> onSubmit)
        {
            if (!built) Build();
            Array.Clear(ratings, 0, ratings.Length);
            artifacts.Clear();
            submitting = false;
            shownAt = Time.realtimeSinceStartupAsDouble;
            artifactsFirstShownAt = -1;
            ratingSelections = 0;
            artifactSelections = 0;
            submit = onSubmit;
            var context = $"METHOD {(string.IsNullOrWhiteSpace(method) ? "-" : method)}"
                          + $"   •   {(string.IsNullOrWhiteSpace(scene) ? "SCENE" : scene.ToUpperInvariant())}";
            var contextSize = Mathf.RoundToInt(28 * UiScale);
            titleRatings.text = $"RATE THIS CLIP\n<size={contextSize}>{context}</size>";
            titleArtifacts.text = $"WHAT DID YOU NOTICE?\n<size={contextSize}>{context}</size>";
            feedbackRatings.text = "Select one to five stars for every row.";
            feedbackArtifacts.text = ArtifactSelectionPrompt;
            pageRatings.SetActive(true);
            pageArtifacts.SetActive(false);
            canvasRect.gameObject.SetActive(true);
            if (!flatPointer)
            {
                foreach (var module in suspendedInputModules)
                    if (module != null) module.enabled = false;
                xrInputModule.enabled = true;
                rightControllerRay.SetActive(true);
                xrInputModule.RegisterInteractor(uiRayInteractor);
            }
            Active = true;
            RefreshVisuals();
        }

        public void Hide()
        {
            Active = false;
            if (canvasRect != null) canvasRect.gameObject.SetActive(false);
            if (xrInputModule != null && uiRayInteractor != null)
                xrInputModule.UnregisterInteractor(uiRayInteractor);
            if (rightControllerRay != null) rightControllerRay.SetActive(false);
            if (xrInputModule != null) xrInputModule.enabled = false;
            foreach (var module in suspendedInputModules)
                if (module != null) module.enabled = true;
        }

        public void SetSubmitting()
        {
            submitting = true;
            feedbackArtifacts.text = "Saving questionnaire...";
            RefreshVisuals();
        }

        public void SetError(string message)
        {
            submitting = false;
            feedbackArtifacts.text = $"Could not save: {message}\n"
                                     + (flatPointer ? "Tap Submit to retry."
                                         : "Point at Submit and pull the trigger to retry.");
            RefreshVisuals();
        }

        void Build()
        {
            built = true;
            var canvasObject = new GameObject("Quest Questionnaire UI",
                typeof(RectTransform), typeof(Canvas), typeof(CanvasScaler));
            var uiLayer = LayerMask.NameToLayer("UI");
            canvasObject.layer = uiLayer >= 0 ? uiLayer : 0;
            canvasObject.transform.SetParent(xrCamera.transform, false);
            // The Quest placement leaves the panel at half a phone's screen
            // height, where 25 pt body text is unreadable, so flat-screen brings
            // it close enough to fill the view.
            canvasObject.transform.localPosition = flatPointer
                ? new Vector3(0, 0, 1.05f)
                : new Vector3(0, -0.14f, 2.05f);
            // A canvas in front of the camera is readable at identity rotation.
            // The old 180-degree Y rotation mirrored all labels in the headset.
            canvasObject.transform.localRotation = Quaternion.identity;
            canvasObject.transform.localScale = Vector3.one
                                                * (0.001f * PhysicalScale / UiScale);
            canvasRect = canvasObject.GetComponent<RectTransform>();
            canvasRect.sizeDelta = Scale(CanvasSize);
            var canvas = canvasObject.GetComponent<Canvas>();
            canvas.renderMode = RenderMode.WorldSpace;
            canvas.worldCamera = xrCamera;
            canvas.sortingOrder = 2000;
            canvas.additionalShaderChannels |= AdditionalCanvasShaderChannels.TexCoord1
                                               | AdditionalCanvasShaderChannels.Normal
                                               | AdditionalCanvasShaderChannels.Tangent;
            var scaler = canvasObject.GetComponent<CanvasScaler>();
            scaler.uiScaleMode = CanvasScaler.ScaleMode.ConstantPixelSize;
            scaler.dynamicPixelsPerUnit = 2.5f;
            // A screen-space pointer needs the ordinary GraphicRaycaster; the
            // tracked-device one only answers XRI rays, so touches would fall
            // straight through every button.
            if (flatPointer) canvasObject.AddComponent<GraphicRaycaster>();
            else canvasObject.AddComponent<TrackedDeviceGraphicRaycaster>()
                .ignoreReversedGraphics = false;
            BuildUiSprites();
            BuildTextMeshProFont();
            var background = canvasObject.AddComponent<Image>();
            background.color = PanelColor;
            background.sprite = roundedSprite;
            background.type = Image.Type.Sliced;

            pageRatings = CreatePage("Ratings Page");
            pageArtifacts = CreatePage("Artifacts Page");
            BuildRatingsPage();
            BuildArtifactsPage();
            if (flatPointer) FlatscreenControls.EnsureTouchEventSystem(transform);
            else BuildNativeControllerUi();
        }

        void BuildNativeControllerUi()
        {
            var eventSystem = EventSystem.current
                              ?? FindFirstObjectByType<EventSystem>();
            if (eventSystem == null)
            {
                var eventObject = new GameObject("Quest XR UI Event System");
                eventObject.transform.SetParent(transform, false);
                eventSystem = eventObject.AddComponent<EventSystem>();
            }
            xrInputModule = eventSystem.GetComponent<XRUIInputModule>()
                            ?? eventSystem.gameObject.AddComponent<XRUIInputModule>();
            // EventSystem only processes one active input module. A legacy or
            // Input-System module left on the object silently prevents XRI
            // pointer clicks even though the ray still renders.
            foreach (var module in eventSystem.GetComponents<BaseInputModule>())
                if (module != xrInputModule && module.enabled)
                {
                    suspendedInputModules.Add(module);
                    module.enabled = false;
                }
            eventSystem.enabled = true;
            xrInputModule.enabled = true;
            xrInputModule.enableXRInput = true;
            xrInputModule.uiCamera = xrCamera;

            if (FindFirstObjectByType<XRInteractionManager>() == null)
            {
                var managerObject = new GameObject("XR Interaction Manager");
                managerObject.transform.SetParent(transform, false);
                managerObject.AddComponent<XRInteractionManager>();
            }

            rightControllerRay = new GameObject("Right Quest UI Ray");
            rightControllerRay.SetActive(false);
            rightControllerRay.transform.SetParent(xrCamera.transform.parent, false);

            // Use OpenXR's controller aim pose. pointerPosition/pointerRotation
            // represent the ray emitted by the Quest controller; device pose is
            // the grip pose and is visibly offset when used as a UI pointer.
            var pose = rightControllerRay.AddComponent<TrackedPoseDriver>();
            pose.trackingType = TrackedPoseDriver.TrackingType.RotationAndPosition;
            pose.updateType = TrackedPoseDriver.UpdateType.UpdateAndBeforeRender;
            pose.positionInput = new InputActionProperty(new InputAction(
                "Right controller aim position", InputActionType.PassThrough,
                "<XRController>{RightHand}/pointerPosition"));
            pose.rotationInput = new InputActionProperty(new InputAction(
                "Right controller aim rotation", InputActionType.PassThrough,
                "<XRController>{RightHand}/pointerRotation"));

            uiRayInteractor = rightControllerRay.AddComponent<XRRayInteractor>();
            uiRayInteractor.rayOriginTransform = rightControllerRay.transform;
            uiRayInteractor.lineType = XRRayInteractor.LineType.StraightLine;
            uiRayInteractor.maxRaycastDistance = 6f;
            // XRI uses this mask for both physics and tracked-device UI hits.
            // Zero disabled the UI raycaster too, making the ray pass through
            // every button. Limit it to the dedicated UI layer instead.
            uiRayInteractor.raycastMask = 1 << canvasRect.gameObject.layer;
            uiRayInteractor.enableUIInteraction = true;
            uiRayInteractor.selectInput = new XRInputButtonReader("Unused Select",
                inputSourceMode: XRInputButtonReader.InputSourceMode.Unused);
            var uiPress = new XRInputButtonReader("Questionnaire UI Press",
                "Questionnaire UI Press Value", inputSourceMode:
                XRInputButtonReader.InputSourceMode.InputAction);
            uiPress.inputActionPerformed.AddBinding(
                "<XRController>{RightHand}/{TriggerButton}");
            uiPress.inputActionPerformed.AddBinding(
                "<XRController>{RightHand}/triggerPressed");
            uiPress.inputActionValue.AddBinding(
                "<XRController>{RightHand}/{Trigger}");
            uiRayInteractor.uiPressInput = uiPress;

            var lineRenderer = rightControllerRay.AddComponent<LineRenderer>();
            lineRenderer.useWorldSpace = true;
            lineRenderer.numCapVertices = 6;
            lineRenderer.numCornerVertices = 4;
            var shader = Resources.Load<Shader>("Vs4dQuestUiRay");
            if (shader != null)
            {
                laserMaterial = new Material(shader)
                {
                    color = Color.white,
                };
                lineRenderer.material = laserMaterial;
            }
            else
            {
                // A missing material renders bright pink on Quest. Hide the
                // line instead; build validation below prevents this normally.
                lineRenderer.enabled = false;
                Debug.LogError("Resources/Vs4dQuestUiRay.shader is missing");
            }
            var lineVisual = rightControllerRay.AddComponent<XRInteractorLineVisual>();
            // Keep the beam narrow so it does not mask labels or star icons.
            // The hollow endpoint below carries the visual emphasis instead.
            lineVisual.lineWidth = 0.0023f;
            lineVisual.stopLineAtFirstRaycastHit = true;
            lineVisual.smoothMovement = false;
            lineVisual.setLineColorGradient = true;
            lineVisual.validColorGradient = PointerGradient(
                new Color(0.78f, 0.88f, 1f, 0.44f),
                new Color(0.96f, 0.98f, 1f, 0.96f));
            lineVisual.invalidColorGradient = PointerGradient(
                new Color(0.68f, 0.74f, 0.82f, 0.25f),
                new Color(0.82f, 0.86f, 0.92f, 0.08f));

            if (shader != null)
            {
                reticleTexture = RingTexture(128);
                reticleMaterial = new Material(shader)
                {
                    color = new Color(0.9f, 0.97f, 1f, 0.98f),
                    mainTexture = reticleTexture,
                };
                var reticle = new GameObject("Quest UI Endpoint Ring");
                reticle.layer = canvasRect.gameObject.layer;
                reticle.transform.SetParent(rightControllerRay.transform, false);
                var ring = GameObject.CreatePrimitive(PrimitiveType.Quad);
                ring.name = "Hollow Endpoint";
                ring.layer = reticle.layer;
                ring.transform.SetParent(reticle.transform, false);
                ring.transform.localPosition = new Vector3(0, 0, -0.002f);
                ring.transform.localScale = Vector3.one * 0.024f;
                var collider = ring.GetComponent<Collider>();
                if (collider != null) Destroy(collider);
                var renderer = ring.GetComponent<MeshRenderer>();
                renderer.sharedMaterial = reticleMaterial;
                renderer.sortingOrder = 2101;
                reticle.SetActive(false);
                lineVisual.reticle = reticle;
            }
        }

        static Gradient PointerGradient(Color start, Color end) => new()
        {
            colorKeys = new[]
            {
                new GradientColorKey(start, 0f),
                new GradientColorKey(end, 1f),
            },
            alphaKeys = new[]
            {
                new GradientAlphaKey(start.a, 0f),
                new GradientAlphaKey(end.a, 1f),
            },
        };

        GameObject CreatePage(string name)
        {
            var page = CreateRect(name, canvasRect, Vector2.zero, CanvasSize);
            var rect = page.GetComponent<RectTransform>();
            rect.anchorMin = Vector2.zero;
            rect.anchorMax = Vector2.one;
            rect.offsetMin = Vector2.zero;
            rect.offsetMax = Vector2.zero;
            return page;
        }

        void BuildRatingsPage()
        {
            titleRatings = CreateText(pageRatings.transform, "RATE THIS CLIP",
                new Vector2(0, 360), new Vector2(1250, 100), 48,
                TextAnchor.MiddleCenter, Color.white, FontStyles.Bold);
            CreatePanel(pageRatings.transform, "Title Accent", new Vector2(0, 307),
                new Vector2(230, 5), PrimaryColor, addShadow: false);
            CreateText(pageRatings.transform,
                "1  Bad     •     2  Poor     •     3  Fair     •     4  Good     •     5  Excellent",
                new Vector2(0, 285), new Vector2(1180, 32), 23,
                TextAnchor.MiddleCenter, new Color(0.76f, 0.8f, 0.9f));
            for (var question = 0; question < QuestionLabels.Length; question++)
            {
                var row = CreatePanel(pageRatings.transform, $"Question {question + 1}",
                    new Vector2(0, 195 - question * 150), new Vector2(1300, 132), CardColor);
                CreateText(row.transform, QuestionLabels[question], new Vector2(-300, 0),
                    new Vector2(660, 112), 25, TextAnchor.MiddleLeft, Color.white,
                    FontStyles.Normal);
                var capturedQuestion = question;
                for (var rating = 1; rating <= 5; rating++)
                {
                    var capturedRating = rating;
                    var star = CreateTarget(row.transform, $"{rating} stars",
                        new Vector2(115 + (rating - 1) * 105, 7), new Vector2(86, 86),
                        () =>
                        {
                            ratingSelections++;
                            ratings[capturedQuestion] = capturedRating;
                            feedbackRatings.text = "Select one to five stars for every row.";
                            RefreshVisuals();
                        }, () => ratings[capturedQuestion] >= capturedRating
                            ? new Color(0.36f, 0.27f, 0.08f, 1f) : DisabledColor);
                    starIcons[question, rating - 1] = CreateImageIcon(star.Rect, "Star",
                        Vector2.zero, new Vector2(66, 66), ratingStarSprite,
                        new Color(0.52f, 0.55f, 0.62f));
                }
                CreateText(row.transform, "1", new Vector2(115, -49),
                    new Vector2(70, 24), 19, TextAnchor.MiddleCenter,
                    new Color(0.7f, 0.74f, 0.82f));
                CreateText(row.transform, "5", new Vector2(535, -49),
                    new Vector2(70, 24), 19, TextAnchor.MiddleCenter,
                    new Color(0.7f, 0.74f, 0.82f));
            }
            feedbackRatings = CreateText(pageRatings.transform,
                "Select one to five stars for every row.", new Vector2(-235, -392),
                new Vector2(790, 70), 25, TextAnchor.MiddleLeft,
                new Color(0.75f, 0.8f, 0.9f));
            CreateTarget(pageRatings.transform, "Continue", new Vector2(485, -390),
                new Vector2(310, 82), () =>
                {
                    if (ratings.Any(value => value == 0))
                    {
                        feedbackRatings.text = "Please rate all four questions before continuing.";
                        return;
                    }
                    pageRatings.SetActive(false);
                    pageArtifacts.SetActive(true);
                    if (artifactsFirstShownAt < 0)
                        artifactsFirstShownAt = Time.realtimeSinceStartupAsDouble;
                    RefreshVisuals();
                }, () => ratings.All(value => value > 0) ? PrimaryColor : DisabledColor,
                "CONTINUE", 30, () => ratings.All(value => value > 0));
        }

        void BuildArtifactsPage()
        {
            titleArtifacts = CreateText(pageArtifacts.transform, "WHAT DID YOU NOTICE?",
                new Vector2(0, 360), new Vector2(1250, 100), 48,
                TextAnchor.MiddleCenter, Color.white, FontStyles.Bold);
            CreatePanel(pageArtifacts.transform, "Title Accent", new Vector2(0, 307),
                new Vector2(230, 5), PrimaryColor, addShadow: false);
            CreateText(pageArtifacts.transform,
                "Choose up to TWO of the seven issues — select the most severe ones.",
                new Vector2(0, 282), new Vector2(1180, 38), 23,
                TextAnchor.MiddleCenter, new Color(0.86f, 0.89f, 0.97f),
                FontStyles.Bold);
            for (var index = 0; index < ArtifactOptions.Length; index++)
            {
                var captured = index;
                var column = index % 2;
                var row = index / 2;
                var target = CreateTarget(pageArtifacts.transform, $"Artifact {index + 1}",
                    new Vector2(column == 0 ? -330 : 330, 205 - row * 137),
                    new Vector2(620, 112), () => ToggleArtifact(captured),
                    () => artifacts.Contains(ArtifactOptions[captured].id)
                        ? SelectedColor : CardColor,
                    canInteract: () => CanToggleArtifact(captured));
                artifactMarks[index] = CreateIcon(target.Rect, "Selected check",
                    new Vector2(-264, 0), new Vector2(42, 42),
                    QuestUiIconShape.Check, Color.white);
                artifactMarks[index].enabled = false;
                CreateText(target.Rect, ArtifactOptions[index].label,
                    new Vector2(30, 0), new Vector2(500, 82), 25,
                    TextAnchor.MiddleLeft, Color.white);
            }
            feedbackArtifacts = CreateText(pageArtifacts.transform,
                ArtifactSelectionPrompt,
                new Vector2(0, -326), new Vector2(1180, 62), 24,
                TextAnchor.MiddleCenter, new Color(0.75f, 0.8f, 0.9f));
            CreateTarget(pageArtifacts.transform, "Back", new Vector2(-490, -397),
                new Vector2(260, 76), () =>
                {
                    pageArtifacts.SetActive(false);
                    pageRatings.SetActive(true);
                    RefreshVisuals();
                }, () => CardColor, "BACK", 27);
            var submitTarget = CreateTarget(pageArtifacts.transform, "Submit",
                new Vector2(435, -397), new Vector2(370, 76), () =>
                {
                    if (artifacts.Count == 0)
                    {
                        feedbackArtifacts.text = "Select an artifact or choose None of the above.";
                        return;
                    }
                    var now = Time.realtimeSinceStartupAsDouble;
                    var artifactsAt = artifactsFirstShownAt < 0 ? now : artifactsFirstShownAt;
                    submit?.Invoke(ratings.ToArray(), artifacts.OrderBy(value => value).ToArray(),
                        new ResponseTiming
                        {
                            TotalSeconds = Math.Max(0, now - shownAt),
                            RatingsPageSeconds = Math.Max(0, artifactsAt - shownAt),
                            ArtifactsPageSeconds = Math.Max(0, now - artifactsAt),
                            RatingSelections = ratingSelections,
                            ArtifactSelections = artifactSelections,
                        });
                }, () => artifacts.Count > 0 && !submitting ? PrimaryColor : DisabledColor,
                "SUBMIT", 28, () => artifacts.Count > 0);
            submitText = submitTarget.Rect.GetComponentInChildren<TMP_Text>();
        }

        void ToggleArtifact(int index)
        {
            artifactSelections++;
            var id = ArtifactOptions[index].id;
            if (!TryToggleArtifactSelection(artifacts, id))
            {
                feedbackArtifacts.text =
                    "Maximum two issues. Deselect one before choosing another.";
            }
            else if (artifacts.Contains("none"))
                feedbackArtifacts.text = "None selected. Submit when ready.";
            else if (artifacts.Count == MaximumArtifactSelections)
                feedbackArtifacts.text =
                    "2 of 2 selected. Deselect one to choose a different issue.";
            else
                feedbackArtifacts.text = ArtifactSelectionPrompt;
            RefreshVisuals();
        }

        bool CanToggleArtifact(int index)
        {
            var id = ArtifactOptions[index].id;
            return id == "none" || artifacts.Contains(id)
                   || artifacts.Contains("none")
                   || artifacts.Count < MaximumArtifactSelections;
        }

        public static bool TryToggleArtifactSelection(ISet<string> selections, string id)
        {
            if (id == "none")
            {
                selections.Clear();
                selections.Add(id);
                return true;
            }
            if (selections.Contains(id)) return selections.Remove(id);
            selections.Remove("none");
            if (selections.Count >= MaximumArtifactSelections) return false;
            return selections.Add(id);
        }

        void RefreshVisuals()
        {
            for (var question = 0; question < ratings.Length; question++)
            for (var rating = 1; rating <= 5; rating++)
                if (starIcons[question, rating - 1] != null)
                    starIcons[question, rating - 1].color = ratings[question] >= rating
                        ? GoldColor : new Color(0.52f, 0.55f, 0.62f);
            for (var index = 0; index < artifactMarks.Length; index++)
                if (artifactMarks[index] != null)
                    artifactMarks[index].enabled =
                        artifacts.Contains(ArtifactOptions[index].id);
            if (submitText != null) submitText.text = submitting ? "SAVING..." : "SUBMIT";
            foreach (var target in targets)
            {
                if (target.Background == null || target.Button == null) continue;
                var enabled = !submitting && (target.CanInteract?.Invoke() ?? true);
                var color = enabled ? target.BaseColor?.Invoke() ?? CardColor : DisabledColor;
                var colors = target.Button.colors;
                colors.normalColor = color;
                colors.highlightedColor = Color.Lerp(color, Color.white, 0.24f);
                colors.selectedColor = colors.highlightedColor;
                colors.pressedColor = Color.Lerp(color, Color.black, 0.2f);
                colors.disabledColor = DisabledColor;
                colors.colorMultiplier = 1f;
                colors.fadeDuration = 0.08f;
                target.Button.colors = colors;
                target.Button.interactable = enabled;
                target.Background.color = color;
            }
        }

        HitTarget CreateTarget(Transform parent, string name, Vector2 position,
            Vector2 size, Action click, Func<Color> baseColor, string label = null,
            int fontSize = 24, Func<bool> canInteract = null)
        {
            var panel = CreatePanel(parent, name, position, size, baseColor());
            var button = panel.AddComponent<Button>();
            button.targetGraphic = panel.GetComponent<Image>();
            button.transition = Selectable.Transition.ColorTint;
            button.onClick.AddListener(() => click?.Invoke());
            var target = new HitTarget
            {
                Rect = panel.GetComponent<RectTransform>(),
                Background = panel.GetComponent<Image>(),
                Button = button,
                BaseColor = baseColor,
                CanInteract = canInteract,
            };
            targets.Add(target);
            if (!string.IsNullOrEmpty(label))
                CreateText(target.Rect, label, Vector2.zero, size - new Vector2(20, 12),
                    fontSize, TextAnchor.MiddleCenter, Color.white, FontStyles.Bold);
            return target;
        }

        GameObject CreatePanel(Transform parent, string name, Vector2 position,
            Vector2 size, Color color, bool addShadow = true)
        {
            var value = CreateRect(name, parent, position, size);
            var image = value.AddComponent<Image>();
            image.color = color;
            image.sprite = roundedSprite;
            image.type = Image.Type.Sliced;
            if (addShadow)
            {
                var shadow = value.AddComponent<Shadow>();
                shadow.effectColor = new Color(0, 0, 0, 0.3f);
                shadow.effectDistance = Scale(new Vector2(0, -3));
                shadow.useGraphicAlpha = true;
            }
            return value;
        }

        static GameObject CreateRect(string name, Transform parent, Vector2 position,
            Vector2 size)
        {
            var value = new GameObject(name, typeof(RectTransform));
            value.layer = parent.gameObject.layer;
            value.transform.SetParent(parent, false);
            var rect = value.GetComponent<RectTransform>();
            rect.anchorMin = rect.anchorMax = new Vector2(0.5f, 0.5f);
            rect.pivot = new Vector2(0.5f, 0.5f);
            rect.anchoredPosition = Scale(position);
            rect.sizeDelta = Scale(size);
            return value;
        }

        TextMeshProUGUI CreateText(Transform parent, string value, Vector2 position,
            Vector2 size, int fontSize, TextAnchor alignment, Color color,
            FontStyles style = FontStyles.Normal)
        {
            var textObject = CreateRect("Text", parent, position, size);
            // Configure TMP while inactive so it never renders one frame with
            // its package default font or material.
            textObject.SetActive(false);
            var text = textObject.AddComponent<TextMeshProUGUI>();
            text.text = value;
            text.font = questionnaireFont;
            text.fontSharedMaterial = questionnaireFontMaterial;
            text.fontSize = fontSize * UiScale;
            text.fontStyle = style;
            text.alignment = alignment == TextAnchor.MiddleLeft
                ? TextAlignmentOptions.MidlineLeft
                : TextAlignmentOptions.Center;
            text.color = color;
            text.textWrappingMode = TextWrappingModes.Normal;
            text.overflowMode = TextOverflowModes.Truncate;
            text.enableAutoSizing = false;
            text.extraPadding = true;
            text.raycastTarget = false;
            text.richText = true;
            textObject.SetActive(true);
            return text;
        }

        static QuestUiIconGraphic CreateIcon(Transform parent, string name,
            Vector2 position, Vector2 size, QuestUiIconShape shape, Color color)
        {
            var iconObject = CreateRect(name, parent, position, size);
            var icon = iconObject.AddComponent<QuestUiIconGraphic>();
            icon.Shape = shape;
            icon.color = color;
            icon.raycastTarget = false;
            return icon;
        }

        static Image CreateImageIcon(Transform parent, string name, Vector2 position,
            Vector2 size, Sprite sprite, Color color)
        {
            var iconObject = CreateRect(name, parent, position, size);
            var icon = iconObject.AddComponent<Image>();
            icon.sprite = sprite;
            icon.type = Image.Type.Simple;
            icon.preserveAspect = true;
            icon.color = color;
            icon.raycastTarget = false;
            return icon;
        }

        void BuildTextMeshProFont()
        {
            questionnaireFont = Resources.Load<TMP_FontAsset>(
                "Fonts & Materials/LiberationSans SDF");
            if (questionnaireFont == null)
                throw new InvalidOperationException(
                    "TextMesh Pro Essentials are missing. Run VS4D > Configure Quest Project before building.");
            questionnaireFontMaterial = new Material(questionnaireFont.material)
            {
                name = "VS4D Questionnaire SDF Material",
            };
            // A small face dilation improves headset legibility without the
            // halo and softness introduced by an outline or drop shadow.
            if (questionnaireFontMaterial.HasProperty("_FaceDilate"))
                questionnaireFontMaterial.SetFloat("_FaceDilate", 0.06f);
            if (questionnaireFontMaterial.HasProperty("_OutlineSoftness"))
                questionnaireFontMaterial.SetFloat("_OutlineSoftness", 0f);
        }

        void BuildUiSprites()
        {
            roundedTexture = RoundedTexture(96, 22f);
            roundedSprite = Sprite.Create(roundedTexture,
                new Rect(0, 0, roundedTexture.width, roundedTexture.height),
                new Vector2(0.5f, 0.5f), 100f, 0, SpriteMeshType.FullRect,
                new Vector4(24, 24, 24, 24));
            roundedSprite.name = "Questionnaire Rounded Rectangle";

            ratingStarTexture = Resources.Load<Texture2D>("QuestUi/RatingStar");
            if (ratingStarTexture == null)
                throw new InvalidOperationException(
                    "Resources/QuestUi/RatingStar.png is missing or failed to import.");
            ratingStarSprite = Sprite.Create(ratingStarTexture,
                new Rect(0, 0, ratingStarTexture.width, ratingStarTexture.height),
                new Vector2(0.5f, 0.5f), 100f, 0, SpriteMeshType.FullRect);
            ratingStarSprite.name = "Questionnaire Rating Star";
        }

        static Texture2D RoundedTexture(int size, float radius)
        {
            var texture = new Texture2D(size, size, TextureFormat.RGBA32, false)
            {
                name = "Questionnaire UI Shape",
                filterMode = FilterMode.Bilinear,
                wrapMode = TextureWrapMode.Clamp,
            };
            var pixels = new Color32[size * size];
            var centre = (size - 1) * 0.5f;
            var inner = centre - radius;
            for (var y = 0; y < size; y++)
            for (var x = 0; x < size; x++)
            {
                var dx = Mathf.Max(Mathf.Abs(x - centre) - inner, 0f);
                var dy = Mathf.Max(Mathf.Abs(y - centre) - inner, 0f);
                var distance = Mathf.Sqrt(dx * dx + dy * dy) - radius;
                var alpha = (byte)Mathf.RoundToInt(
                    Mathf.Clamp01(0.5f - distance) * 255f);
                pixels[y * size + x] = new Color32(255, 255, 255, alpha);
            }
            texture.SetPixels32(pixels);
            texture.Apply(false, false);
            return texture;
        }

        static Texture2D RingTexture(int size)
        {
            var texture = new Texture2D(size, size, TextureFormat.RGBA32, false)
            {
                name = "Questionnaire Pointer Ring",
                filterMode = FilterMode.Bilinear,
                wrapMode = TextureWrapMode.Clamp,
            };
            var pixels = new Color32[size * size];
            var centre = (size - 1) * 0.5f;
            var innerRadius = size * 0.3f;
            var outerRadius = size * 0.44f;
            for (var y = 0; y < size; y++)
            for (var x = 0; x < size; x++)
            {
                var dx = x - centre;
                var dy = y - centre;
                var distance = Mathf.Sqrt(dx * dx + dy * dy);
                var outerEdge = Mathf.Clamp01(outerRadius + 1f - distance);
                var innerEdge = Mathf.Clamp01(distance - innerRadius + 1f);
                var alpha = (byte)Mathf.RoundToInt(outerEdge * innerEdge * 255f);
                pixels[y * size + x] = new Color32(255, 255, 255, alpha);
            }
            texture.SetPixels32(pixels);
            texture.Apply(false, false);
            return texture;
        }

        static Vector2 Scale(Vector2 value) => value * UiScale;

        void OnDestroy()
        {
            if (laserMaterial != null) Destroy(laserMaterial);
            if (questionnaireFontMaterial != null) Destroy(questionnaireFontMaterial);
            if (reticleMaterial != null) Destroy(reticleMaterial);
            if (roundedSprite != null) Destroy(roundedSprite);
            if (ratingStarSprite != null) Destroy(ratingStarSprite);
            if (roundedTexture != null) Destroy(roundedTexture);
            if (reticleTexture != null) Destroy(reticleTexture);
        }
    }
}
