using System;
using TMPro;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem.UI;
using UnityEngine.UI;

namespace Vs4d.Quest
{
    /// <summary>
    /// The flat-screen replacement for the Quest controller buttons. A phone has
    /// no A, B, X, or Y, so every idle action the headset exposes gets a
    /// screen-space button that calls exactly the same handler.
    /// </summary>
    public sealed class FlatscreenControls : MonoBehaviour
    {
        static readonly Color BarColor = new(0.018f, 0.026f, 0.052f, 0.9f);
        static readonly Color PrimaryColor = new(0.12f, 0.42f, 0.82f, 1f);
        static readonly Color SecondaryColor = new(0.075f, 0.1f, 0.16f, 1f);
        static readonly Color DisabledColor = new(0.16f, 0.18f, 0.23f, 1f);
        static readonly Vector2 ReferenceResolution = new(1920, 1080);

        Canvas canvas;
        RectTransform bar;
        Button stopHoldButton;
        Button startButton;
        Image startBackground;
        TMP_FontAsset font;

        public void Initialize(Action start, Action editUrl, Action skybox,
            Action secondaryAction)
        {
            font = Resources.Load<TMP_FontAsset>("Fonts & Materials/LiberationSans SDF");
            if (font == null)
                throw new InvalidOperationException(
                    "TextMesh Pro Essentials are missing. Run VS4D > Configure Flatscreen Project before building.");
            EnsureTouchEventSystem(transform);

            var canvasObject = new GameObject("Vs4d Flatscreen Controls",
                typeof(RectTransform), typeof(Canvas), typeof(CanvasScaler),
                typeof(GraphicRaycaster));
            canvasObject.transform.SetParent(transform, false);
            canvas = canvasObject.GetComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            canvas.sortingOrder = 2050;
            var scaler = canvasObject.GetComponent<CanvasScaler>();
            scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
            scaler.referenceResolution = ReferenceResolution;
            // Match height: the bar is anchored to the bottom edge and its
            // readability depends on vertical size, not on how wide the phone is.
            scaler.matchWidthOrHeight = 1f;

            bar = CreateRect("Control Bar", canvasObject.transform);
            bar.anchorMin = new Vector2(0.5f, 0f);
            bar.anchorMax = new Vector2(0.5f, 0f);
            bar.pivot = new Vector2(0.5f, 0f);
            bar.sizeDelta = new Vector2(1560, 160);
            bar.anchoredPosition = new Vector2(0, 28);
            var barImage = bar.gameObject.AddComponent<Image>();
            barImage.color = BarColor;
            var layout = bar.gameObject.AddComponent<HorizontalLayoutGroup>();
            layout.spacing = 24;
            layout.padding = new RectOffset(24, 24, 24, 24);
            layout.childAlignment = TextAnchor.MiddleCenter;
            layout.childForceExpandWidth = true;
            layout.childForceExpandHeight = true;

            startButton = CreateButton(bar, "START STREAM", PrimaryColor, start,
                out startBackground);
            CreateButton(bar, "SERVER URL", SecondaryColor, editUrl, out _);
            CreateButton(bar, "SKYBOX", SecondaryColor, skybox, out _);
            CreateButton(bar, "WARM CACHE", SecondaryColor, secondaryAction, out _);
            stopHoldButton = CreateButton(canvasObject.transform, "STOP HOLD", SecondaryColor,
                secondaryAction, out _);
            var stopRect = (RectTransform)stopHoldButton.transform;
            stopRect.anchorMin = stopRect.anchorMax = stopRect.pivot = new Vector2(1, 0);
            stopRect.sizeDelta = new Vector2(300, 112);
            stopRect.anchoredPosition = new Vector2(-40, 28);
            SetVisible(false, false);
        }

        public void SetVisible(bool showIdleActions, bool showStopHold)
        {
            bar.gameObject.SetActive(showIdleActions);
            stopHoldButton.gameObject.SetActive(showStopHold);
            canvas.gameObject.SetActive(showIdleActions || showStopHold);
        }

        public void SetStartInteractable(bool interactable)
        {
            if (startButton == null) return;
            startButton.interactable = interactable;
            startBackground.color = interactable ? PrimaryColor : DisabledColor;
        }

        /// <summary>
        /// A screen-space pointer needs an EventSystem whose active module reads
        /// touch and mouse. Shared with the flat-screen questionnaire so both
        /// surfaces agree on which module drives clicks - an EventSystem
        /// processes only one, and the XR module would silently swallow taps.
        /// </summary>
        public static EventSystem EnsureTouchEventSystem(Transform parent)
        {
            var eventSystem = EventSystem.current ?? FindFirstObjectByType<EventSystem>();
            if (eventSystem == null)
            {
                var eventObject = new GameObject("Vs4d Touch UI Event System");
                eventObject.transform.SetParent(parent, false);
                eventSystem = eventObject.AddComponent<EventSystem>();
            }
            var module = eventSystem.GetComponent<InputSystemUIInputModule>()
                         ?? eventSystem.gameObject.AddComponent<InputSystemUIInputModule>();
            foreach (var other in eventSystem.GetComponents<BaseInputModule>())
                if (other != module) other.enabled = false;
            eventSystem.enabled = true;
            module.enabled = true;
            return eventSystem;
        }

        Button CreateButton(Transform parent, string label, Color color,
            Action onClick, out Image background)
        {
            var rect = CreateRect(label, parent);
            background = rect.gameObject.AddComponent<Image>();
            background.color = color;
            var button = rect.gameObject.AddComponent<Button>();
            button.targetGraphic = background;
            var captured = onClick;
            button.onClick.AddListener(() => captured?.Invoke());

            var textRect = CreateRect("Label", rect);
            textRect.anchorMin = Vector2.zero;
            textRect.anchorMax = Vector2.one;
            textRect.offsetMin = Vector2.zero;
            textRect.offsetMax = Vector2.zero;
            var text = textRect.gameObject.AddComponent<TextMeshProUGUI>();
            text.font = font;
            text.text = label;
            text.fontSize = 34;
            text.alignment = TextAlignmentOptions.Center;
            text.color = Color.white;
            text.raycastTarget = false;
            return button;
        }

        static RectTransform CreateRect(string name, Transform parent)
        {
            var rect = new GameObject(name, typeof(RectTransform))
                .GetComponent<RectTransform>();
            rect.SetParent(parent, false);
            return rect;
        }
    }
}
