using UnityEngine;
using UnityEngine.InputSystem;

namespace Vs4d.Quest
{
    /// <summary>
    /// One frame of viewer input, in whatever form the active display can
    /// produce. XR fills <see cref="Movement"/> and <see cref="TurnRate"/> from
    /// the thumbsticks and gets pitch from the headset. Flat-screen fills
    /// Movement plus explicit yaw and pitch, because a drag is a displacement
    /// rather than a rate and must not be scaled by frame time twice.
    /// </summary>
    public struct LocomotionInput
    {
        /// <summary>Stick-like, magnitude &lt;= 1: x strafes, y goes forward.</summary>
        public Vector2 Movement;
        /// <summary>-1..1, scaled by the turn rate and frame time.</summary>
        public float TurnRate;
        /// <summary>Yaw to apply to the rig this frame, in degrees.</summary>
        public float YawDegrees;
        /// <summary>Pitch to add to the camera this frame, in degrees.</summary>
        public float PitchDegrees;
    }

    /// <summary>
    /// Touch, mouse, and keyboard viewer control for the flat-screen build.
    ///
    /// One finger drags the view, two fingers walk. Look is a per-frame
    /// displacement, but locomotion is measured from where the two-finger
    /// gesture started, so holding the fingers displaced keeps walking instead
    /// of requiring a continuous swipe. Mouse and WASD are the same controls
    /// for previewing in the Editor.
    /// </summary>
    public sealed class FlatscreenInput : MonoBehaviour
    {
        /// <summary>A full-screen-height drag sweeps this much rotation.</summary>
        public const float LookDegreesPerScreenHeight = 180f;
        /// <summary>Two-finger offset that reaches full walking speed.</summary>
        public const float FullSpeedScreenHeightFraction = 0.2f;
        /// <summary>Kept short of 90 so the horizon never flips over.</summary>
        public const float PitchLimitDegrees = 85f;

        /// <summary>
        /// Set while a UI surface owns the pointer. Without it, tapping through
        /// the questionnaire would also spin the camera behind the panel.
        /// </summary>
        public bool Suspended { get; set; }

        Vector2 moveAnchor;
        bool moveActive;

        public LocomotionInput Read()
        {
            if (Suspended)
            {
                moveActive = false;
                return default;
            }
            var screenHeight = Mathf.Max(1, Screen.height);
            var input = ReadTouches(screenHeight);
            return ReadPointerAndKeys(input, screenHeight);
        }

        LocomotionInput ReadTouches(float screenHeight)
        {
            var input = new LocomotionInput();
            var touchscreen = Touchscreen.current;
            if (touchscreen == null)
            {
                moveActive = false;
                return input;
            }
            var pressed = 0;
            var lookDelta = Vector2.zero;
            var centre = Vector2.zero;
            foreach (var touch in touchscreen.touches)
            {
                if (!touch.press.isPressed) continue;
                pressed++;
                lookDelta += touch.delta.ReadValue();
                centre += touch.position.ReadValue();
            }
            if (pressed == 0)
            {
                moveActive = false;
                return input;
            }
            centre /= pressed;
            if (pressed == 1)
            {
                moveActive = false;
                var look = LookDegrees(lookDelta, screenHeight);
                input.YawDegrees = look.x;
                input.PitchDegrees = look.y;
                return input;
            }
            // Two or more fingers walk. The anchor is re-taken whenever the
            // gesture starts so a second finger landing mid-drag does not
            // teleport the stick to whatever offset the fingers happen to hold.
            if (!moveActive)
            {
                moveAnchor = centre;
                moveActive = true;
            }
            input.Movement = MoveAxes(centre - moveAnchor, screenHeight);
            return input;
        }

        LocomotionInput ReadPointerAndKeys(LocomotionInput input, float screenHeight)
        {
            var mouse = Mouse.current;
            if (mouse != null && mouse.leftButton.isPressed)
            {
                var look = LookDegrees(mouse.delta.ReadValue(), screenHeight);
                input.YawDegrees += look.x;
                input.PitchDegrees += look.y;
            }
            var keyboard = Keyboard.current;
            if (keyboard == null) return input;
            var keys = new Vector2(
                (keyboard.dKey.isPressed ? 1 : 0) - (keyboard.aKey.isPressed ? 1 : 0),
                (keyboard.wKey.isPressed ? 1 : 0) - (keyboard.sKey.isPressed ? 1 : 0));
            if (keys != Vector2.zero) input.Movement = Vector2.ClampMagnitude(keys, 1f);
            return input;
        }

        /// <summary>
        /// Drag displacement to (yaw, pitch) degrees. Dragging up looks up, so
        /// pitch is negated into Unity's downward-positive euler X.
        /// </summary>
        public static Vector2 LookDegrees(Vector2 pixelDelta, float screenHeight)
        {
            var scale = LookDegreesPerScreenHeight / Mathf.Max(1f, screenHeight);
            return new Vector2(pixelDelta.x * scale, -pixelDelta.y * scale);
        }

        /// <summary>
        /// Two-finger offset from the gesture anchor to a stick-like vector.
        /// </summary>
        public static Vector2 MoveAxes(Vector2 pixelOffset, float screenHeight)
        {
            var span = Mathf.Max(1f, screenHeight) * FullSpeedScreenHeightFraction;
            return Vector2.ClampMagnitude(pixelOffset / span, 1f);
        }

        /// <summary>
        /// Accumulates pitch without letting the view roll past vertical.
        /// </summary>
        public static float ClampPitch(float pitch, float delta) =>
            Mathf.Clamp(pitch + delta, -PitchLimitDegrees, PitchLimitDegrees);
    }
}
