using System;

namespace Vs4d.Quest
{
    // A slot is eligible at its start. Once the deadline passes, remaining
    // slots may only be recorded as holds, even if fresh media is now ready.
    public sealed class SessionWindow
    {
        public const string Policy = "fixed-wall-clock-from-broadcast-ack-v1";
        public readonly double StartMs;
        public readonly double DurationSeconds;
        public readonly double Fps;
        public readonly int TargetSlots;

        public SessionWindow(double startMs, double durationSeconds, double fps)
        {
            if (durationSeconds <= 0 || fps <= 0) throw new ArgumentOutOfRangeException();
            StartMs = startMs;
            DurationSeconds = durationSeconds;
            Fps = fps;
            TargetSlots = Math.Max(1, checked((int)Math.Round(durationSeconds * fps)));
        }

        public bool Expired(double nowMs) => nowMs >= StartMs + DurationSeconds * 1000;
        public double SecondsAt(double nowMs) =>
            Math.Max(0, Math.Min(DurationSeconds, (nowMs - StartMs) / 1000));

        public int DueForCallback(double nowMs, BaselineFreezeCounter quality)
        {
            if (nowMs < StartMs || Expired(nowMs)) return 0;
            var slots = Math.Min(TargetSlots, 1 + Math.Floor((nowMs - StartMs) * Fps / 1000));
            int due = (int)Math.Max(0, slots - quality.PresentedFrames);
            if (due > 1 && quality.PresentedFrames == 0)
            {
                // Only the current slot can show media on the first callback.
                quality.Observe(false, 1 / Fps, due - 1);
                return 1;
            }
            return due;
        }

        public void Close(BaselineFreezeCounter quality)
        {
            var missing = TargetSlots - (int)quality.PresentedFrames;
            if (missing > 0) quality.Observe(false, 1 / Fps, missing);
        }
    }
}
