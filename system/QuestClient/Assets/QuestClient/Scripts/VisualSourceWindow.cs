using System;
using System.IO;

namespace Vs4d.Quest
{
    public static class VisualSourceWindow
    {
        public const int MaximumFrames = 60;

        // A late window can still supply its final frame while the current one downloads.
        public static long LatestReadySlot(long dueSlot, int activeSegment, int windowFrames)
        {
            if (dueSlot < 0 || activeSegment < 0 || windowFrames <= 0)
                throw new ArgumentOutOfRangeException();
            return Math.Min(dueSlot, ((long)activeSegment + 1) * windowFrames - 1);
        }

        public static int FirstFrame(int segment, int windowFrames, int loopFrames)
        {
            if (segment < 0 || windowFrames <= 0 || loopFrames <= 0 || loopFrames % windowFrames != 0)
                throw new InvalidDataException("Invalid visual baseline source window");
            return segment % (loopFrames / windowFrames) * windowFrames;
        }
    }
}
