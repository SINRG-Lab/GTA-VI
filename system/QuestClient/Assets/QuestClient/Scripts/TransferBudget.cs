using System;
using System.Collections.Generic;
using System.Linq;

namespace Vs4d.Quest
{
    // Main-thread selection and UnityWebRequest continuations share this ledger.
    public sealed class TransferReservation
    {
        readonly Dictionary<object, Func<long>> active = new();
        readonly long expected;
        long completed;

        public TransferReservation(long expectedBytes) => expected = expectedBytes;

        public void Progress(object file, Func<long> received)
        {
            if (received == null) active.Remove(file);
            else active[file] = received;
        }

        public void Completed(long bytes) => completed += Math.Max(0, bytes);

        public long Remaining => Math.Max(0, expected - completed - active.Values.Sum(read => read()));

        public static float AvailableMbps(double safeMbps, long outstandingBytes, double seconds)
        {
            if (seconds <= 0) throw new ArgumentOutOfRangeException(nameof(seconds));
            return (float)Math.Max(0, safeMbps - Math.Max(0, outstandingBytes) * 8e-6 / seconds);
        }
    }
}
