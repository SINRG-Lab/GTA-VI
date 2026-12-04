using System;
using System.Collections.Generic;
using System.Linq;

namespace Vs4d.Quest
{
    public sealed class BandwidthEstimator
    {
        readonly object gate = new();
        readonly List<double> samples = new();
        int active;
        double busyStarted;
        long bytes;
        double estimatedMbps;
        public double EstimatedMbps
        {
            get { lock (gate) return estimatedMbps; }
            private set { estimatedMbps = value; }
        }

        public BandwidthEstimator(double initialMbps) => EstimatedMbps = initialMbps;

        public void Seed(double measuredMbps)
        {
            if (measuredMbps <= 0 || double.IsNaN(measuredMbps)
                                  || double.IsInfinity(measuredMbps)) return;
            lock (gate)
            {
                samples.Clear();
                samples.Add(measuredMbps);
                EstimatedMbps = measuredMbps;
                bytes = 0;
                active = 0;
            }
        }

        public void DownloadStarted(double nowMilliseconds)
        {
            lock (gate)
                if (active++ == 0) busyStarted = nowMilliseconds;
        }

        public void BytesDelivered(int count) => BytesDelivered((long)count);

        public void BytesDelivered(long count)
        {
            lock (gate) bytes += Math.Max(0, count);
        }

        public void DownloadFinished(double nowMilliseconds, double segmentIntervalMilliseconds)
        {
            lock (gate)
            {
                active = Math.Max(0, active - 1);
                var idle = active == 0;
                var busyMilliseconds = nowMilliseconds - busyStarted;
                if (bytes <= 0 || busyMilliseconds < 10)
                {
                    if (idle) bytes = 0;
                    return;
                }

                // Measure the busy period from its start on every completion,
                // including the bytes of transfers that are still running.
                //
                // This used to return early while any transfer was active, to
                // avoid splitting one busy period into a large prefix and a
                // nearly byte-free tail (which can read as 2-10 Mbps on a
                // 200 Mbps link). The cost was worse: a transfer that overruns
                // its segment interval has, by definition, already had the next
                // segment start, so `active > 0` held for exactly the samples
                // that carried the congestion signal. On the 2026-08-17 quest3
                // run, segments 13-15, 21-22, 44-46 and 51-52 all overran (up to
                // 4740 ms) and moved the estimate by 0.0 Mbps; the only samples
                // that ever landed were the ones taken after the ABR had already
                // given up and skipped an entire segment.
                //
                // Re-measuring the whole period rather than a suffix of it keeps
                // the original artifact away: the numerator always holds every
                // byte of the period, so a byte-free tail cannot exist. It also
                // makes the reading honest under overlap. Per segment, that run
                // read 94-136 Mbps while two segments shared the link; the
                // aggregate over the same window is the 200+ Mbps the link was
                // actually delivering.
                Observe(bytes * 8.0 / busyMilliseconds / 1000.0,
                    busyMilliseconds, segmentIntervalMilliseconds);
                if (idle) bytes = 0;
            }
        }

        /// <summary>
        /// Folds one completed segment transfer into the estimate for callers
        /// that do not report bytes incrementally (the baseline client). A bulk
        /// startup probe measures an idle link, but the sustained media goodput
        /// of nine simultaneous objects is what the ABR budget has to fit
        /// inside. Without it, full-bandwidth mode pinned the budget at the
        /// probe forever and every segment was requested at roughly twice the
        /// achievable rate, so no buffer could ever fill.
        /// </summary>
        public void ObserveSegmentGoodput(long transferredBytes, double elapsedMilliseconds,
            double segmentIntervalMilliseconds)
        {
            if (transferredBytes <= 0 || elapsedMilliseconds < 10) return;
            lock (gate)
                Observe(transferredBytes * 8.0 / elapsedMilliseconds / 1000.0,
                    elapsedMilliseconds, segmentIntervalMilliseconds);
        }

        /// <summary>Applies one goodput reading. The caller holds the lock.</summary>
        void Observe(double measuredMbps, double elapsedMilliseconds,
            double segmentIntervalMilliseconds)
        {
            if (elapsedMilliseconds < segmentIntervalMilliseconds)
            {
                // A transfer that completes inside one media interval did not
                // saturate the interval. Its observed rate is only a lower
                // bound: request startup and a small selected payload must not
                // reduce the bulk-probe capacity and create a low-bitrate
                // feedback loop. It may still reveal additional capacity.
                //
                // Being a bound and not a measurement, it does not join the
                // sample window. An interim reading of a busy period that is
                // still running can be arbitrarily high (all of the bytes so
                // far over a short prefix), and averaging that into the window
                // would hold the estimate above the rate the window went on to
                // sustain.
                if (measuredMbps > estimatedMbps) EstimatedMbps = measuredMbps;
                return;
            }

            // A busy period that misses the segment deadline is a valid
            // congestion sample and is allowed to reduce the estimate.
            AddSample(measuredMbps);
            var harmonic = samples.Count / samples.Sum(x => 1.0 / x);
            // One sample may not set the estimate on its own: it has to be
            // corroborated by its neighbour, so this is the MAXIMUM of the last
            // two samples where it used to be the minimum.
            //
            // Taking the minimum meant a lone reading became policy. On the
            // 2026-08-17 run the estimate fell 136 -> 50 Mbps on a single
            // transfer, the 0.85x request budget dropped under the nine-object
            // scene floor of ~116 Mbps, and every object froze for the 13
            // segments (26 s) the estimate needed to climb back. The link had
            // been 200+ Mbps the whole time. The same cycle ran three times in
            // 148 s for 74 s of stall.
            //
            // A flat cap on the step size was the other candidate and is wrong
            // for trace-shaped runs: a real cliff in the trace has to be
            // followed at full speed, and a 25-35 % ceiling per sample would
            // take five or six segments to track one. Corroboration costs a
            // single extra sample on a genuine drop and rejects an uncorroborated
            // outlier outright.
            var corroborated = samples.Skip(Math.Max(0, samples.Count - 2)).Max();
            EstimatedMbps = Math.Min(harmonic, corroborated);
        }

        void AddSample(double measured)
        {
            if (measured <= 0 || double.IsNaN(measured) || double.IsInfinity(measured)) return;
            samples.Add(measured);
            if (samples.Count > 5) samples.RemoveAt(0);
        }
    }
}
