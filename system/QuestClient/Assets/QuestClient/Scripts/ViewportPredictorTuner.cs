using System;
using System.Collections.Generic;
using UnityEngine;

namespace Vs4d.Quest
{
    /// <summary>
    /// Fits the predictor's history window and damping to this user, from the
    /// pose history collected while they look around the scene before the run
    /// starts.
    ///
    /// There is nothing to "train" in the predictor itself - it is a stateless
    /// least-squares fit over a rolling window, recomputed per call - so the
    /// pre-stream phase is spent choosing its two hyperparameters instead. That
    /// is worth doing because the optimum is not universal: across four Quest
    /// runs the fraction of half-second horizons in which the head barely moved
    /// ranged from 49% to 84%, and the best damping tracks that.
    ///
    /// Scoring is on yaw alone. Yaw is what moves an object in or out of the
    /// frustum and what changes its screen portion, which is what the ladder
    /// weights are computed from; position error over these horizons is 8-70 mm
    /// against object distances of 3-15 m, so it cannot change a weight.
    /// </summary>
    public sealed class ViewportPredictorTuner
    {
        // Shorter windows won on the recorded traces at every horizon (0.15 s
        // beat 0.5 s by 1.19 deg at a 0.5 s lead), but a very short window is
        // noise-sensitive on a jittery tracker, so the shipped 0.5 s stays a
        // candidate rather than being ruled out a priori.
        public static readonly float[] CandidateWindows = { 0.15f, 0.25f, 0.5f };

        public static readonly float[] CandidateDampings =
            { 0f, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.85f, 1f };

        /// <summary>Below this there is not enough history to fit anything.</summary>
        public const int MinimumSamples = 60;

        /// <summary>
        /// Fraction of horizons that must show real head rotation before a
        /// damping above zero can be justified. A user who stood still while
        /// looking around tells us nothing about their motion, and holding is
        /// both the safe answer and the right one for a still user.
        /// </summary>
        public const float MinimumMovingFraction = 0.05f;

        /// <summary>Degrees of yaw change over the horizon that counts as motion.</summary>
        const float MovingThresholdDegrees = 2f;

        /// <summary>A target sample this far past the horizon is a tracking hitch.</summary>
        const double TargetToleranceSeconds = 0.5;

        /// <summary>Bounds the look-around buffer; 90 s at 36 Hz is ~3240.</summary>
        const int MaximumSamples = 4096;

        public readonly struct Result
        {
            public float WindowSeconds { get; }
            public float Damping { get; }
            public float YawMaeDegrees { get; }
            public float HoldYawMaeDegrees { get; }
            public int Samples { get; }
            public float MovingFraction { get; }

            public Result(float windowSeconds, float damping, float yawMae,
                float holdYawMae, int samples, float movingFraction)
            {
                WindowSeconds = windowSeconds;
                Damping = damping;
                YawMaeDegrees = yawMae;
                HoldYawMaeDegrees = holdYawMae;
                Samples = samples;
                MovingFraction = movingFraction;
            }

            /// <summary>How much better than holding the latest pose, in percent.</summary>
            public float GainOverHoldPercent => HoldYawMaeDegrees > 0
                ? 100f * (HoldYawMaeDegrees - YawMaeDegrees) / HoldYawMaeDegrees
                : 0f;

            public override string ToString() =>
                $"window={WindowSeconds:F2}s damping={Damping:F2} "
                + $"yawMAE={YawMaeDegrees:F2}deg (hold {HoldYawMaeDegrees:F2}deg, "
                + $"{GainOverHoldPercent:+0.0;-0.0}%) from {Samples} samples, "
                + $"{100f * MovingFraction:F0}% moving";
        }

        readonly List<double> times = new();
        readonly List<Pose6Dof> poses = new();

        public int SampleCount => times.Count;

        public void Add(double timeSeconds, Pose6Dof pose)
        {
            if (times.Count > 0 && timeSeconds <= times[times.Count - 1])
            {
                poses[poses.Count - 1] = pose;
                return;
            }
            times.Add(timeSeconds);
            poses.Add(pose);
            if (times.Count <= MaximumSamples) return;
            var drop = times.Count - MaximumSamples;
            times.RemoveRange(0, drop);
            poses.RemoveRange(0, drop);
        }

        public void Clear()
        {
            times.Clear();
            poses.Clear();
        }

        public bool TrySelect(float leadSeconds, out Result result) =>
            TrySelect(times, poses, leadSeconds, out result);

        /// <summary>
        /// Picks the (window, damping) pair with the lowest yaw error at this
        /// lead, replaying the real predictor over the collected history so the
        /// score is the error the run would actually have seen. Returns false
        /// when the history cannot justify a choice, in which case the caller
        /// should hold the latest pose.
        /// </summary>
        public static bool TrySelect(IReadOnlyList<double> times,
            IReadOnlyList<Pose6Dof> poses, float leadSeconds, out Result result)
        {
            result = default;
            var n = Math.Min(times.Count, poses.Count);
            if (n < MinimumSamples || leadSeconds <= 0) return false;

            // Targets are resolved exactly as the trace logger resolves them: the
            // first sample at or past the horizon.
            var targets = new int[n];
            var moving = 0;
            var scored = 0;
            var j = 0;
            for (var i = 0; i < n; i++)
            {
                targets[i] = -1;
                var target = times[i] + leadSeconds;
                if (j < i) j = i;
                while (j < n && times[j] < target) j++;
                if (j >= n) break;
                if (times[j] - target > TargetToleranceSeconds) continue;
                targets[i] = j;
                scored++;
                if (Mathf.Abs(ViewportPredictor.FeatureError(
                        3, poses[j][3], poses[i][3])) > MovingThresholdDegrees)
                    moving++;
            }
            if (scored < MinimumSamples) return false;

            var movingFraction = (float)moving / scored;
            var holdError = 0.0;
            for (var i = 0; i < n; i++)
            {
                if (targets[i] < 0) continue;
                holdError += Mathf.Abs(ViewportPredictor.FeatureError(
                    3, poses[targets[i]][3], poses[i][3]));
            }
            var holdMae = (float)(holdError / scored);

            if (movingFraction < MinimumMovingFraction)
            {
                // Not enough motion to distinguish the candidates. Report the
                // hold baseline so the caller can log why it is holding.
                result = new Result(CandidateWindows[0], 0f, holdMae, holdMae,
                    scored, movingFraction);
                return false;
            }

            var bestWindow = CandidateWindows[0];
            var bestDamping = 0f;
            var bestMae = holdMae;
            foreach (var window in CandidateWindows)
            {
                // Replay the undamped predictor once per window; damping is a
                // post-hoc blend of the same fit, so every candidate damping is
                // scored from these predictions.
                var predictor = new ViewportPredictor(window);
                var undamped = new Pose6Dof[n];
                var valid = new bool[n];
                for (var i = 0; i < n; i++)
                {
                    predictor.Add(times[i], poses[i]);
                    valid[i] = predictor.TryPredict(leadSeconds, out undamped[i]);
                }

                foreach (var damping in CandidateDampings)
                {
                    var sum = 0.0;
                    var count = 0;
                    for (var i = 0; i < n; i++)
                    {
                        if (targets[i] < 0 || !valid[i]) continue;
                        var predicted = ViewportPredictor.Shrink(
                            poses[i], undamped[i], damping);
                        sum += Mathf.Abs(ViewportPredictor.FeatureError(
                            3, poses[targets[i]][3], predicted[3]));
                        count++;
                    }
                    if (count == 0) continue;
                    var mae = (float)(sum / count);
                    // Strictly better only: ties keep the lower damping, which
                    // is the setting that degrades more gracefully if this user's
                    // motion during the run differs from their look-around.
                    if (mae < bestMae)
                    {
                        bestMae = mae;
                        bestDamping = damping;
                        bestWindow = window;
                    }
                }
            }

            result = new Result(bestWindow, bestDamping, bestMae, holdMae, scored,
                movingFraction);
            return true;
        }
    }
}
