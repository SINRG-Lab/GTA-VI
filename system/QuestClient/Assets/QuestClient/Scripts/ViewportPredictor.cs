using System;
using System.Collections.Generic;
using UnityEngine;

namespace Vs4d.Quest
{
    // One 6DoF viewport sample: metres for position, degrees for rotation.
    // Angles are normalised to [-180, 180] so regression can unwrap them
    // consistently across the +/-180-degree boundary.
    public struct Pose6Dof
    {
        public float X, Y, Z, Yaw, Pitch, Roll;

        public const int FeatureCount = 6;
        public static readonly string[] FeatureNames =
            { "x", "y", "z", "yaw", "pitch", "roll" };

        public static bool IsAngle(int feature) => feature >= 3;

        public static float NormalizeAngle(float degrees)
        {
            var value = degrees % 360f;
            if (value > 180f) value -= 360f;
            else if (value < -180f) value += 360f;
            return value;
        }

        public static Pose6Dof FromTransform(Vector3 position, Quaternion rotation)
        {
            var euler = rotation.eulerAngles;
            return new Pose6Dof
            {
                X = position.x,
                Y = position.y,
                Z = position.z,
                Pitch = NormalizeAngle(euler.x),
                Yaw = NormalizeAngle(euler.y),
                Roll = NormalizeAngle(euler.z),
            };
        }

        public static Pose6Dof FromFeatures(ReadOnlySpan<double> values) => new()
        {
            X = (float)values[0],
            Y = (float)values[1],
            Z = (float)values[2],
            Yaw = NormalizeAngle((float)values[3]),
            Pitch = NormalizeAngle((float)values[4]),
            Roll = NormalizeAngle((float)values[5]),
        };

        public float this[int feature] => feature switch
        {
            0 => X,
            1 => Y,
            2 => Z,
            3 => Yaw,
            4 => Pitch,
            5 => Roll,
            _ => throw new ArgumentOutOfRangeException(nameof(feature)),
        };

        public Vector3 Position => new(X, Y, Z);
        public Quaternion Rotation => Quaternion.Euler(Pitch, Yaw, Roll);
    }

    // Short-horizon 6DoF predictor for viewport tracking. Ordinary least squares is
    // fitted independently to each pose feature over a bounded history window.
    public sealed class ViewportPredictor
    {
        readonly List<double> times = new();
        readonly List<Pose6Dof> poses = new();

        public float HistoryWindowSeconds { get; private set; }
        public int SampleCount => times.Count;

        /// <summary>
        /// How much of the fitted motion to actually apply: 1 extrapolates the
        /// regression line in full, 0 holds the latest pose.
        ///
        /// Undamped extrapolation is WORSE than holding at every horizon.
        /// Measured over four Quest runs (2026-08-17, 6467 predictions, yaw MAE
        /// in degrees, history window 0.5 s):
        ///
        ///     lead      0.25s  0.5s  1.0s  2.0s
        ///     hold        2.20  4.13  7.47 12.11
        ///     undamped    2.56  5.20 11.05 22.09     <- shipped behaviour
        ///
        /// Head motion arrives in bursts that stop inside the horizon, so a line
        /// fit keeps turning after the head has settled. Damped it beats both:
        /// with a 0.15 s window, 1.41 deg at 0.25 s lead (alpha 0.7), 3.21 deg
        /// at 0.5 s (alpha 0.5), 6.76 deg at 1 s (alpha 0.3). By 2 s lead the
        /// optimum is alpha 0 - nothing about head motion is predictable that
        /// far out.
        ///
        /// The optimum therefore depends on the horizon AND on how much the user
        /// moves (still horizons were 49-84% across those four runs), which is
        /// why ViewportPredictorTuner fits it per user from the pre-stream
        /// look-around instead of hard-coding one value.
        /// </summary>
        public float Damping { get; private set; } = 1f;

        public ViewportPredictor(float historyWindowSeconds = 0.5f)
        {
            if (!(historyWindowSeconds > 0))
                throw new ArgumentOutOfRangeException(nameof(historyWindowSeconds));
            HistoryWindowSeconds = historyWindowSeconds;
        }

        /// <summary>
        /// Applies a tuned window and damping. The window takes effect on the
        /// next Add, so already-buffered samples outside it are trimmed then
        /// rather than discarded now.
        /// </summary>
        public void Configure(float historyWindowSeconds, float damping)
        {
            if (historyWindowSeconds > 0) HistoryWindowSeconds = historyWindowSeconds;
            Damping = Mathf.Clamp01(damping);
        }

        /// <summary>
        /// Blends a prediction back toward the pose it started from. Angles are
        /// shrunk along their shortest signed delta so wrapping survives. Shared
        /// with the tuner so that what is optimised is exactly what runs.
        /// </summary>
        public static Pose6Dof Shrink(Pose6Dof last, Pose6Dof predicted, float damping)
        {
            if (damping >= 1f) return predicted;
            Span<double> blended = stackalloc double[Pose6Dof.FeatureCount];
            for (var feature = 0; feature < Pose6Dof.FeatureCount; feature++)
            {
                var from = last[feature];
                var delta = Pose6Dof.IsAngle(feature)
                    ? Mathf.DeltaAngle(from, predicted[feature])
                    : predicted[feature] - from;
                blended[feature] = from + damping * delta;
            }
            return Pose6Dof.FromFeatures(blended);
        }

        public void Reset()
        {
            times.Clear();
            poses.Clear();
        }

        public void Add(double timeSeconds, Pose6Dof pose)
        {
            // Treat a non-advancing timestamp as a correction to the latest
            // sample instead of placing two observations on the same abscissa.
            if (times.Count > 0 && timeSeconds <= times[times.Count - 1])
            {
                poses[poses.Count - 1] = pose;
                return;
            }

            times.Add(timeSeconds);
            poses.Add(pose);

            // Preserve two samples even after a long hitch so the next sample
            // can establish a slope; application resume explicitly resets the
            // predictor to avoid extrapolating across a sleep gap.
            var cutoff = timeSeconds - HistoryWindowSeconds;
            var drop = 0;
            while (drop < times.Count - 2 && times[drop] < cutoff) drop++;
            if (drop <= 0) return;
            times.RemoveRange(0, drop);
            poses.RemoveRange(0, drop);
        }

        // With insufficient history, prediction degrades safely to holding the
        // latest pose. False is returned only when no sample exists at all.
        public bool TryPredict(double aheadSeconds, out Pose6Dof prediction)
        {
            prediction = default;
            var n = times.Count;
            if (n == 0) return false;

            prediction = poses[n - 1];
            var span = times[n - 1] - times[0];
            if (n < 2 || aheadSeconds <= 0 || span <= 1e-6) return true;

            Span<double> sumY = stackalloc double[Pose6Dof.FeatureCount];
            Span<double> sumTY = stackalloc double[Pose6Dof.FeatureCount];
            Span<double> unwrapped = stackalloc double[Pose6Dof.FeatureCount];
            double sumT = 0;
            double sumTT = 0;

            for (var i = 0; i < n; i++)
            {
                var t = times[i] - times[0];
                sumT += t;
                sumTT += t * t;
                for (var feature = 0; feature < Pose6Dof.FeatureCount; feature++)
                {
                    double value;
                    if (Pose6Dof.IsAngle(feature))
                    {
                        value = i == 0
                            ? 0
                            : unwrapped[feature]
                              + Mathf.DeltaAngle(poses[i - 1][feature], poses[i][feature]);
                        unwrapped[feature] = value;
                    }
                    else
                    {
                        value = poses[i][feature];
                    }

                    sumY[feature] += value;
                    sumTY[feature] += t * value;
                }
            }

            var denominator = n * sumTT - sumT * sumT;
            if (Math.Abs(denominator) < 1e-12) return true;

            Span<double> predicted = stackalloc double[Pose6Dof.FeatureCount];
            var target = span + aheadSeconds;
            for (var feature = 0; feature < Pose6Dof.FeatureCount; feature++)
            {
                var slope = (n * sumTY[feature] - sumT * sumY[feature]) / denominator;
                var intercept = (sumY[feature] - slope * sumT) / n;
                var value = intercept + slope * target;
                predicted[feature] = Pose6Dof.IsAngle(feature)
                    ? poses[0][feature] + value
                    : value;
            }

            prediction = Shrink(poses[n - 1], Pose6Dof.FromFeatures(predicted), Damping);
            return true;
        }

        public static float FeatureError(int feature, float actual, float predicted) =>
            Pose6Dof.IsAngle(feature)
                ? Mathf.DeltaAngle(predicted, actual)
                : actual - predicted;
    }
}
