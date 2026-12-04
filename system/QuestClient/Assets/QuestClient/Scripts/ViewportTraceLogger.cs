using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;

namespace Vs4d.Quest
{
    // Records each measured pose beside the prediction made one prediction
    // window earlier and aimed at that sample time.
    public sealed class ViewportTraceLogger : IDisposable
    {
        public const string CsvHeader =
            "t_s,playback_s,presentation_slot,scene,streaming,broadcast_id,x,y,z,yaw,pitch,roll," +
            "pred_valid,pred_made_at_s,pred_target_s,pred_x,pred_y,pred_z,pred_yaw,pred_pitch,pred_roll";
        const int FlushEveryRows = 180;

        readonly Queue<Pending> pending = new();
        readonly List<string> uploadRows = new();
        readonly double[] absoluteErrorSum = new double[Pose6Dof.FeatureCount];
        readonly StringBuilder line = new(256);
        readonly double leadSeconds;
        readonly double startSeconds;
        readonly double historyWindowSeconds;
        readonly double sampleRateHz;
        readonly string runLabel;
        StreamWriter writer;
        long rows;
        long resolvedRows;
        int sinceFlush;

        public string CsvPath { get; }
        public long Rows => rows;
        public int PendingUploadRows => uploadRows.Count;

        public ViewportTraceLogger(double startSeconds, double predictionWindowSeconds,
            double historyWindowSeconds, double sampleRateHz, string runLabel)
        {
            this.startSeconds = startSeconds;
            this.historyWindowSeconds = historyWindowSeconds;
            this.sampleRateHz = sampleRateHz;
            this.runLabel = runLabel;
            leadSeconds = predictionWindowSeconds;
            var directory = Path.Combine(Application.persistentDataPath, "viewport-traces");
            Directory.CreateDirectory(directory);
            var stamp = DateTime.Now.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
            CsvPath = Path.Combine(directory, $"viewport_{Safe(runLabel)}_{stamp}.csv");
            writer = new StreamWriter(
                new FileStream(CsvPath, FileMode.Create, FileAccess.Write, FileShare.Read, 1 << 16))
            {
                AutoFlush = false,
            };
            writer.WriteLine(CsvHeader);
            WriteMeta(final: false);
            Debug.Log($"Quest viewport trace: {CsvPath}");
        }

        public void Record(double timeSeconds, Pose6Dof actual, bool hasPrediction,
            Pose6Dof prediction, string scene, bool streaming, string broadcastId,
            double playbackSeconds = -1, long presentationSlot = -1)
        {
            if (writer == null) return;

            var resolved = false;
            var due = default(Pending);
            while (pending.Count > 0 && pending.Peek().TargetSeconds <= timeSeconds)
            {
                due = pending.Dequeue();
                resolved = true;
            }

            line.Clear();
            Append(line, timeSeconds - startSeconds);
            if (playbackSeconds >= 0) Append(line.Append(','), playbackSeconds);
            else line.Append(',');
            if (presentationSlot >= 0) line.Append(',').Append(presentationSlot);
            else line.Append(',');
            line.Append(',').Append(Safe(scene));
            line.Append(',').Append(streaming ? 1 : 0);
            line.Append(',').Append(Safe(broadcastId));
            for (var feature = 0; feature < Pose6Dof.FeatureCount; feature++)
                Append(line.Append(','), actual[feature]);
            line.Append(',').Append(resolved ? 1 : 0);
            if (resolved)
            {
                Append(line.Append(','), due.MadeAtSeconds - startSeconds);
                Append(line.Append(','), due.TargetSeconds - startSeconds);
                for (var feature = 0; feature < Pose6Dof.FeatureCount; feature++)
                {
                    Append(line.Append(','), due.Pose[feature]);
                    absoluteErrorSum[feature] += Math.Abs(
                        ViewportPredictor.FeatureError(feature, actual[feature], due.Pose[feature]));
                }
                resolvedRows++;
            }
            else
            {
                line.Append(",,,,,,,,");
            }

            var csvRow = line.ToString();
            writer.WriteLine(csvRow);
            // Only streaming rows belong to a server broadcast. Pre-run pose
            // history remains useful in the local trace but has no run-scoped
            // destination on the server.
            if (streaming && !string.IsNullOrEmpty(broadcastId))
                uploadRows.Add(csvRow);
            rows++;
            if (++sinceFlush >= FlushEveryRows)
            {
                sinceFlush = 0;
                writer.Flush();
            }

            if (!hasPrediction) return;
            pending.Enqueue(new Pending
            {
                MadeAtSeconds = timeSeconds,
                TargetSeconds = timeSeconds + leadSeconds,
                Pose = prediction,
            });
        }

        public string[] TakeUploadRows(int maximumRows)
        {
            var count = Math.Min(Math.Max(0, maximumRows), uploadRows.Count);
            if (count == 0) return Array.Empty<string>();
            var result = uploadRows.GetRange(0, count).ToArray();
            uploadRows.RemoveRange(0, count);
            return result;
        }

        public bool TryGetMeanAbsoluteError(out double positionMetres, out double yawDegrees)
        {
            positionMetres = yawDegrees = 0;
            if (resolvedRows == 0) return false;
            positionMetres = (absoluteErrorSum[0] + absoluteErrorSum[1]
                              + absoluteErrorSum[2]) / (3.0 * resolvedRows);
            yawDegrees = absoluteErrorSum[3] / resolvedRows;
            return true;
        }

        public void Flush()
        {
            if (writer == null) return;
            sinceFlush = 0;
            writer.Flush();
            FinalizeMeta();
        }

        public void Dispose()
        {
            if (writer == null) return;
            var open = writer;
            writer = null;
            try
            {
                open.Flush();
                open.Dispose();
                FinalizeMeta();
            }
            catch (Exception error)
            {
                Debug.LogWarning($"viewport trace close: {error.Message}");
            }
            Debug.Log($"Quest viewport trace closed: {rows} rows ({resolvedRows} with a matured "
                      + $"prediction) at {CsvPath}");
        }

        void WriteMeta(bool final)
        {
            var errors = new StringBuilder();
            if (final)
                for (var feature = 0; feature < Pose6Dof.FeatureCount; feature++)
                {
                    if (feature > 0) errors.Append(',');
                    errors.Append('"').Append(Pose6Dof.FeatureNames[feature]).Append("\":");
                    Append(errors, resolvedRows == 0
                        ? 0 : absoluteErrorSum[feature] / resolvedRows);
                }
            var meta = new StringBuilder()
                .Append("{\n  \"runLabel\": \"").Append(Safe(runLabel)).Append("\",\n")
                .Append("  \"startedWallClock\": \"")
                .Append(DateTime.Now.ToString("O", CultureInfo.InvariantCulture)).Append("\",\n")
                .Append("  \"historyWindowSec\": ").Append(Format(historyWindowSeconds)).Append(",\n")
                .Append("  \"predictionWindowSec\": ").Append(Format(leadSeconds)).Append(",\n")
                .Append("  \"sampleRateHz\": ").Append(Format(sampleRateHz)).Append(",\n")
                .Append("  \"angleRange\": \"[-180,180] degrees, shortest-arc error\",\n")
                .Append("  \"rows\": ").Append(rows).Append(",\n")
                .Append("  \"rowsWithPrediction\": ").Append(resolvedRows);
            if (final)
                meta.Append(",\n  \"meanAbsoluteError\": {").Append(errors).Append('}');
            meta.Append("\n}\n");
            try
            {
                File.WriteAllText(Path.ChangeExtension(CsvPath, ".meta.json"), meta.ToString());
            }
            catch (Exception error)
            {
                Debug.LogWarning($"viewport meta: {error.Message}");
            }
        }

        public void FinalizeMeta() => WriteMeta(final: true);

        static void Append(StringBuilder target, double value) => target.Append(Format(value));

        static string Format(double value) =>
            value.ToString("0.######", CultureInfo.InvariantCulture);

        static string Safe(string value)
        {
            if (string.IsNullOrEmpty(value)) return "";
            var result = new StringBuilder(value.Length);
            foreach (var character in value)
                result.Append(char.IsLetterOrDigit(character)
                              || character == '.' || character == '_'
                              || character == '-' ? character : '-');
            return result.ToString();
        }

        struct Pending
        {
            public double MadeAtSeconds;
            public double TargetSeconds;
            public Pose6Dof Pose;
        }
    }
}
