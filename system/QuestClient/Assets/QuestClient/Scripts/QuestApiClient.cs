using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;
using Newtonsoft.Json;
using UnityEngine.Networking;

namespace Vs4d.Quest
{
    public sealed class QuestApiClient
    {
        readonly string serverUrl;
        public QuestApiClient(string serverUrl) => this.serverUrl = serverUrl.TrimEnd('/');

        public Task<StreamConfig> GetConfig(CancellationToken token) =>
            GetJson<StreamConfig>("/api/config", token);

        public Task<QuestLaunchProfile> GetQuestLaunchProfile(CancellationToken token) =>
            GetJson<QuestLaunchProfile>("/api/quest-launch", token);

        public Task<DecodeTuning> GetDecodeTuning(CancellationToken token) =>
            GetJson<DecodeTuning>("/api/decode-tuning", token);

        public Task<OfflineTrajectoryPayload> GetOfflineTrajectory(
            string broadcastId, CancellationToken token) =>
            GetJson<OfflineTrajectoryPayload>("/api/offline-trajectory/"
                + Uri.EscapeDataString(broadcastId ?? ""), token);

        public Task<GroundTruthBandwidthSample> GetGroundTruthBandwidth(
            string broadcastId, CancellationToken token) =>
            GetJson<GroundTruthBandwidthSample>("/api/ground-truth-bandwidth/"
                + Uri.EscapeDataString(broadcastId ?? ""), token);

        public Task<StreamManifest> GetManifest(CancellationToken token) =>
            GetJson<StreamManifest>("/api/manifest", token);

        public Task<StreamManifest> GetManifest(int segmentId, string broadcastId,
            CancellationToken token, float? budgetMbps = null) => GetJson<StreamManifest>(
                $"/api/manifest?seg={segmentId}&broadcastId="
                + Uri.EscapeDataString(broadcastId ?? "")
                + (budgetMbps.HasValue ? "&budgetMbps=" + budgetMbps.Value.ToString("R",
                    System.Globalization.CultureInfo.InvariantCulture) : ""), token);

        public async Task<string> StartBroadcast(string label, CancellationToken token,
            string pipeline = "mesh", string baselineHost = null, int baselinePort = 0,
            string datasetManifest = null, string scene = null,
            string[] sceneObjects = null, string skybox = null,
            string studyTrial = null, string studyMethod = null,
            string participantId = null, int studyTrialIndex = 0, int studyTotalTrials = 0,
            string studyProtocolVersion = null, float plannedDurationSeconds = 0,
            object client = null, object clientConfiguration = null)
        {
            var response = await PostJson<Dictionary<string, string>>(
                "/api/broadcast/start",
                new
                {
                    algorithm = pipeline == "mesh" ? "mckp-abr-realtime-quest" : pipeline,
                    label, pipeline, baselineHost, baselinePort, datasetManifest,
                    scene, sceneObjects, skybox, studyTrial, studyMethod,
                    participantId, studyTrialIndex, studyTotalTrials, studyProtocolVersion,
                    plannedDurationSeconds, client, clientConfiguration
                }, token);
            return response["broadcastId"];
        }

        public async Task<T> GetJson<T>(string path, CancellationToken token)
        {
            using var request = UnityWebRequest.Get(serverUrl + path);
            await Send(request, token);
            return JsonConvert.DeserializeObject<T>(request.downloadHandler.text);
        }

        public async Task<T> PostJson<T>(string path, object body, CancellationToken token)
        {
            using var request = new UnityWebRequest(serverUrl + path, "POST");
            request.uploadHandler = new UploadHandlerRaw(Encoding.UTF8.GetBytes(JsonConvert.SerializeObject(body)));
            request.downloadHandler = new DownloadHandlerBuffer();
            request.SetRequestHeader("Content-Type", "application/json");
            await Send(request, token);
            if (typeof(T) == typeof(object) || string.IsNullOrWhiteSpace(request.downloadHandler.text)) return default;
            return JsonConvert.DeserializeObject<T>(request.downloadHandler.text);
        }

        public Task PostJson(string path, object body, CancellationToken token) =>
            PostJson<object>(path, body, token);

        public async Task<double> MeasureBandwidthMbps(int megabytes, CancellationToken token)
        {
            var requestedBytes = Math.Max(1, Math.Min(64, megabytes)) * 1_000_000;
            // A native buffer handler accumulates the probe on UnityWebRequest's
            // worker thread. A managed DownloadHandlerScript would only receive
            // bytes while the Unity main thread pumps, so it measured main-thread
            // pumping rate rather than link capacity.
            using var request = new UnityWebRequest(
                serverUrl + $"/api/bandwidth-probe?bytes={requestedBytes}", "GET")
            { downloadHandler = new DownloadHandlerBuffer() };
            request.SetRequestHeader("Cache-Control", "no-store");
            var watch = Stopwatch.StartNew();
            await Send(request, token);
            watch.Stop();
            return watch.Elapsed.TotalMilliseconds > 0
                ? request.downloadedBytes * 8.0 / watch.Elapsed.TotalMilliseconds / 1000.0 : 0;
        }

        public async Task<DownloadResult> Download(string url, string destination,
            Action<int> onBytes, CancellationToken token, Action<Func<long>> trackProgress = null)
        {
            var temporary = destination + ".part";
            await Task.Run(() =>
            {
                Directory.CreateDirectory(Path.GetDirectoryName(destination));
                if (File.Exists(temporary)) File.Delete(temporary);
            }, token);
            long bytes;
            // DownloadHandlerFile writes to storage from UnityWebRequest's native
            // worker thread. The previous managed handler copied every media byte
            // through the Unity main thread and fsynced there, so ~80 MB per
            // segment competed directly with rendering and the segment clock.
            using (var request = new UnityWebRequest(url, "GET")
                   { downloadHandler = new DownloadHandlerFile(temporary) { removeFileOnAbort = true } })
            {
                trackProgress?.Invoke(() => (long)request.downloadedBytes);
                try { await Send(request, token); }
                catch
                {
                    Discard(temporary);
                    throw;
                }
                finally { trackProgress?.Invoke(null); }
                bytes = (long)request.downloadedBytes;
            }
            await Task.Run(() =>
            {
                if (File.Exists(destination)) File.Delete(destination);
                File.Move(temporary, destination);
            }, token);
            // Per-chunk progress is unavailable with the native handler. The
            // estimator only sums bytes over a busy window, so one report per
            // completed transfer produces the same goodput.
            if (bytes > 0) onBytes?.Invoke((int)Math.Min(int.MaxValue, bytes));
            return new DownloadResult { Path = destination, Bytes = bytes };
        }

        static void Discard(string path)
        {
            try { if (File.Exists(path)) File.Delete(path); }
            catch { /* A partial transfer is replaced by the next attempt. */ }
        }

        static Task Send(UnityWebRequest request, CancellationToken token)
        {
            // Completion-driven rather than a Task.Yield spin: with dozens of
            // concurrent transfers the old loop re-posted a continuation to the
            // Unity main thread for every request on every frame.
            token.ThrowIfCancellationRequested();
            var completion = new TaskCompletionSource<bool>(
                TaskCreationOptions.RunContinuationsAsynchronously);
            var operation = request.SendWebRequest();
            var registration = token.Register(() =>
            {
                try { request.Abort(); } catch { /* Already finished. */ }
            });
            void Finish()
            {
                registration.Dispose();
                if (token.IsCancellationRequested)
                    completion.TrySetCanceled(token);
                else if (request.result != UnityWebRequest.Result.Success)
                {
                    var endpoint = Uri.TryCreate(request.url, UriKind.Absolute, out var parsed)
                        ? parsed.PathAndQuery : "request";
                    var detail = ResponseError(request);
                    completion.TrySetException(new IOException(
                        $"HTTP {request.responseCode} {endpoint}: {detail}"));
                }
                else completion.TrySetResult(true);
            }
            // A request that failed synchronously never raises completed again.
            if (operation.isDone) Finish();
            else operation.completed += _ => Finish();
            return completion.Task;
        }

        static string ResponseError(UnityWebRequest request)
        {
            var response = request.downloadHandler?.text;
            if (!string.IsNullOrWhiteSpace(response))
            {
                try
                {
                    var body = JsonConvert.DeserializeObject<Dictionary<string, object>>(response);
                    if (body != null && body.TryGetValue("error", out var error)
                        && !string.IsNullOrWhiteSpace(error?.ToString()))
                        return error.ToString();
                }
                catch (JsonException) { /* Fall back to the transport error below. */ }
            }
            return string.IsNullOrWhiteSpace(request.error) ? "request failed" : request.error;
        }
    }

    public sealed class DownloadResult
    {
        public string Path;
        public long Bytes;
    }

    [Serializable]
    public sealed class OfflineTrajectoryPayload
    {
        public int schemaVersion;
        public string coordinateSpace;
        public string sourceBroadcastId;
        // v1: [playback seconds, Unity-world x, y, z, yaw, pitch, roll]
        // v2: [playback seconds, 16 column-major Open3D extrinsic values]
        public double[][] samples = Array.Empty<double[]>();
    }

    [Serializable]
    public sealed class GroundTruthBandwidthSample
    {
        public string broadcastId;
        public double bandwidthMbps;
        public double elapsedSeconds;
        public string serverReceivedAt;
    }
}
