using System;
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;

namespace Vs4d.Quest
{
    // Acknowledge each marker on the server before entering the next stage.
    // The stopwatch starts after that acknowledgement, excluding its network time.
    sealed class RerfDiagnostic
    {
        readonly QuestApiClient api;
        readonly string broadcastId;
        readonly CancellationToken token;

        public RerfDiagnostic(QuestApiClient api, string broadcastId, CancellationToken token)
        {
            this.api = api;
            this.broadcastId = broadcastId;
            this.token = token;
        }

        public Task Mark(string stage, string phase, double? elapsedMs = null, string detail = null)
        {
            token.ThrowIfCancellationRequested();
            var message = $"ReRF UMA0 frame 0 | {stage} {phase}"
                + (elapsedMs.HasValue ? $" {elapsedMs:F2} ms" : "") + (detail == null ? "" : " | " + detail);
            return api.PostJson("/api/client-log", new { broadcastId, entries = new[] { new {
                level = phase == "failed" ? "ERROR" : "INFO", message, diagnostic = "rerf-hold",
                subject = "UMA0", frame = 0, stage, phase, elapsedMs, detail,
                timestamp = DateTime.UtcNow.ToString("O")
            } } }, token);
        }

        public async Task Measure(string stage, Func<Task> work)
        {
            await Mark(stage, "started");
            token.ThrowIfCancellationRequested();
            var clock = Stopwatch.StartNew();
            try { await work(); }
            catch (Exception error) when (!token.IsCancellationRequested)
            {
                await Mark(stage, "failed", clock.Elapsed.TotalMilliseconds, error.GetBaseException().Message);
                throw;
            }
            await Mark(stage, "completed", clock.Elapsed.TotalMilliseconds);
        }
    }
}
