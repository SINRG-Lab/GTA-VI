using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;

namespace Vs4d.Quest
{
    /// <summary>
    /// Relays this client's own Unity log to the server.
    ///
    /// The headset has one USB-C port and it carries ethernet during a run, so
    /// `adb logcat` is not available while streaming. Renderer diagnostics -
    /// clip transitions, decoder starvation, dropped backlogs, wedged clips -
    /// are therefore invisible unless they are pushed over the same link as the
    /// rest of the telemetry.
    ///
    /// Unity raises log callbacks on whichever thread wrote the entry, so
    /// entries are queued under a lock and uploaded from <see cref="Tick"/> on
    /// the main thread, the only place a UnityWebRequest may be issued.
    /// </summary>
    public sealed class ServerLogRelay
    {
        // Unity's info channel is mostly engine chatter, and every line this
        // client writes is prefixed, so the prefix is the filter. Warnings and
        // errors are forwarded whatever their source.
        const string ClientPrefix = "Quest ";
        // A failed upload makes Unity log the transport error, which would be
        // queued and trigger the next upload, which fails the same way. Skipping
        // anything naming this endpoint stops an unreachable server from
        // sustaining that loop.
        const string RelayPath = "/api/client-log";
        const int MaxQueued = 500;
        const int MaxBatch = 120;
        const int MaxMessageChars = 800;
        const int MaxStackChars = 400;
        const double FlushIntervalMs = 1000;

        readonly Func<QuestApiClient> api;
        // Time.realtimeSinceStartup is a main-thread-only API and log callbacks
        // arrive on worker threads, so the relay keeps its own clock.
        readonly Stopwatch clock = Stopwatch.StartNew();
        readonly object gate = new();
        readonly List<Dictionary<string, object>> pending = new();
        string broadcastId;
        bool subscribed;
        int lost;
        int sequence;
        double lastFlushMs;
        Task upload = Task.CompletedTask;

        public ServerLogRelay(Func<QuestApiClient> api) => this.api = api;

        public string BroadcastId
        {
            get { lock (gate) return broadcastId; }
            set { lock (gate) broadcastId = value; }
        }

        public void Subscribe()
        {
            if (subscribed) return;
            Application.logMessageReceivedThreaded += OnLogMessage;
            subscribed = true;
        }

        public void Unsubscribe()
        {
            if (!subscribed) return;
            Application.logMessageReceivedThreaded -= OnLogMessage;
            subscribed = false;
        }

        void OnLogMessage(string message, string stackTrace, LogType type)
        {
            if (message == null) return;
            var noteworthy = type != LogType.Log;
            if (!noteworthy && !message.StartsWith(ClientPrefix, StringComparison.Ordinal)) return;
            if (message.Contains(RelayPath)) return;
            var entry = new Dictionary<string, object>
            {
                ["level"] = Level(type),
                ["message"] = Truncate(message, MaxMessageChars),
                ["wallMs"] = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds(),
                ["clientMs"] = Math.Round(clock.Elapsed.TotalMilliseconds, 1),
            };
            if (type == LogType.Exception || type == LogType.Error)
                entry["stack"] = Truncate(stackTrace, MaxStackChars);
            lock (gate)
            {
                entry["seq"] = sequence++;
                pending.Add(entry);
                // Dropping the oldest diagnostics beats growing without bound
                // while the server is unreachable. The count is reported so a
                // gap in the server log is never silent.
                while (pending.Count > MaxQueued)
                {
                    pending.RemoveAt(0);
                    lost++;
                }
            }
        }

        /// <summary>
        /// Uploads a batch if one is due. Must be called from the Unity main
        /// thread. One upload is in flight at a time so entries stay ordered.
        /// </summary>
        public void Tick()
        {
            if (!upload.IsCompleted) return;
            Dictionary<string, object>[] batch;
            int reported;
            string id;
            lock (gate)
            {
                if (pending.Count == 0) return;
                var now = clock.Elapsed.TotalMilliseconds;
                if (pending.Count < MaxBatch && now - lastFlushMs < FlushIntervalMs) return;
                lastFlushMs = now;
                var take = Math.Min(MaxBatch, pending.Count);
                batch = pending.GetRange(0, take).ToArray();
                pending.RemoveRange(0, take);
                reported = lost;
                lost = 0;
                id = broadcastId;
            }
            upload = Send(id, batch, reported);
        }

        async Task Send(string id, Dictionary<string, object>[] entries, int reported)
        {
            try
            {
                var client = api();
                if (client == null) return;
                await client.PostJson("/api/client-log",
                    new { broadcastId = id, entries, lost = reported }, CancellationToken.None);
            }
            catch
            {
                // The relay must never log: Debug here would re-enter the
                // callback that fills this queue and feed back on itself. Count
                // the loss and let the next successful batch report it.
                lock (gate) lost += entries.Length + reported;
            }
        }

        static string Level(LogType type)
        {
            switch (type)
            {
                case LogType.Error:
                case LogType.Exception:
                case LogType.Assert:
                    return "ERROR";
                case LogType.Warning:
                    return "WARN";
                default:
                    return "INFO";
            }
        }

        static string Truncate(string value, int limit) =>
            string.IsNullOrEmpty(value) ? ""
                : value.Length <= limit ? value : value.Substring(0, limit) + "...";
    }
}
