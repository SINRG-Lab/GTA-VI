using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;

namespace Vs4d.Quest
{
    public enum ObjectPlaybackState { Ok, Missing, Frozen }

    public sealed class ObjectBuffer
    {
        public const string BandwidthDeficitPolicyReason = "frozen-bandwidth-deficit";
        public string Name { get; }
        public float Level { get; private set; }
        public ObjectPlaybackState State { get; private set; } = ObjectPlaybackState.Missing;
        public bool HasPlayableContent { get; private set; }
        public bool FrozenByPolicy { get; private set; }
        public string PolicyFreezeReason { get; private set; }
        public float CurrentStallSeconds { get; private set; }
        public float TotalStallSeconds { get; private set; }
        public float CurrentFrozenSeconds { get; private set; }
        public float TotalFrozenSeconds { get; private set; }
        public float SegmentStallSeconds { get; private set; }
        public int SegmentStallCount { get; private set; }
        public float SegmentFrozenSeconds { get; private set; }
        public int SegmentsDownloaded { get; private set; }
        public int SegmentsSkipped { get; private set; }
        readonly float maxBuffer;
        int policyGeneration;
        int recoveryGeneration = -1;
        long recoveryStartedTimestamp;
        public double LastRecoverySeconds { get; private set; }
        public double TotalRecoverySeconds { get; private set; }
        public double LongestRecoverySeconds { get; private set; }
        public int CompletedRecoveries { get; private set; }

        public bool IsViewPolicyFrozen => FrozenByPolicy
            && PolicyFreezeReason?.StartsWith("predicted-", StringComparison.Ordinal) == true;
        public bool RecoveryPending => recoveryGeneration >= 0;
        public int CurrentRecoveryToken => recoveryGeneration;

        public ObjectBuffer(string name, float maxBuffer = 15f)
        {
            Name = name;
            this.maxBuffer = maxBuffer;
        }

        public void Freeze(string reason = null)
        {
            // Reasserting a cull while a recovery download is in flight cancels
            // that recovery. Its clip may still finish preparing, but its token
            // can no longer make an object visible after a newer view decision.
            if (!FrozenByPolicy || PolicyFreezeReason != reason || RecoveryPending)
            {
                policyGeneration++;
                recoveryGeneration = -1;
                recoveryStartedTimestamp = 0;
            }
            FrozenByPolicy = true;
            PolicyFreezeReason = reason;
            if (State != ObjectPlaybackState.Frozen) CurrentFrozenSeconds = 0;
            State = ObjectPlaybackState.Frozen;
        }

        public void Unfreeze()
        {
            var wasPolicyFrozen = FrozenByPolicy;
            FrozenByPolicy = false;
            PolicyFreezeReason = null;
            recoveryGeneration = -1;
            recoveryStartedTimestamp = 0;
            CurrentFrozenSeconds = 0;
            if (wasPolicyFrozen && State == ObjectPlaybackState.Frozen)
                State = Level > 0 ? ObjectPlaybackState.Ok
                    : HasPlayableContent ? ObjectPlaybackState.Frozen : ObjectPlaybackState.Missing;
        }

        /// <summary>
        /// Starts a current-segment recovery while deliberately retaining the
        /// last presented frame. A newer recovery or cull invalidates the token.
        /// </summary>
        public int BeginViewRecovery()
        {
            if (!IsViewPolicyFrozen) return -1;
            recoveryGeneration = ++policyGeneration;
            recoveryStartedTimestamp = Stopwatch.GetTimestamp();
            return recoveryGeneration;
        }

        public bool IsRecoveryCurrent(int token) => token >= 0
            && FrozenByPolicy && recoveryGeneration == token
            && policyGeneration == token;

        public void CancelViewRecovery(int token)
        {
            if (!IsRecoveryCurrent(token)) return;
            policyGeneration++;
            recoveryGeneration = -1;
            recoveryStartedTimestamp = 0;
        }

        /// <summary>
        /// Replaces stale held credit with the playable remainder of the clip
        /// that was atomically committed at the global playhead.
        /// </summary>
        public bool CompleteViewRecovery(int token, float playableSeconds)
        {
            if (!IsRecoveryCurrent(token)) return false;
            LastRecoverySeconds = recoveryStartedTimestamp <= 0 ? 0
                : Math.Max(0, (Stopwatch.GetTimestamp() - recoveryStartedTimestamp)
                              / (double)Stopwatch.Frequency);
            TotalRecoverySeconds += LastRecoverySeconds;
            LongestRecoverySeconds = Math.Max(
                LongestRecoverySeconds, LastRecoverySeconds);
            CompletedRecoveries++;
            Level = Math.Min(maxBuffer, Math.Max(0, playableSeconds));
            SegmentsDownloaded++;
            HasPlayableContent = true;
            Unfreeze();
            return true;
        }

        public void Add(float seconds)
        {
            Level = Math.Min(maxBuffer, Level + seconds);
            SegmentsDownloaded++;
            HasPlayableContent = true;
            // A transfer selected before the latest culling decision can
            // complete afterward. Its arrival adds useful buffered content,
            // but must not override the newer policy freeze.
            if (FrozenByPolicy)
            {
                State = ObjectPlaybackState.Frozen;
                return;
            }
            if (Level > 0)
            {
                State = ObjectPlaybackState.Ok;
                CurrentStallSeconds = 0;
            }
        }

        public void Skip() => SegmentsSkipped++;

        public void Consume(float seconds)
        {
            // A view-policy freeze holds the current clip, so its matching
            // playback credit must also be held. Draining Level here made an
            // off-screen object wait for a new download after it re-entered,
            // even though its buffered clip had never been played.
            if (FrozenByPolicy)
            {
                State = ObjectPlaybackState.Frozen;
                CurrentFrozenSeconds += seconds;
                TotalFrozenSeconds += seconds;
                SegmentFrozenSeconds += seconds;
                return;
            }
            var played = Math.Min(Level, seconds);
            Level -= played;
            var unplayed = seconds - played;
            if (unplayed <= 0)
            {
                State = ObjectPlaybackState.Ok;
                return;
            }
            if (CurrentStallSeconds <= 0) SegmentStallCount++;
            // Once a complete clip has been presented, starvation holds that
            // clip. It is still accounted as a stall, but it is no longer a
            // missing visual. Missing is reserved for content that has never
            // become playable.
            State = HasPlayableContent
                ? ObjectPlaybackState.Frozen : ObjectPlaybackState.Missing;
            CurrentStallSeconds += unplayed;
            TotalStallSeconds += unplayed;
            SegmentStallSeconds += unplayed;
        }

        public ObjectStallSnapshot TakeSegmentSnapshot()
        {
            var result = new ObjectStallSnapshot
            {
                StallSeconds = SegmentStallSeconds,
                StallCount = SegmentStallCount,
                FrozenSeconds = SegmentFrozenSeconds,
                IsStalling = !FrozenByPolicy && CurrentStallSeconds > 0,
                IsFrozen = State == ObjectPlaybackState.Frozen || FrozenByPolicy,
            };
            SegmentStallSeconds = 0;
            SegmentStallCount = 0;
            SegmentFrozenSeconds = 0;
            return result;
        }
    }

    public sealed class ObjectStallSnapshot
    {
        public float StallSeconds;
        public int StallCount;
        public float FrozenSeconds;
        public bool IsStalling;
        public bool IsFrozen;
    }

    public sealed class SegmentStallSnapshot
    {
        public float TotalStallSeconds;
        public int TotalStallCount;
        public int StallingCount;
        public readonly Dictionary<string, ObjectStallSnapshot> PerObject = new();
    }

    public sealed class ObjectBufferManager
    {
        readonly Dictionary<string, ObjectBuffer> buffers = new();
        readonly float startupTarget;
        readonly float startupGrace;
        float sinceFirstRequest;
        bool requestStarted;
        public bool PlaybackStarted { get; private set; }
        public IReadOnlyDictionary<string, ObjectBuffer> Buffers => buffers;

        public ObjectBufferManager(float startupTarget = 2f, float startupGrace = 3f)
        {
            this.startupTarget = startupTarget;
            this.startupGrace = startupGrace;
        }

        public ObjectBuffer Get(string name)
        {
            if (!buffers.TryGetValue(name, out var value))
                buffers[name] = value = new ObjectBuffer(name);
            return value;
        }

        /// <summary>
        /// Applies the bandwidth policy for the segment at the presentation
        /// head. ABR decisions are made multiple segments ahead, so Select must
        /// not mutate live playback state directly: doing so made a future
        /// deficit suppress an exact clip that was already staged for the
        /// current segment.
        /// </summary>
        public void ApplyBandwidthDeficitPolicy(IEnumerable<string> frozenNames)
        {
            var frozen = frozenNames?.ToHashSet() ?? new HashSet<string>();
            foreach (var pair in buffers)
            {
                var buffer = pair.Value;
                if (frozen.Contains(pair.Key))
                {
                    // A view freeze has stricter atomic-recovery semantics and
                    // must not be replaced by a bandwidth decision.
                    if (!buffer.IsViewPolicyFrozen)
                        buffer.Freeze(ObjectBuffer.BandwidthDeficitPolicyReason);
                }
                else if (buffer.FrozenByPolicy
                         && buffer.PolicyFreezeReason
                         == ObjectBuffer.BandwidthDeficitPolicyReason)
                {
                    buffer.Unfreeze();
                }
            }
        }

        public void Initialize(StreamManifest manifest)
        {
            foreach (var name in manifest.Objects.Keys) Get(name);
            requestStarted = true;
        }

        public void Tick(float elapsed)
        {
            if (!requestStarted) return;
            sinceFirstRequest += elapsed;
            if (!PlaybackStarted)
            {
                var playable = buffers.Values.Where(x => !x.FrozenByPolicy).ToArray();
                if ((playable.Length > 0 && playable.Min(x => x.Level) >= startupTarget)
                    || sinceFirstRequest >= startupGrace)
                {
                    // A completely failed first download must not hang the study
                    // forever. Starting an empty fixed-duration presentation
                    // window produces an honest 100% missing/stall result.
                    PlaybackStarted = true;
                }
            }
            if (!PlaybackStarted) return;
            foreach (var buffer in buffers.Values) buffer.Consume(elapsed);
        }

        public float MinimumLevel
        {
            get
            {
                var playable = buffers.Values.Where(x => !x.FrozenByPolicy).ToArray();
                return playable.Length == 0 ? 0 : playable.Min(x => x.Level);
            }
        }
        public SegmentStallSnapshot TakeSegmentSnapshot()
        {
            var result = new SegmentStallSnapshot();
            foreach (var pair in buffers)
            {
                var item = pair.Value.TakeSegmentSnapshot();
                result.PerObject[pair.Key] = item;
                result.TotalStallSeconds += item.StallSeconds;
                result.TotalStallCount += item.StallCount;
                if (item.IsStalling) result.StallingCount++;
            }
            return result;
        }
    }
}
