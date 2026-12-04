using System;
using System.Collections.Generic;
using Newtonsoft.Json;

namespace Vs4d.Quest
{
    [Serializable]
    public sealed class StreamConfig
    {
        [JsonProperty("segmentDuration")] public float SegmentDuration { get; set; }
        [JsonProperty("framesPerSegment")] public int FramesPerSegment { get; set; }
        [JsonProperty("segmentIntervalMs")] public int SegmentIntervalMs { get; set; }
        [JsonProperty("totalSegments")] public int TotalSegments { get; set; }
        [JsonProperty("updateIntervalSegments")] public int UpdateIntervalSegments { get; set; }
    }

    /// <summary>
    /// Texture-decode knobs served by the server, applied just before streaming
    /// starts.
    ///
    /// quest-client.json is a Unity Resource baked into the APK, so changing a
    /// decode setting otherwise costs a rebuild and a redeploy of the headset -
    /// which is how a run intended to measure four decode slots was recorded at
    /// eight. Nullable because 0 and -1 are both meaningful here ("leave the key
    /// unset" for operating-rate and priority respectively), so absent has to be
    /// distinguishable from either.
    /// </summary>
    [Serializable]
    public sealed class DecodeTuning
    {
        [JsonProperty("maxVideoDecoders")] public int? MaxVideoDecoders { get; set; }
        [JsonProperty("videoOperatingRate")] public int? VideoOperatingRate { get; set; }
        [JsonProperty("videoPriority")] public int? VideoPriority { get; set; }
        /// <summary>Non-zero runs the capacity sweep instead of streaming.</summary>
        [JsonProperty("benchmark")] public int? Benchmark { get; set; }

        public bool RunBenchmark => (Benchmark ?? 0) != 0;

        public bool IsEmpty => MaxVideoDecoders == null
                               && VideoOperatingRate == null
                               && VideoPriority == null
                               && Benchmark == null;

        public override string ToString()
        {
            var parts = new List<string>();
            if (MaxVideoDecoders != null) parts.Add($"maxVideoDecoders={MaxVideoDecoders}");
            if (VideoOperatingRate != null) parts.Add($"videoOperatingRate={VideoOperatingRate}");
            if (VideoPriority != null) parts.Add($"videoPriority={VideoPriority}");
            if (Benchmark != null) parts.Add($"benchmark={Benchmark}");
            return parts.Count == 0 ? "(nothing)" : string.Join(" ", parts);
        }
    }

    [Serializable]
    public sealed class StreamManifest
    {
        [JsonProperty("bitrateSource")] public string BitrateSource { get; set; }
        [JsonProperty("type")] public string Type { get; set; }
        [JsonProperty("version")] public int Version { get; set; }
        [JsonProperty("segment")] public ManifestSegment Segment { get; set; }
        [JsonProperty("objects")] public Dictionary<string, ManifestObject> Objects { get; set; } = new();
    }

    [Serializable]
    public sealed class ManifestSegment
    {
        [JsonProperty("t")] public int T { get; set; }
        [JsonProperty("fps")] public int Fps { get; set; }
        [JsonProperty("n_frames")] public int FrameCount { get; set; }
        [JsonProperty("duration_s")] public float DurationSeconds { get; set; }
        [JsonProperty("source_segment")] public int SourceSegment { get; set; }
        [JsonProperty("loop")] public bool Loop { get; set; }
    }

    [Serializable]
    public sealed class ManifestObject
    {
        [JsonProperty("source_object")] public string SourceObject { get; set; }
        [JsonProperty("start_number")] public int StartNumber { get; set; } = 1;
        [JsonProperty("weight")] public float Weight { get; set; } = 1f;
        [JsonProperty("representations")] public List<Representation> Representations { get; set; } = new();
    }

    [Serializable]
    public sealed class Representation
    {
        [JsonProperty("id")] public string Id { get; set; }
        [JsonProperty("predicted")] public Prediction Predicted { get; set; }
        [JsonProperty("paths")] public RepresentationPaths Paths { get; set; }
        [JsonProperty("knobs")] public RepresentationKnobs Knobs { get; set; }
    }

    /// <summary>
    /// The ladder axes behind a representation id. Playback never needed these -
    /// it follows whatever the ABR picked - so they were dropped on the floor
    /// until the decode benchmark had to sweep resolution deliberately rather
    /// than take whatever the ladder happened to choose.
    /// </summary>
    [Serializable]
    public sealed class RepresentationKnobs
    {
        [JsonProperty("resolution")] public int Resolution { get; set; }
        [JsonProperty("crf")] public int Crf { get; set; }
        [JsonProperty("qp")] public int Qp { get; set; }
    }

    [Serializable]
    public sealed class Prediction
    {
        [JsonProperty("bitrate_mbps")] public float BitrateMbps { get; set; }
        [JsonProperty("quality")] public float Quality { get; set; }
    }

    [Serializable]
    public sealed class RepresentationPaths
    {
        [JsonProperty("base_dir")] public string BaseDir { get; set; }
        [JsonProperty("texture_mp4s")] public List<string> TextureMp4s { get; set; } = new();
        [JsonProperty("texture_urls")] public List<string> TextureUrls { get; set; } = new();
        [JsonProperty("texture_mp4")] public string TextureMp4 { get; set; }
        [JsonProperty("texture_url")] public string TextureUrl { get; set; }
        [JsonProperty("geometry_drc_pattern")] public string GeometryDrcPattern { get; set; }
        [JsonProperty("geometry_url_pattern")] public string GeometryUrlPattern { get; set; }
    }

    public sealed class ViewPriority
    {
        public bool InFov = true;
        public float Priority = 3f;
        public float Distance = 5f;
        public bool LiveInFov = true;
        public float LiveDistance = 5f;
        public bool Culled;
        public string CullReason;
    }

    public sealed class SkippedObject
    {
        public string ObjectName;
        public string Reason;
        public bool Frozen;
        public float Weight;
        public float BufferLevel;
        public Representation MinimumRepresentation;
    }

    public sealed class AbrSelection
    {
        public readonly Dictionary<string, Representation> Combo = new();
        public readonly Dictionary<string, int> RecoveryTokens = new();
        public readonly List<string> WarmObjects = new();
        public readonly List<SkippedObject> Skipped = new();
        public readonly List<string> FrozenObjects = new();
        public float TotalBitrate;
        public float TotalQuality;
        public bool Deficit;
        public float MinimumSceneBitrate;
        public Dictionary<string, float> Weights;
        public IReadOnlyDictionary<string, ViewPriority> Viewpoints;
    }
}
