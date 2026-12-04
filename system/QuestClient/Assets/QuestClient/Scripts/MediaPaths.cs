using System;
using System.Collections.Generic;
using System.Linq;

namespace Vs4d.Quest
{
    public static class MediaPaths
    {
        public static string AbsoluteUrl(string serverUrl, string asset)
        {
            if (string.IsNullOrWhiteSpace(asset)) return null;
            if (Uri.TryCreate(asset, UriKind.Absolute, out var absolute)
                && (absolute.Scheme == "http" || absolute.Scheme == "https")) return asset;
            var marker = asset.IndexOf("/files/", StringComparison.Ordinal);
            if (marker >= 0) return serverUrl.TrimEnd('/') + asset.Substring(marker);
            marker = asset.IndexOf("files/", StringComparison.Ordinal);
            return marker >= 0 ? serverUrl.TrimEnd('/') + "/" + asset.Substring(marker) : null;
        }

        // The canonical texture is already an MP4-wrapped HEVC Main / yuv420p
        // stream tagged hvc1, which Quest's hardware decoder opens directly.
        // No companion transcode, so this is a plain URL resolve.
        public static IReadOnlyList<string> TextureUrls(string serverUrl, RepresentationPaths paths)
        {
            var assets = paths.TextureUrls?.Count > 0
                ? paths.TextureUrls
                : paths.TextureMp4s?.Count > 0
                    ? paths.TextureMp4s
                    : new[] { string.IsNullOrEmpty(paths.TextureUrl) ? paths.TextureMp4 : paths.TextureUrl }
                        .Where(x => !string.IsNullOrEmpty(x)).ToList();
            var canonical = assets.Select(x => AbsoluteUrl(serverUrl, x))
                .Where(x => x != null).ToArray();
            foreach (var path in canonical)
                if (!path.EndsWith(".mp4", StringComparison.OrdinalIgnoreCase))
                    throw new InvalidOperationException($"unsupported canonical texture path: {path}");
            return canonical;
        }

        public static string TextureUrl(string serverUrl, RepresentationPaths paths) =>
            TextureUrls(serverUrl, paths).SingleOrDefault();

        public static string RepresentationCacheKey(string repId, int startNumber) =>
            $"{repId}-fr{startNumber:D6}";

        // Texture knobs can change while geometry QP stays the same. Use only
        // the geometry filename pattern so those representations share one
        // decoded geometry entry on the headset.
        public static string GeometryCacheKey(Representation rep, int startNumber)
        {
            var pattern = string.IsNullOrEmpty(rep.Paths.GeometryUrlPattern)
                ? rep.Paths.GeometryDrcPattern : rep.Paths.GeometryUrlPattern;
            if (string.IsNullOrWhiteSpace(pattern))
                throw new InvalidOperationException($"representation {rep.Id} has no geometry pattern");
            return GeometryCacheKey(pattern, startNumber);
        }

        // The warm-up pass and live playback must derive identical keys or the
        // pre-decoded entries are never found, so both go through this.
        public static string GeometryCacheKey(string geometryPattern, int startNumber)
        {
            if (string.IsNullOrWhiteSpace(geometryPattern))
                throw new InvalidOperationException("geometry pattern is empty");
            var pattern = geometryPattern;
            var query = pattern.IndexOf('?');
            if (query >= 0) pattern = pattern.Substring(0, query);
            var slash = Math.Max(pattern.LastIndexOf('/'), pattern.LastIndexOf('\\'));
            var filename = slash >= 0 ? pattern.Substring(slash + 1) : pattern;
            return $"{filename}-fr{startNumber:D6}";
        }

        public static string GeometryUrl(string serverUrl, Representation rep, int frameNumber)
        {
            var pattern = string.IsNullOrEmpty(rep.Paths.GeometryUrlPattern)
                ? rep.Paths.GeometryDrcPattern : rep.Paths.GeometryUrlPattern;
            var file = pattern.Replace("%04d", frameNumber.ToString("D4"));
            if (file.StartsWith("/files/", StringComparison.Ordinal) || Uri.IsWellFormedUriString(file, UriKind.Absolute))
                return AbsoluteUrl(serverUrl, file);
            return AbsoluteUrl(serverUrl, rep.Paths.BaseDir.TrimEnd('/') + "/" + file);
        }

        public static string GeometryBundleUrl(string serverUrl, Representation rep,
            int startNumber, int frameCount)
        {
            var pattern = string.IsNullOrEmpty(rep.Paths.GeometryUrlPattern)
                ? rep.Paths.GeometryDrcPattern : rep.Paths.GeometryUrlPattern;
            if (!pattern.Contains("%04d"))
                throw new InvalidOperationException($"representation {rep.Id} geometry is not a frame pattern");
            const string frameToken = "__VS4D_FRAME__";
            var tokenized = pattern.Replace("%04d", frameToken);
            var absolutePattern = tokenized.StartsWith("/files/", StringComparison.Ordinal)
                ? serverUrl.TrimEnd('/') + tokenized
                : AbsoluteUrl(serverUrl, rep.Paths.BaseDir.TrimEnd('/') + "/" + tokenized);
            if (!Uri.TryCreate(absolutePattern, UriKind.Absolute, out var uri)
                || !uri.AbsolutePath.StartsWith("/files/", StringComparison.Ordinal))
                throw new InvalidOperationException($"unsupported geometry bundle pattern: {pattern}");
            return GeometryBundleUrlFromPattern(serverUrl,
                uri.AbsolutePath.Replace(frameToken, "%04d"), startNumber, frameCount);
        }

        // The warm-up plan already carries server-absolute /files/ patterns.
        public static string GeometryBundleUrlFromPattern(string serverUrl,
            string bundlePattern, int startNumber, int frameCount)
        {
            if (string.IsNullOrWhiteSpace(bundlePattern)
                || !bundlePattern.StartsWith("/files/", StringComparison.Ordinal)
                || !bundlePattern.Contains("%04d"))
                throw new InvalidOperationException(
                    $"unsupported geometry bundle pattern: {bundlePattern}");
            return serverUrl.TrimEnd('/') + "/api/geometry-bundle?pattern="
                   + Uri.EscapeDataString(bundlePattern)
                   + $"&start={startNumber}&count={frameCount}";
        }
    }
}
