using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;
using Debug = UnityEngine.Debug;

namespace Vs4d.Quest
{
    // Matches a 12-byte Unity vertex stream:
    //   POSITION = UNorm16 x4, TEXCOORD0 = UNorm16 x2.
    // The unused position W keeps the vertex stride aligned to four bytes.
    [StructLayout(LayoutKind.Sequential, Pack = 2)]
    public struct PackedGeometryVertex
    {
        public ushort X, Y, Z, W;
        public ushort U, V;

        public PackedGeometryVertex(ushort x, ushort y, ushort z, ushort u, ushort v)
        {
            X = x; Y = y; Z = z; W = ushort.MaxValue;
            U = u; V = v;
        }
    }

    public sealed class PackedGeometryFrame
    {
        public PackedGeometryVertex[] Vertices;
        public ushort[] Indices16;
        public int[] Indices32;
        public Bounds Bounds;
        public Vector2 UvMin;
        public Vector2 UvSize;

        public int IndexCount => Indices16 != null ? Indices16.Length : Indices32?.Length ?? 0;
        public bool Uses32BitIndices => Indices32 != null;

        /// <summary>
        /// What this frame costs to keep resident. A windowed clip holds a
        /// handful of frames instead of all sixty, so the window needs to be
        /// able to say how big it is.
        /// </summary>
        public long ByteCount => (long)(Vertices?.Length ?? 0) * 12
                                 + (long)IndexCount * (Uses32BitIndices ? 4 : 2);

        public static PackedGeometryFrame FromDecoded(DecodedMeshData source)
        {
            if (source?.Vertices == null || source.Vertices.Length == 0)
                throw new InvalidDataException("decoded geometry contains no vertices");
            if (source.Indices == null || source.Indices.Length == 0)
                throw new InvalidDataException("decoded geometry contains no indices");

            var min = source.Vertices[0];
            var max = min;
            for (var i = 1; i < source.Vertices.Length; i++)
            {
                min = Vector3.Min(min, source.Vertices[i]);
                max = Vector3.Max(max, source.Vertices[i]);
            }
            var size = max - min;

            var hasUvs = source.Uvs != null && source.Uvs.Length == source.Vertices.Length;
            var uvMin = hasUvs ? source.Uvs[0] : Vector2.zero;
            var uvMax = uvMin;
            if (hasUvs)
            {
                for (var i = 1; i < source.Uvs.Length; i++)
                {
                    uvMin = Vector2.Min(uvMin, source.Uvs[i]);
                    uvMax = Vector2.Max(uvMax, source.Uvs[i]);
                }
            }
            var uvSize = uvMax - uvMin;
            var vertices = new PackedGeometryVertex[source.Vertices.Length];
            for (var i = 0; i < vertices.Length; i++)
            {
                var point = source.Vertices[i];
                var uv = hasUvs ? source.Uvs[i] : Vector2.zero;
                vertices[i] = new PackedGeometryVertex(
                    Quantize(point.x, min.x, size.x),
                    Quantize(point.y, min.y, size.y),
                    Quantize(point.z, min.z, size.z),
                    Quantize(uv.x, uvMin.x, uvSize.x),
                    Quantize(uv.y, uvMin.y, uvSize.y));
            }

            var frame = new PackedGeometryFrame
            {
                Vertices = vertices,
                Bounds = new Bounds((min + max) * 0.5f, size),
                UvMin = uvMin,
                UvSize = uvSize,
            };
            if (vertices.Length <= ushort.MaxValue)
            {
                frame.Indices16 = new ushort[source.Indices.Length];
                for (var i = 0; i < source.Indices.Length; i++)
                {
                    var index = source.Indices[i];
                    if (index < 0 || index >= vertices.Length)
                        throw new InvalidDataException($"geometry index {index} is outside {vertices.Length} vertices");
                    frame.Indices16[i] = (ushort)index;
                }
            }
            else
            {
                frame.Indices32 = (int[])source.Indices.Clone();
            }
            return frame;
        }

        static ushort Quantize(float value, float minimum, float size)
        {
            if (float.IsNaN(value) || float.IsInfinity(value)) return 0;
            if (Math.Abs(size) < 1e-12f) return 0;
            var normalized = Math.Max(0.0, Math.Min(1.0, (value - minimum) / size));
            return (ushort)Math.Round(normalized * ushort.MaxValue);
        }
    }

    /// <summary>
    /// Persistent, Quest-local decoded geometry cache. Files live below
    /// Application.persistentDataPath in the installed Android application's
    /// storage; they are not Unity project assets and are not written to the
    /// development computer by a Quest player build.
    /// </summary>
    public sealed class DecodedGeometryCache
    {
        internal const uint Magic = 0x47443456; // "V4DG" in little endian
        internal const int Version = 1;
        internal const int VertexStride = 12;
        readonly string root;
        readonly long maximumBytes;
        readonly SemaphoreSlim readGate = new(2, 2);
        readonly SemaphoreSlim writeGate = new(1, 1);
        long cachedBytes;
        int entryCount;

        public string Root => root;
        public long CachedBytes => Interlocked.Read(ref cachedBytes);
        public long MaximumBytes => maximumBytes;

        public DecodedGeometryCache(float maximumGb, float geometryScale, string rootOverride = null,
            string sharedRoot = null)
        {
            var scaleKey = geometryScale.ToString("R", CultureInfo.InvariantCulture)
                .Replace('-', 'm').Replace('.', '_');
            // The version and scale keys stay inside whichever root is used, so
            // a format or unit change still invalidates cleanly. The configured
            // shared root already names the cache, so only the keys go under it;
            // app-scoped storage needs the full relative path.
            var keys = Path.Combine($"v{Version}", $"scale-{scaleKey}");
            root = rootOverride
                   ?? ResolveSharedRoot(sharedRoot, keys)
                   ?? Path.Combine(Application.persistentDataPath,
                       "decoded-geometry-cache", keys);
            maximumBytes = (long)(Math.Max(1f, maximumGb) * 1_000_000_000L);
            Directory.CreateDirectory(root);
            foreach (var temporary in Directory.GetFiles(root, "*.tmp-*", SearchOption.AllDirectories))
            {
                try { File.Delete(temporary); }
                catch { /* A prior interrupted write is harmless. */ }
            }
            var entries = new DirectoryInfo(root).GetFiles("*.v4dg", SearchOption.AllDirectories);
            cachedBytes = entries.Sum(file => file.Length);
            entryCount = entries.Length;
            Debug.Log($"Quest decoded geometry cache: {root}; "
                      + $"entries={entries.Length}, used={cachedBytes / 1_000_000_000.0:F2}/"
                      + $"{maximumBytes / 1_000_000_000.0:F1} GB");
            RescueStrandedCache(keys);
        }

        /// <summary>
        /// Counters are tracked in memory. Every segment reported cache status
        /// twice, and rescanning a multi-thousand-entry cache tree from the
        /// Unity main thread cost more than the reporting was worth. Pass
        /// includeEntries only for diagnostics.
        /// </summary>
        /// <summary>
        /// Uses the configured shared-storage root only if it is genuinely
        /// writable. On Android 11+ that needs All-files access, which a
        /// sideloaded build may not have been granted yet; silently caching to
        /// app-scoped storage instead is far better than failing to start, but
        /// it is logged loudly because the pre-warmed entries live in the
        /// shared root.
        /// </summary>
        static string ResolveSharedRoot(string sharedRoot, string keys)
        {
            if (string.IsNullOrWhiteSpace(sharedRoot)) return null;
            var candidate = Path.Combine(sharedRoot.Trim(), keys);
            try
            {
                Directory.CreateDirectory(candidate);
                var probe = Path.Combine(candidate, ".writable");
                File.WriteAllBytes(probe, Array.Empty<byte>());
                File.Delete(probe);
                AdoptMisplacedCache(sharedRoot.Trim(), keys, candidate);
                Debug.Log($"Quest decoded geometry cache uses shared storage: {candidate} "
                          + "(survives APK reinstall)");
                return candidate;
            }
            catch (Exception error)
            {
                Debug.LogWarning($"Quest cannot write the shared geometry cache root "
                                 + $"{candidate}: {error.Message}. allFilesAccess="
                                 + $"{AndroidStorageAccess.HasAllFilesAccess()}. Falling back to "
                                 + "app storage, which Android ERASES ON UNINSTALL. Grant access "
                                 + $"in the app (the warm-cache action prompts) or run: "
                                 + AndroidStorageAccess.AdbGrantCommand);
                return null;
            }
        }

        /// <summary>
        /// The single most expensive silent failure here is warming ~38 GB into
        /// one root and then reading from another, so say so out loud rather
        /// than quietly re-decoding everything.
        /// </summary>
        void RescueStrandedCache(string keys)
        {
            var appScoped = Path.Combine(Application.persistentDataPath,
                "decoded-geometry-cache", keys);
            try
            {
                if (Path.GetFullPath(appScoped) == Path.GetFullPath(root)
                    || !Directory.Exists(appScoped)) return;
                var stranded = Directory.GetFiles(appScoped, "*.v4dg", SearchOption.AllDirectories);
                if (stranded.Length == 0) return;
                // Unity's persistentDataPath and the shared root are both on
                // /storage/emulated/0, so these are renames rather than a 38 GB
                // copy. Entries warmed before All-files access was granted are
                // carried over instead of being erased by the next uninstall.
                var moved = 0;
                foreach (var file in stranded)
                {
                    var destination = Path.Combine(root, Path.GetRelativePath(appScoped, file));
                    if (File.Exists(destination)) { File.Delete(file); continue; }
                    Directory.CreateDirectory(Path.GetDirectoryName(destination));
                    try { File.Move(file, destination); moved++; }
                    catch (Exception error)
                    {
                        Debug.LogWarning($"Quest could not migrate {file}: {error.Message}");
                    }
                }
                if (moved == 0) return;
                var rescued = new DirectoryInfo(root).GetFiles("*.v4dg", SearchOption.AllDirectories);
                cachedBytes = rescued.Sum(file => file.Length);
                entryCount = rescued.Length;
                Debug.Log($"Quest migrated {moved} geometry cache entries out of app-scoped "
                          + $"storage into {root}; they now survive an uninstall. "
                          + $"entries={entryCount}, used={cachedBytes / 1_000_000_000.0:F2} GB");
            }
            catch (Exception error)
            {
                Debug.LogWarning($"Quest stranded-cache migration: {error.Message}");
            }
        }

        /// <summary>
        /// An earlier build repeated the "decoded-geometry-cache" segment under
        /// the configured shared root. Rescue anything warmed there instead of
        /// silently orphaning it and re-decoding every entry.
        /// </summary>
        static void AdoptMisplacedCache(string sharedRoot, string keys, string candidate)
        {
            var misplaced = Path.Combine(sharedRoot, "decoded-geometry-cache", keys);
            try
            {
                if (!Directory.Exists(misplaced)
                    || Path.GetFullPath(misplaced) == Path.GetFullPath(candidate)) return;
                var orphaned = Directory.GetFiles(misplaced, "*.v4dg", SearchOption.AllDirectories);
                if (orphaned.Length == 0) return;
                if (Directory.GetFiles(candidate, "*.v4dg", SearchOption.AllDirectories).Length > 0)
                {
                    Debug.LogWarning($"Quest found {orphaned.Length} geometry cache entries at the "
                                     + $"superseded path {misplaced}; the active cache is not empty "
                                     + "so they were left alone. Delete that directory to reclaim space.");
                    return;
                }
                foreach (var file in orphaned)
                {
                    var relative = Path.GetRelativePath(misplaced, file);
                    var destination = Path.Combine(candidate, relative);
                    Directory.CreateDirectory(Path.GetDirectoryName(destination));
                    File.Move(file, destination);
                }
                Directory.Delete(misplaced, true);
                Debug.Log($"Quest adopted {orphaned.Length} geometry cache entries "
                          + $"from {misplaced} into {candidate}");
            }
            catch (Exception error)
            {
                Debug.LogWarning($"Quest could not adopt the superseded geometry cache "
                                 + $"{misplaced}: {error.Message}");
            }
        }

        public GeometryCacheSnapshot Snapshot(bool includeEntries = false)
        {
            var files = includeEntries
                ? new DirectoryInfo(root).GetFiles("*.v4dg", SearchOption.AllDirectories)
                : null;
            return new GeometryCacheSnapshot
            {
                Root = root,
                EntryCount = files?.Length ?? Volatile.Read(ref entryCount),
                CachedBytes = Interlocked.Read(ref cachedBytes),
                MaximumBytes = maximumBytes,
                Entries = files == null
                    ? Array.Empty<string>()
                    : files.Select(file => Path.GetRelativePath(root, file.FullName)
                            .Replace(Path.DirectorySeparatorChar, '/'))
                        .OrderBy(value => value).ToArray(),
            };
        }

        public bool Contains(string objectName, string cacheKey)
        {
            var path = CachePath(objectName, cacheKey);
            try
            {
                using var stream = new FileStream(path, FileMode.Open, FileAccess.Read,
                    FileShare.Read, 4096, FileOptions.SequentialScan);
                using var reader = new BinaryReader(stream);
                return reader.ReadUInt32() == Magic
                       && reader.ReadInt32() == Version
                       && reader.ReadInt32() > 0
                       && reader.ReadInt64() == stream.Length;
            }
            catch { return false; }
        }

        public async Task<List<PackedGeometryFrame>> LoadAsync(string objectName, string cacheKey)
        {
            // Two sequential read-ahead streams keep the flash busy without
            // turning nine object files into small interleaved random reads.
            await readGate.WaitAsync();
            try { return await Task.Run(() => Load(objectName, cacheKey)); }
            finally { readGate.Release(); }
        }

        public async Task StoreAsync(string objectName, string cacheKey,
            IReadOnlyList<PackedGeometryFrame> frames)
        {
            await writeGate.WaitAsync();
            try
            {
                if (Contains(objectName, cacheKey)) return;
                await Task.Run(() => Store(objectName, cacheKey, frames));
            }
            finally { writeGate.Release(); }
        }

        string CachePath(string objectName, string cacheKey) =>
            Path.Combine(root, Safe(objectName), Safe(cacheKey) + ".v4dg");

        List<PackedGeometryFrame> Load(string objectName, string cacheKey)
        {
            var path = CachePath(objectName, cacheKey);
            if (!File.Exists(path)) return null;
            var watch = Stopwatch.StartNew();
            try
            {
                using var stream = new FileStream(path, FileMode.Open, FileAccess.Read,
                    FileShare.Read, 1024 * 1024, FileOptions.SequentialScan);
                using var reader = new BinaryReader(stream);
                if (reader.ReadUInt32() != Magic || reader.ReadInt32() != Version)
                    throw new InvalidDataException("decoded geometry cache header is incompatible");
                var frameCount = reader.ReadInt32();
                var expectedLength = reader.ReadInt64();
                if (frameCount <= 0 || frameCount > 10_000 || expectedLength != stream.Length)
                    throw new InvalidDataException("decoded geometry cache length is invalid");
                var frames = new List<PackedGeometryFrame>(frameCount);
                for (var frameIndex = 0; frameIndex < frameCount; frameIndex++)
                    frames.Add(ReadFrame(reader, frameIndex));
                if (stream.Position != stream.Length)
                    throw new InvalidDataException("decoded geometry cache contains trailing data");
                File.SetLastWriteTimeUtc(path, DateTime.UtcNow);
                watch.Stop();
                Debug.Log($"Quest geometry cache hit {objectName}/{cacheKey}: "
                          + $"{frames.Count} frames, {stream.Length / 1_000_000.0:F1} MB in {watch.ElapsedMilliseconds} ms");
                return frames;
            }
            catch (Exception error)
            {
                Debug.LogWarning($"Quest discarded corrupt geometry cache {path}: {error.Message}");
                DeleteTracked(path);
                return null;
            }
        }

        /// <summary>
        /// Reads one frame record from the current stream position. Shared by the
        /// whole-entry load and the streaming reader so there is one definition
        /// of the on-disk record.
        /// </summary>
        internal static PackedGeometryFrame ReadFrame(BinaryReader reader, int frameIndex)
        {
            var vertexCount = reader.ReadInt32();
            var indexCount = reader.ReadInt32();
            var indexSize = reader.ReadByte();
            reader.ReadBytes(3);
            if (vertexCount <= 0 || indexCount <= 0 || (indexSize != 2 && indexSize != 4))
                throw new InvalidDataException($"decoded geometry frame {frameIndex} has invalid counts");
            var bounds = new Bounds(ReadVector3(reader), ReadVector3(reader));
            var uvMin = ReadVector2(reader);
            var uvSize = ReadVector2(reader);
            var vertices = FromBytes<PackedGeometryVertex>(ReadExactly(reader,
                checked(vertexCount * VertexStride)), vertexCount);
            var frame = new PackedGeometryFrame
            {
                Vertices = vertices,
                Bounds = bounds,
                UvMin = uvMin,
                UvSize = uvSize,
            };
            var indexBytes = ReadExactly(reader, checked(indexCount * indexSize));
            if (indexSize == 2)
            {
                frame.Indices16 = new ushort[indexCount];
                Buffer.BlockCopy(indexBytes, 0, frame.Indices16, 0, indexBytes.Length);
            }
            else
            {
                frame.Indices32 = new int[indexCount];
                Buffer.BlockCopy(indexBytes, 0, frame.Indices32, 0, indexBytes.Length);
            }
            return frame;
        }

        /// <summary>
        /// Opens a cache entry for frame-at-a-time reading instead of loading all
        /// sixty frames at once. Returns null on a miss, exactly like LoadAsync,
        /// so the caller can fall back to decoding.
        /// </summary>
        public GeometryFrameReader OpenReader(string objectName, string cacheKey)
        {
            var path = CachePath(objectName, cacheKey);
            if (!File.Exists(path)) return null;
            try
            {
                var opened = new GeometryFrameReader(path, $"{objectName}/{cacheKey}");
                File.SetLastWriteTimeUtc(path, DateTime.UtcNow);
                return opened;
            }
            catch (Exception error)
            {
                Debug.LogWarning($"Quest discarded corrupt geometry cache {path}: {error.Message}");
                DeleteTracked(path);
                return null;
            }
        }

        void Store(string objectName, string cacheKey, IReadOnlyList<PackedGeometryFrame> frames)
        {
            if (frames == null || frames.Count == 0) return;
            var path = CachePath(objectName, cacheKey);
            Directory.CreateDirectory(Path.GetDirectoryName(path));
            var temporary = path + ".tmp-" + Guid.NewGuid().ToString("N");
            var expectedLength = ComputeLength(frames);
            var watch = Stopwatch.StartNew();
            try
            {
                using (var stream = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write,
                           FileShare.None, 1024 * 1024, FileOptions.SequentialScan))
                using (var writer = new BinaryWriter(stream))
                {
                    writer.Write(Magic);
                    writer.Write(Version);
                    writer.Write(frames.Count);
                    writer.Write(expectedLength);
                    foreach (var frame in frames)
                    {
                        writer.Write(frame.Vertices.Length);
                        writer.Write(frame.IndexCount);
                        writer.Write((byte)(frame.Uses32BitIndices ? 4 : 2));
                        writer.Write(new byte[3]);
                        Write(writer, frame.Bounds.center);
                        Write(writer, frame.Bounds.size);
                        Write(writer, frame.UvMin);
                        Write(writer, frame.UvSize);
                        writer.Write(ToBytes(frame.Vertices));
                        if (frame.Uses32BitIndices) writer.Write(ToBytes(frame.Indices32));
                        else writer.Write(ToBytes(frame.Indices16));
                    }
                    writer.Flush();
                    stream.Flush(true);
                    if (stream.Length != expectedLength)
                        throw new InvalidDataException($"geometry cache wrote {stream.Length}, expected {expectedLength}");
                }
                if (File.Exists(path)) DeleteTracked(path);
                File.Move(temporary, path);
                Interlocked.Add(ref cachedBytes, expectedLength);
                Interlocked.Increment(ref entryCount);
                Prune(path);
                watch.Stop();
                Debug.Log($"Quest geometry cache stored {objectName}/{cacheKey}: "
                          + $"{frames.Count} frames, {expectedLength / 1_000_000.0:F1} MB in {watch.ElapsedMilliseconds} ms");
            }
            finally
            {
                try { if (File.Exists(temporary)) File.Delete(temporary); } catch { }
            }
        }

        static long ComputeLength(IReadOnlyList<PackedGeometryFrame> frames)
        {
            long length = sizeof(uint) + sizeof(int) + sizeof(int) + sizeof(long);
            foreach (var frame in frames)
            {
                // Counts/index width/reserved + bounds + UV quantization range.
                length += 12 + 24 + 16;
                length += checked((long)frame.Vertices.Length * VertexStride);
                length += checked((long)frame.IndexCount * (frame.Uses32BitIndices ? 4 : 2));
            }
            return length;
        }

        void Prune(string protectedPath)
        {
            if (Interlocked.Read(ref cachedBytes) <= maximumBytes) return;
            var files = new DirectoryInfo(root).GetFiles("*.v4dg", SearchOption.AllDirectories);
            foreach (var file in files.Where(file => file.FullName != protectedPath)
                         .OrderBy(file => file.LastWriteTimeUtc))
            {
                if (Interlocked.Read(ref cachedBytes) <= maximumBytes) break;
                try { DeleteTracked(file.FullName); }
                catch (Exception error) { Debug.LogWarning($"geometry cache prune {file.FullName}: {error.Message}"); }
            }
        }

        void DeleteTracked(string path)
        {
            try
            {
                if (!File.Exists(path)) return;
                var length = new FileInfo(path).Length;
                File.Delete(path);
                Interlocked.Add(ref cachedBytes, -length);
                Interlocked.Decrement(ref entryCount);
            }
            catch { /* Cache eviction/corruption recovery is best effort. */ }
        }

        static string Safe(string value) => new(value.Select(c =>
            char.IsLetterOrDigit(c) || "._-".Contains(c) ? c : '-').ToArray());

        static byte[] ReadExactly(BinaryReader reader, int count)
        {
            var bytes = reader.ReadBytes(count);
            if (bytes.Length != count) throw new EndOfStreamException();
            return bytes;
        }

        static byte[] ToBytes<T>(T[] values) where T : struct
        {
            var bytes = new byte[checked(values.Length * Marshal.SizeOf<T>())];
            if (bytes.Length == 0) return bytes;
            var handle = GCHandle.Alloc(values, GCHandleType.Pinned);
            try { Marshal.Copy(handle.AddrOfPinnedObject(), bytes, 0, bytes.Length); }
            finally { handle.Free(); }
            return bytes;
        }

        static T[] FromBytes<T>(byte[] bytes, int count) where T : struct
        {
            var values = new T[count];
            if (bytes.Length == 0) return values;
            if (bytes.Length != checked(count * Marshal.SizeOf<T>()))
                throw new InvalidDataException("packed geometry element size mismatch");
            var handle = GCHandle.Alloc(values, GCHandleType.Pinned);
            try { Marshal.Copy(bytes, 0, handle.AddrOfPinnedObject(), bytes.Length); }
            finally { handle.Free(); }
            return values;
        }

        static byte[] ToBytes(ushort[] values)
        {
            var bytes = new byte[checked(values.Length * sizeof(ushort))];
            Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
            return bytes;
        }

        static byte[] ToBytes(int[] values)
        {
            var bytes = new byte[checked(values.Length * sizeof(int))];
            Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
            return bytes;
        }

        static void Write(BinaryWriter writer, Vector3 value)
        { writer.Write(value.x); writer.Write(value.y); writer.Write(value.z); }
        static void Write(BinaryWriter writer, Vector2 value)
        { writer.Write(value.x); writer.Write(value.y); }
        static Vector3 ReadVector3(BinaryReader reader) =>
            new(reader.ReadSingle(), reader.ReadSingle(), reader.ReadSingle());
        static Vector2 ReadVector2(BinaryReader reader) =>
            new(reader.ReadSingle(), reader.ReadSingle());
    }

    /// <summary>
    /// Hands back one cached frame at a time instead of materializing a whole
    /// entry.
    ///
    /// Playback only ever moves forward inside a clip, so this never seeks: the
    /// file stays open and frames come out in order, which keeps the read
    /// pattern sequential and lets a segment cost a window of frames rather than
    /// all sixty. At res960 that is roughly 9 MB per object instead of 55 MB,
    /// and it no longer scales with how many segments are buffered.
    ///
    /// The on-disk format is untouched - nothing here needs an offset table
    /// because nothing seeks - so an already warmed cache stays valid.
    /// </summary>
    public sealed class GeometryFrameReader : IDisposable
    {
        readonly FileStream stream;
        readonly BinaryReader reader;
        public string Label { get; }
        public int FrameCount { get; }
        public int NextFrame { get; private set; }

        internal GeometryFrameReader(string path, string label)
        {
            Label = label;
            stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read,
                512 * 1024, FileOptions.SequentialScan);
            try
            {
                reader = new BinaryReader(stream);
                if (reader.ReadUInt32() != DecodedGeometryCache.Magic
                    || reader.ReadInt32() != DecodedGeometryCache.Version)
                    throw new InvalidDataException("decoded geometry cache header is incompatible");
                FrameCount = reader.ReadInt32();
                var expectedLength = reader.ReadInt64();
                if (FrameCount <= 0 || FrameCount > 10_000 || expectedLength != stream.Length)
                    throw new InvalidDataException("decoded geometry cache length is invalid");
            }
            catch
            {
                stream.Dispose();
                throw;
            }
        }

        /// <summary>Next frame in order, or null once the entry is exhausted.</summary>
        public PackedGeometryFrame ReadNext()
        {
            if (NextFrame >= FrameCount) return null;
            var frame = DecodedGeometryCache.ReadFrame(reader, NextFrame);
            NextFrame++;
            return frame;
        }

        public void Dispose()
        {
            try { reader?.Dispose(); } catch { /* closing a read handle is best effort */ }
            try { stream?.Dispose(); } catch { }
        }
    }

    public sealed class GeometryCacheSnapshot
    {
        public string Root;
        public int EntryCount;
        public long CachedBytes;
        public long MaximumBytes;
        public string[] Entries = Array.Empty<string>();

        public string Summary => $"{EntryCount} entries, "
                                 + $"{CachedBytes / 1_000_000_000.0:F2}/"
                                 + $"{MaximumBytes / 1_000_000_000.0:F1} GB";
    }
}
