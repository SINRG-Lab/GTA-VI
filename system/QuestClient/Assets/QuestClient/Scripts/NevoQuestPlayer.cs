using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Newtonsoft.Json;
using UnityEngine;
using UnityEngine.Networking;

namespace Vs4d.Quest
{
    [Serializable]
    public sealed class NevoCatalog
    {
        public string format;
        public int version;
        public bool offlineOnly;
        public int fps;
        public int frameCount;
        public int evaluationFrameLimit;
        public int viewCount;
        public string renderingApproximation;
        public string viewpointPolicy;
        public NevoCatalogObject[] objects = Array.Empty<NevoCatalogObject>();
    }

    [Serializable]
    public sealed class NevoCatalogObject
    {
        public ushort objectId;
        public string name;
        public string model;
        public long modelBytes;
        public long[] segmentBytes;
        public int[] dims;
        public float[] lower, upper, transform;
        public float step, interval, actShift, maskThreshold;
        public string[] segments;
        public float[] position;
        public float[] size;
        public NevoCatalogFrame[] frames = Array.Empty<NevoCatalogFrame>();
    }

    [Serializable]
    public sealed class NevoCatalogFrame
    {
        public int frame;
        public string file;
        public int offset;
        public long encodedBytes;
        public NevoCatalogView[] views = Array.Empty<NevoCatalogView>();
    }

    [Serializable]
    public sealed class NevoCatalogView
    {
        public int view;
        public float yawDegrees;
        public string file;
        public int width;
        public int height;
        public long exportBytes;
    }

    public sealed class NevoObjectFrame
    {
        public ushort ObjectId;
        public string Name;
        public int Frame;
        public int View;
        public float YawDegrees;
        public Vector3 Position;
        public Vector2 Size;
        public Texture2D Texture;
        public long EncodedBytes;
        public long ExportBytes;
    }

    public sealed class NevoPresentedFrame
    {
        public int Frame;
        public int Objects;
        public long EncodedBytes;
        public long ExportBytes;
        public int VisibleObjects;
    }

    public sealed class NevoStreamSegment : IDisposable
    {
        internal readonly Dictionary<string, NevoObjectFrame[]> Frames;
        internal readonly Dictionary<string, int> SelectedViews;
        internal readonly RerfSegment Volume;
        internal NevoStreamSegment(int segment,RerfSegment volume)
            : this(segment,new Dictionary<string,NevoObjectFrame[]>(),new Dictionary<string,int>())
        {
            Volume=volume;
        }
        public int LogicalSegment { get; }
        public IReadOnlyCollection<string> ObjectNames => Volume == null ? (IReadOnlyCollection<string>)Frames.Keys : Volume.Objects.Select(o=>o.name).ToArray();
        public IReadOnlyDictionary<string, int> Views => SelectedViews;

        internal NevoStreamSegment(int logicalSegment,
            Dictionary<string, NevoObjectFrame[]> frames,
            Dictionary<string, int> selectedViews)
        {
            LogicalSegment = logicalSegment;
            Frames = frames;
            SelectedViews = selectedViews;
        }

        public void Dispose()
        {
            foreach (var texture in Frames.Values.SelectMany(value => value)
                         .Select(value => value?.Texture).Where(value => value != null))
                UnityEngine.Object.Destroy(texture);
            Frames.Clear();
        }
    }

    /// <summary>Loads ReRF volume segments or legacy sprite catalogs.</summary>
    public sealed class NevoQuestPlayer : IDisposable
    {
        public const int MaximumEvaluationFrames = VisualSourceWindow.MaximumFrames;
        readonly NevoRenderer renderer;
        readonly string baseUrl;
        readonly Dictionary<string, NevoObjectFrame[]> frames = new();
        NevoStreamSegment activeSegment;
        long downloadedBytes;
        RerfStream volume;
        internal const string HoldManifest = "nevo-rerf/uma0-hold/catalog.json";
        internal bool IsHoldCatalog => Catalog?.format == "vs4d-nevo-rerf-hold";
        internal Task HoldFirstFrame(RerfDiagnostic diagnostic, CancellationToken token)
            => volume.HoldFirstFrame(diagnostic, token);

        readonly HashSet<string> proxyModels = new();
        public bool IsReRFProxy => Catalog?.format == "vs4d-nevo-rerf-proxy";
        public bool UsesFieldSchedule => IsReRFProxy || IsRadianceField;
        public long FieldTransferBytes { get; private set; }
        public SortedDictionary<int, long> RequiredSegmentBytes { get; } = new();
        readonly Dictionary<int, HashSet<string>> requestedPaths = new();
        public bool IsRadianceField => volume != null;
        public long UploadedBytes => volume?.UploadedBytes ?? renderer.UploadedBytes;
        public int VisibleObjectCount => volume?.Visible ?? renderer.VisibleObjectCount;

        public string CatalogSha256 { get; private set; }
        public NevoCatalog Catalog { get; private set; }
        public int FrameCount => Catalog?.frameCount ?? 0;
        public long DownloadedBytes => Interlocked.Read(ref downloadedBytes);
        public IReadOnlyCollection<string> ActiveObjectNames => activeSegment?.ObjectNames ?? (IReadOnlyCollection<string>)frames.Keys;
        public IReadOnlyDictionary<string, int> ActiveViews =>
            activeSegment?.Views ?? new Dictionary<string, int>();

        public NevoQuestPlayer(string mediaHost, int mediaPort, NevoRenderer renderer)
        {
            if (string.IsNullOrWhiteSpace(mediaHost))
                throw new ArgumentException("NeVo media host is empty", nameof(mediaHost));
            baseUrl = $"http://{mediaHost.Trim()}:{mediaPort}";
            this.renderer = renderer ?? throw new ArgumentNullException(nameof(renderer));
        }

        public async Task Load(CancellationToken token, IEnumerable<string> selectedObjects,
            Action<int, int> progress = null)
        {
            await LoadCatalog(token);
            var requested = (selectedObjects ?? Array.Empty<string>()).ToArray();
            var segment = await DownloadSegment(0, token,
                requested.Length == 0 ? null : requested, progress);
            if (segment.ObjectNames.Count == 0) throw new InvalidDataException("no NeVo objects selected");
            ActivateSegment(segment);
        }

        public async Task LoadCatalog(CancellationToken token)
        {
            if (Catalog != null) return;
            var catalogBytes = await Get("catalog.json", token, null);
            Catalog = JsonConvert.DeserializeObject<NevoCatalog>(
                System.Text.Encoding.UTF8.GetString(catalogBytes));
            ValidateCatalog(Catalog);
            if (IsReRFProxy)
            {
                using var sha = System.Security.Cryptography.SHA256.Create();
                CatalogSha256 = BitConverter.ToString(sha.ComputeHash(catalogBytes)).Replace("-", "").ToLowerInvariant();
            }
            if (Catalog.format=="vs4d-nevo-rerf-quest" || IsHoldCatalog)
                volume=new RerfStream(Catalog, renderer, (path, ct, segment) => Get(path, ct, segment));
        }

        public async Task<NevoStreamSegment> DownloadSegment(int logicalSegment,
            CancellationToken token, IEnumerable<string> selectedObjects,
            Action<int, int> progress = null, Vector3? viewerPosition = null, int windowFrames = 0)
        {
            if (Catalog == null) throw new InvalidOperationException("load the NeVo catalog first");
            if (volume!=null) return await volume.Download(logicalSegment,
                windowFrames==0 ? Catalog.frameCount : windowFrames,selectedObjects,token);
            var selectAll = selectedObjects == null;
            var names = new HashSet<string>(selectedObjects ?? Array.Empty<string>(),
                StringComparer.Ordinal);
            var objects = Catalog.objects.Where(value => selectAll || names.Contains(value.name))
                .ToArray();
            var missing = names.Except(objects.Select(value => value.name)).ToArray();
            if (missing.Length > 0)
                throw new InvalidDataException("NeVo catalog lacks " + string.Join(", ", missing));
            if (windowFrames == 0) windowFrames = Catalog.frameCount;
            var first = VisualSourceWindow.FirstFrame(logicalSegment, windowFrames, Catalog.frameCount);
            var total = objects.Length * windowFrames;
            var loaded = 0;
            var selectedViews = objects.ToDictionary(value => value.name, value =>
                SelectView(viewerPosition ?? Vector3.zero,
                    Vector3From(value.position, "position", value.name), Catalog.viewCount));
            var sequences = objects.ToDictionary(o => o.name, o => new NevoObjectFrame[Catalog.frameCount]);
            void Decode(NevoCatalogObject obj, NevoCatalogFrame entry, NevoCatalogView view, byte[] payload)
            {
                int frame = entry.frame;
                var texture = new Texture2D(2, 2, TextureFormat.RGBA32, false, false)
                {
                    name = $"NeVo {obj.name} frame {frame}",
                    wrapMode = TextureWrapMode.Clamp,
                    filterMode = FilterMode.Bilinear
                };
                sequences[obj.name][frame] = new NevoObjectFrame
                {
                    ObjectId = obj.objectId, Name = obj.name, Frame = frame,
                    View = view.view, YawDegrees = view.yawDegrees, Texture = texture,
                    Position = Vector3From(obj.position, "position", obj.name),
                    Size = Vector2From(obj.size, "size", obj.name),
                    EncodedBytes = entry.encodedBytes, ExportBytes = payload.LongLength
                };
                if (!ImageConversion.LoadImage(texture, payload, true) ||
                    texture.width != view.width || texture.height != view.height)
                    throw new InvalidDataException($"Invalid NeVo preview {view.file}");
                progress?.Invoke(++loaded, total);
            }

            async Task DownloadLegacy(NevoCatalogObject obj)
            {
                for (int i = first; i < first + windowFrames; i++)
                {
                    var entry = obj.frames.Single(f => f.frame == i);
                    var view = entry.views.Single(v => v.view == selectedViews[obj.name]);
                    Decode(obj, entry, view, await Get(view.file, token, logicalSegment));
                }
            }

            int FirstRequiredSegment(NevoCatalogObject subject)
            {
                int perLoop = Catalog.frameCount / windowFrames;
                bool warm = activeSegment != null && activeSegment.LogicalSegment / perLoop == logicalSegment / perLoop
                    && Catalog.objects.Any(o => o.model == subject.model && activeSegment.Frames.ContainsKey(o.name));
                return warm ? first / Catalog.fps : 0;
            }

            async Task DownloadField(IGrouping<string, NevoCatalogObject> group)
            {
                var subject = group.First();
                if (!proxyModels.Contains(subject.model))
                {
                    var model = await Get(subject.model, token, null, field: true);
                    if (model.LongLength != subject.modelBytes)
                        throw new InvalidDataException("Incomplete ReRF model " + subject.model);
                    proxyModels.Add(subject.model);
                }
                for (int s = FirstRequiredSegment(subject); s <= (first + windowFrames - 1) / Catalog.fps; s++)
                {
                    string temporary = Path.Combine(Application.temporaryCachePath, Guid.NewGuid() + ".zip");
                    try
                    {
                        // Spool on disk so concurrent subjects do not allocate entire ReRF segments in RAM.
                        using (var request = new UnityWebRequest(Url(subject.segments[s], logicalSegment), "GET"))
                        {
                            request.downloadHandler = new DownloadHandlerFile(temporary);
                            try { await Receive(request, token); }
                            finally { CountFieldTransfer(request); }
                        }
                        var bytes = new FileInfo(temporary).Length;
                        if (bytes != subject.segmentBytes[s])
                            throw new InvalidDataException("Incomplete ReRF proxy segment " + subject.segments[s]);
                        using var file = File.OpenRead(temporary);
                        using var archive = new ZipArchive(file, ZipArchiveMode.Read);
                        int start = Math.Max(first, s * Catalog.fps);
                        int stop = Math.Min(first + windowFrames, (s + 1) * Catalog.fps);
                        var uploadClock = System.Diagnostics.Stopwatch.StartNew();
                        foreach (var o in group)
                            for (int i = start; i < stop; i++)
                            {
                                token.ThrowIfCancellationRequested();
                                var v = o.frames[i].views.Single(item => item.view == selectedViews[o.name]);
                                var member = archive.GetEntry(v.file);
                                if (member == null || member.Length != v.exportBytes)
                                    throw new InvalidDataException("Missing ReRF preview " + v.file);
                                using var stream = member.Open();
                                using var image = new MemoryStream((int)member.Length);
                                stream.CopyTo(image);
                                Decode(o, o.frames[i], v, image.GetBuffer());
                                // Keep the UI responsive while uploading a whole segment.
                                if (uploadClock.ElapsedMilliseconds >= 8)
                                {
                                    await Task.Yield();
                                    uploadClock.Restart();
                                }
                            }
                    }
                    finally { File.Delete(temporary); }
                }
            }
            var segment = new NevoStreamSegment(logicalSegment, sequences, selectedViews);
            try
            {
                if (IsReRFProxy)
                {
                    var groups = objects.GroupBy(o => o.model).ToArray();
                    if (!requestedPaths.TryGetValue(logicalSegment, out var paths))
                    {
                        requestedPaths.Add(logicalSegment, paths = new HashSet<string>());
                        RequiredSegmentBytes.Add(logicalSegment, 0);
                    }
                    // A retried window can select a different subject. Count each distinct
                    // requested dependency once in nominal demand, and every byte on the wire.
                    foreach (var group in groups)
                    {
                        var o = group.First();
                        if (!proxyModels.Contains(o.model) && paths.Add(o.model))
                            RequiredSegmentBytes[logicalSegment] += o.modelBytes;
                        for (int s = FirstRequiredSegment(o); s <= (first + windowFrames - 1) / Catalog.fps; s++)
                            if (paths.Add(o.segments[s])) RequiredSegmentBytes[logicalSegment] += o.segmentBytes[s];
                    }
                    await Task.WhenAll(groups.Select(DownloadField));
                }
                else
                    await Task.WhenAll(objects.Select(DownloadLegacy));
                return segment;
            }
            catch { segment.Dispose(); throw; }
        }

        public void ActivateSegment(NevoStreamSegment segment)
        {
            if (segment == null) throw new ArgumentNullException(nameof(segment));
            var previous = activeSegment;
            activeSegment = segment;
            if(segment.Volume!=null) volume.Activate(segment.Volume);
            frames.Clear();
            foreach (var pair in segment.Frames) frames[pair.Key] = pair.Value;
            previous?.Dispose();
        }

        public bool TryPresent(int frame,out NevoPresentedFrame presented)
        {
            if(volume!=null) return volume.TryPresent(frame,out presented);
            presented=Present(frame);
            return true;
        }

        public NevoPresentedFrame Present(int frame)
        {
            if (Catalog == null || frame < 0 || frame >= Catalog.frameCount)
                throw new ArgumentOutOfRangeException(nameof(frame));
            if (volume != null)
            {
                NevoPresentedFrame result;
                while (!volume.TryPresent(frame, out result, waitForDecode: true)) { }
                return result;
            }
            var objects = frames.Values.Select(value => value[frame]).ToArray();
            renderer.Present(objects);
            return new NevoPresentedFrame
            {
                Frame = frame,
                Objects = objects.Length,
                EncodedBytes = IsReRFProxy
                    ? Catalog.objects.Where(o => frames.ContainsKey(o.name)).GroupBy(o => o.model)
                        .Sum(g => g.First().frames[frame].encodedBytes)
                    : objects.Sum(value => value.EncodedBytes),
                ExportBytes = objects.Sum(value => value.ExportBytes),
                VisibleObjects = renderer.VisibleObjectCount,
            };
        }

        public static void ValidateCatalog(NevoCatalog catalog)
        {
            bool hold = catalog?.format == "vs4d-nevo-rerf-hold";
            if(hold || catalog?.format=="vs4d-nevo-rerf-quest")
            {
                if(catalog.version!=3 || catalog.fps!=30 || catalog.frameCount!=(hold ? 1 : 60) ||
                    catalog.objects==null || catalog.objects.Length==0)
                    throw new InvalidDataException("Incomplete ReRF Quest catalog");
                if (hold && (catalog.objects.Length != 1 || catalog.objects[0]?.name != "UMA0"))
                    throw new InvalidDataException("Expected one UMA0 diagnostic volume");
                foreach(var o in catalog.objects)
                {
                    if(o==null || string.IsNullOrEmpty(o.model) || o.dims?.Length!=3 ||
                        o.dims.Any(d=>d<2||d>512) || o.lower?.Length!=3 || o.upper?.Length!=3 ||
                        o.transform?.Length!=16 || !(o.step>0) || !(o.interval>0) || !(o.maskThreshold>0 && o.maskThreshold<1) ||
                        o.segments?.Length!=(hold ? 1 : 2) || o.frames?.Length!=catalog.frameCount)
                        throw new InvalidDataException("Invalid ReRF volume metadata");
                    long offset=0;
                    for(int i=0;i<catalog.frameCount;i++)
                    {
                        if(i%catalog.fps==0) offset=0;
                        var f=o.frames[i];
                        if(f==null || f.frame!=i || f.file!=o.segments[i/catalog.fps] ||
                            f.offset!=offset || f.encodedBytes<=0 || f.encodedBytes>int.MaxValue-offset)
                            throw new InvalidDataException("Invalid ReRF segment index");
                        offset+=f.encodedBytes;
                    }
                }
                return;
            }
            bool proxy = catalog?.format == "vs4d-nevo-rerf-proxy" && catalog.version == 4;
            if (proxy && (catalog.fps != 30 || catalog.frameCount != 60 || catalog.objects == null ||
                catalog.objects.Any(o => o == null || string.IsNullOrEmpty(o.model) || o.modelBytes <= 0 ||
                    o.segments?.Length != 2 || o.segmentBytes?.Length != 2 || o.segmentBytes.Any(n => n <= 0))))
                throw new InvalidDataException("Incomplete ReRF preview transport catalog");
            if (!proxy && (catalog == null || catalog.format != "vs4d-nevo-quest" || catalog.version != 2))
                throw new InvalidDataException("unsupported NeVo Quest catalog");
            if (!catalog.offlineOnly)
                throw new InvalidDataException("NeVo Quest catalog must be marked offlineOnly");
            if (catalog.frameCount <= 0 || catalog.frameCount > MaximumEvaluationFrames
                || (catalog.frameCount > catalog.evaluationFrameLimit || catalog.evaluationFrameLimit > MaximumEvaluationFrames) || catalog.fps <= 0
                || catalog.viewCount < 2)
                throw new InvalidDataException("NeVo Quest playback has an unsupported frame count");
            if (catalog.objects == null || catalog.objects.Length == 0
                || catalog.objects.Any(value => value.position == null || value.position.Length != 3
                    || value.size == null || value.size.Length != 2
                    || value.size.Any(component => component <= 0)
                    || value.frames == null || value.frames.Length < catalog.frameCount
                    || value.frames.Take(catalog.frameCount).Any(frame => frame == null
                        || frame.views == null || frame.views.Length != catalog.viewCount
                        || frame.views.Any(view => view == null
                            || view.view < 0 || view.view >= catalog.viewCount
                            || string.IsNullOrWhiteSpace(view.file)
                            || view.width <= 0 || view.height <= 0))))
                throw new InvalidDataException("incomplete NeVo Quest object catalog");
        }

        /// <summary>Select the ReRF camera whose horizontal orbit is nearest the viewer.</summary>
        public static int SelectView(Vector3 viewerPosition, Vector3 objectPosition, int viewCount)
        {
            if (viewCount < 1) throw new ArgumentOutOfRangeException(nameof(viewCount));
            var delta = viewerPosition - objectPosition;
            delta.y = 0;
            if (delta.sqrMagnitude < 0.000001f) return 0;
            var angle = Mathf.Atan2(-delta.x, delta.z);
            if (angle < 0) angle += 2 * Mathf.PI;
            return Mathf.FloorToInt(angle / (2 * Mathf.PI) * viewCount + 0.5f) % viewCount;
        }

        static Vector3 Vector3From(float[] value, string field, string name)
        {
            if (value == null || value.Length != 3)
                throw new InvalidDataException($"NeVo {name} has invalid {field}");
            return new Vector3(value[0], value[1], value[2]);
        }

        static Vector2 Vector2From(float[] value, string field, string name)
        {
            if (value == null || value.Length != 2)
                throw new InvalidDataException($"NeVo {name} has invalid {field}");
            return new Vector2(value[0], value[1]);
        }

        string Url(string relative, int? logicalSegment)
        {
            var escaped = string.Join("/", relative.Split('/').Select(Uri.EscapeDataString));
            var suffix = logicalSegment.HasValue
                ? $"?vs4dSegment={logicalSegment.Value}" : "";
            return baseUrl + "/" + escaped + suffix;
        }

        void CountFieldTransfer(UnityWebRequest request)
        {
            long count = checked((long)request.downloadedBytes);
            FieldTransferBytes += count;
            Interlocked.Add(ref downloadedBytes, count);
        }

        async Task<byte[]> Get(string relative, CancellationToken token, int? logicalSegment, bool field = false)
        {
            using var request = UnityWebRequest.Get(Url(relative, logicalSegment));
            try { await Receive(request, token); }
            finally { if (field) CountFieldTransfer(request); }
            var bytes = request.downloadHandler.data;
            if (!field) Interlocked.Add(ref downloadedBytes, bytes.LongLength);
            return bytes;
        }

        static async Task Receive(UnityWebRequest request, CancellationToken token)
        {
            token.ThrowIfCancellationRequested();
            var completion = new TaskCompletionSource<bool>(
                TaskCreationOptions.RunContinuationsAsynchronously);
            var operation = request.SendWebRequest();
            var registration = token.Register(() => { try { request.Abort(); } catch { } });
            void Finish()
            {
                registration.Dispose();
                if (token.IsCancellationRequested) completion.TrySetCanceled(token);
                else if (request.result != UnityWebRequest.Result.Success)
                    completion.TrySetException(new IOException(
                        $"NeVo HTTP {request.responseCode} {request.url}: {request.error}"));
                else completion.TrySetResult(true);
            }
            if (operation.isDone) Finish(); else operation.completed += _ => Finish();
            await completion.Task;
        }

        public void Dispose()
        {
            volume?.Dispose();
            volume=null;
            activeSegment?.Dispose();
            activeSegment = null;
            frames.Clear();
            renderer.Clear();
        }
    }
}
