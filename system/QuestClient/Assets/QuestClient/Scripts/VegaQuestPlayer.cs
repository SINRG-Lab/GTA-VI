using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Newtonsoft.Json;
using UnityEngine;
using UnityEngine.Networking;

namespace Vs4d.Quest
{
    [Serializable]
    public sealed class VegaCatalog
    {
        public string format;
        public int version;
        public bool offlineOnly;
        public int fps;
        public int frameCount;
        public int evaluationFrameLimit;
        public int recordWords;
        public int recordHalfValues;
        public float scaleLogMin;
        public float scaleLogMax;
        public float streamToOpen3dScale = 1f;
        public string colorDecoder;
        public string viewDirection;
        public string positionEncoding;
        public string attributeEncoding;
        public VegaCatalogObject[] objects = Array.Empty<VegaCatalogObject>();
    }

    [Serializable]
    public sealed class VegaCatalogObject
    {
        public ushort objectId;
        public string name;
        public float[] boundsMin;
        public float[] boundsMax;
        // Row-major capture-to-stage rigid transform, in right-handed metres.
        public float[] sourceToWorld;
        public string model;
        public long modelBytes;
        public VegaCatalogFrame[] frames = Array.Empty<VegaCatalogFrame>();
    }

    [Serializable]
    public sealed class VegaCatalogFrame
    {
        public int frame;
        public string file;
        public int points;
        public long encodedBytes;
        public long exportBytes;
        public string frameType;
        public long tinyHashBytes;
    }

    public sealed class VegaNeuralModel
    {
        public ushort ObjectId;
        public Vector3 BoundsMin, BoundsMax;
        public uint[] BigOffsets, BigSizes, TinyOffsets, TinySizes, Resolutions;
        public float[] Scales, Mlp;
        public uint[] BigHashWords;
        public Matrix4x4 Placement = Matrix4x4.identity;
        public int LastDownloadedGroup = -1;
        public long AssetBytes;
    }

    public sealed class VegaObjectFrame
    {
        public ushort ObjectId;
        public string Name;
        public int Frame;
        public int PointCount;
        public Vector3 BoundsMin, BoundsMax;
        public ulong EncodedBytes;
        public long AssetBytes;
        public uint[] Words;
        public uint[] TinyHashWords;
        public VegaNeuralModel NeuralModel;
        public bool IsNeural => NeuralModel != null;
    }

    public sealed class VegaPresentedFrame
    {
        public int Frame;
        public int PointCount;
        public long EncodedBytes;
        public long ExportBytes;
        public int VisibleObjects;
    }

    public sealed class VegaStreamSegment
    {
        internal readonly Dictionary<string, VegaObjectFrame[]> Frames;
        public int LogicalSegment { get; }
        public IReadOnlyCollection<string> ObjectNames => Frames.Keys;

        internal VegaStreamSegment(int logicalSegment,
            Dictionary<string, VegaObjectFrame[]> frames)
        {
            LogicalSegment = logicalSegment;
            Frames = frames;
        }
    }

    /// <summary>
    /// Thirty-frame Vega segment loader for objective offline and fixed-quality
    /// looping stream modes. Supports both the legacy baked-colour export and
    /// the original neural GOV tensors converted by export_quest_neural.py.
    /// </summary>
    public sealed class VegaQuestPlayer : IDisposable
    {
        public const int MaximumEvaluationFrames = VisualSourceWindow.MaximumFrames;
        const int HeaderBytes = 48;
        const int WordsPerSplat = 5;
        const int NeuralFrameHeaderBytes = 36;
        const int NeuralModelHeaderBytes = 52;
        const int NeuralLevelBytes = 24;
        const int NeuralHalfValuesPerSplat = 12;
        readonly VegaRenderer renderer;
        readonly string baseUrl;
        readonly Dictionary<string, VegaObjectFrame[]> frames = new();
        readonly Dictionary<string, VegaNeuralModel> models = new();

        public VegaCatalog Catalog { get; private set; }
        public int FrameCount => Catalog?.frameCount ?? 0;
        public bool IsNeural => Catalog?.format == "vs4d-vega-neural-quest";
        public long DownloadedBytes => Interlocked.Read(ref downloadedBytes);
        public IReadOnlyCollection<string> ActiveObjectNames => frames.Keys;

        public VegaQuestPlayer(string mediaHost, int mediaPort, VegaRenderer renderer)
        {
            if (string.IsNullOrWhiteSpace(mediaHost))
                throw new ArgumentException("Vega media host is empty", nameof(mediaHost));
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
            if (segment.Frames.Count == 0) throw new InvalidDataException("no Vega objects selected");
            ActivateSegment(segment);
        }

        public async Task LoadCatalog(CancellationToken token)
        {
            if (Catalog != null) return;
            var catalogBytes = await Get("catalog.json", token, null);
            Catalog = JsonConvert.DeserializeObject<VegaCatalog>(
                System.Text.Encoding.UTF8.GetString(catalogBytes));
            ValidateCatalog(Catalog);
            renderer.Configure(Catalog.scaleLogMin, Catalog.scaleLogMax,
                Catalog.streamToOpen3dScale);
        }

        public async Task<VegaStreamSegment> DownloadSegment(int logicalSegment,
            CancellationToken token, IEnumerable<string> selectedObjects,
            Action<int, int> progress = null, int windowFrames = 0)
        {
            if (Catalog == null) throw new InvalidOperationException("load the Vega catalog first");
            var selectAll = selectedObjects == null;
            var names = new HashSet<string>(selectedObjects ?? Array.Empty<string>(),
                StringComparer.Ordinal);
            var objects = Catalog.objects.Where(value => selectAll || names.Contains(value.name))
                .ToArray();
            var missing = names.Except(objects.Select(value => value.name)).ToArray();
            if (missing.Length > 0)
                throw new InvalidDataException("Vega catalog lacks " + string.Join(", ", missing));
            if (windowFrames == 0) windowFrames = Catalog.frameCount;
            var first = VisualSourceWindow.FirstFrame(logicalSegment, windowFrames, Catalog.frameCount);
            var total = objects.Length * windowFrames;
            var loaded = 0;
            async Task<KeyValuePair<string, VegaObjectFrame[]>> DownloadObject(
                VegaCatalogObject obj)
            {
                VegaNeuralModel model = null;
                if (IsNeural)
                {
                    models.TryGetValue(obj.name, out model);
                    // Temporal clips share one model across their two 30-frame requests.
                    int group = logicalSegment / (Catalog.frameCount / windowFrames);
                    if (Catalog.version < 3 || model == null || model.LastDownloadedGroup != group)
                    {
                        var modelPayload = await Get(obj.model, token, logicalSegment);
                        if (obj.modelBytes > 0 && modelPayload.LongLength != obj.modelBytes)
                            throw new InvalidDataException($"Vega model byte count changed for {obj.name}");
                        if (model == null)
                        {
                            model = ParseModel(modelPayload);
                            model.Placement = PlacementMatrix(obj.sourceToWorld);
                            if (model.ObjectId != obj.objectId)
                                throw new InvalidDataException($"Vega model object id mismatch for {obj.name}");
                            models[obj.name] = model;
                        }
                        model.LastDownloadedGroup = group;
                    }
                }
                var sequence = new VegaObjectFrame[Catalog.frameCount];
                for (var frame = first; frame < first + windowFrames; frame++)
                {
                    token.ThrowIfCancellationRequested();
                    var index = obj.frames.Single(value => value.frame == frame);
                    var payload = await Get(index.file, token, logicalSegment);
                    sequence[frame] = ParseFrame(payload, obj.name, model);
                    progress?.Invoke(Interlocked.Increment(ref loaded), total);
                }
                return new KeyValuePair<string, VegaObjectFrame[]>(obj.name, sequence);
            }
            var downloaded = await Task.WhenAll(objects.Select(DownloadObject));
            return new VegaStreamSegment(logicalSegment,
                downloaded.ToDictionary(value => value.Key, value => value.Value));
        }

        public void ActivateSegment(VegaStreamSegment segment)
        {
            if (segment == null) throw new ArgumentNullException(nameof(segment));
            frames.Clear();
            foreach (var pair in segment.Frames) frames[pair.Key] = pair.Value;
        }

        public VegaPresentedFrame Present(int frame)
        {
            if (Catalog == null || frame < 0 || frame >= Catalog.frameCount)
                throw new ArgumentOutOfRangeException(nameof(frame));
            var objects = frames.Values.Select(value => value[frame]).ToArray();
            renderer.Present(objects);
            return new VegaPresentedFrame
            {
                Frame = frame,
                PointCount = objects.Sum(value => value.PointCount),
                EncodedBytes = objects.Sum(value => (long)value.EncodedBytes),
                ExportBytes = objects.Sum(value => value.AssetBytes),
                VisibleObjects = renderer.VisibleObjectCount,
            };
        }

        public static void ValidateCatalog(VegaCatalog catalog)
        {
            var portable = catalog?.format == "vs4d-vega-quest";
            var neural = catalog?.format == "vs4d-vega-neural-quest";
            if (catalog == null || (!portable && !neural)
                || (portable && catalog.version != 1)
                || (neural && catalog.version != 2 && catalog.version != 3))
                throw new InvalidDataException("unsupported Vega Quest catalog");
            if (!catalog.offlineOnly)
                throw new InvalidDataException("Vega Quest catalog must be marked offlineOnly");
            if (catalog.frameCount <= 0 || catalog.frameCount > MaximumEvaluationFrames
                || (catalog.frameCount > catalog.evaluationFrameLimit || catalog.evaluationFrameLimit > MaximumEvaluationFrames))
                throw new InvalidDataException("Vega Quest playback has an unsupported frame count");
            if (catalog.fps <= 0 || (portable && (catalog.recordWords != WordsPerSplat
                || !(catalog.scaleLogMax > catalog.scaleLogMin)))
                || (neural && (catalog.recordHalfValues != NeuralHalfValuesPerSplat
                    || catalog.positionEncoding != "bbox-relative-unorm16")))
                throw new InvalidDataException("invalid Vega Quest format parameters");
            if (catalog.objects == null || catalog.objects.Length == 0
                || catalog.objects.Any(value => value.frames == null
                    || value.frames.Length < catalog.frameCount
                    || (neural && string.IsNullOrWhiteSpace(value.model))
                    || (neural && catalog.version == 3 && value.sourceToWorld?.Length != 16)))
                throw new InvalidDataException("incomplete Vega Quest object catalog");
        }

        public static Matrix4x4 PlacementMatrix(float[] values)
        {
            if (values == null) return Matrix4x4.identity;
            if (values.Length != 16 || values.Any(v => float.IsNaN(v) || float.IsInfinity(v)))
                throw new InvalidDataException("invalid Vega placement matrix");
            var matrix = new Matrix4x4();
            for (var row = 0; row < 4; row++)
                for (var col = 0; col < 4; col++)
                    matrix[row, col] = values[row * 4 + col];
            // The splat shader already flips Z before multiplying by the draw matrix.
            var flipZ = Matrix4x4.Scale(new Vector3(1f, 1f, -1f));
            return flipZ * matrix * flipZ;
        }

        public static VegaObjectFrame ParseFrame(byte[] payload, string expectedName,
            VegaNeuralModel neuralModel = null)
        {
            if (neuralModel != null)
                return ParseNeuralFrame(payload, expectedName, neuralModel);
            if (payload == null || payload.Length < HeaderBytes)
                throw new InvalidDataException("truncated Vega frame");
            using var reader = new BinaryReader(new MemoryStream(payload, false));
            if (System.Text.Encoding.ASCII.GetString(reader.ReadBytes(4)) != "VGS1"
                || reader.ReadUInt16() != 1)
                throw new InvalidDataException("unsupported Vega frame header");
            var result = new VegaObjectFrame
            {
                ObjectId = reader.ReadUInt16(),
                Frame = checked((int)reader.ReadUInt32()),
                PointCount = checked((int)reader.ReadUInt32()),
                BoundsMin = new Vector3(reader.ReadSingle(), reader.ReadSingle(), reader.ReadSingle()),
                BoundsMax = new Vector3(reader.ReadSingle(), reader.ReadSingle(), reader.ReadSingle()),
                EncodedBytes = reader.ReadUInt64(), Name = expectedName,
                AssetBytes = payload.LongLength,
            };
            var expected = HeaderBytes + checked(result.PointCount * WordsPerSplat * 4);
            if (payload.Length != expected || result.PointCount <= 0)
                throw new InvalidDataException("Vega frame byte count does not match its header");
            result.Words = new uint[result.PointCount * WordsPerSplat];
            for (var i = 0; i < result.Words.Length; i++) result.Words[i] = reader.ReadUInt32();
            return result;
        }

        public static VegaNeuralModel ParseModel(byte[] payload)
        {
            if (payload == null || payload.Length < NeuralModelHeaderBytes)
                throw new InvalidDataException("truncated Vega neural model");
            using var reader = new BinaryReader(new MemoryStream(payload, false));
            if (System.Text.Encoding.ASCII.GetString(reader.ReadBytes(4)) != "VNM1"
                || reader.ReadUInt16() != 2)
                throw new InvalidDataException("unsupported Vega neural model header");
            var result = new VegaNeuralModel { ObjectId = reader.ReadUInt16() };
            var levels = checked((int)reader.ReadUInt32());
            result.BoundsMin = new Vector3(reader.ReadSingle(), reader.ReadSingle(), reader.ReadSingle());
            result.BoundsMax = new Vector3(reader.ReadSingle(), reader.ReadSingle(), reader.ReadSingle());
            var bigCount = checked((int)reader.ReadUInt32());
            var mlpCount = checked((int)reader.ReadUInt32());
            var inputDims = reader.ReadUInt32();
            var hiddenDims = reader.ReadUInt32();
            if (levels != 12 || bigCount <= 0 || mlpCount != 4467
                || inputDims != 40 || hiddenDims != 48)
                throw new InvalidDataException("unsupported Vega neural decoder dimensions");
            result.BigOffsets = new uint[levels]; result.BigSizes = new uint[levels];
            result.TinyOffsets = new uint[levels]; result.TinySizes = new uint[levels];
            result.Resolutions = new uint[levels]; result.Scales = new float[levels];
            for (var level = 0; level < levels; level++)
            {
                result.BigOffsets[level] = reader.ReadUInt32();
                result.BigSizes[level] = reader.ReadUInt32();
                result.TinyOffsets[level] = reader.ReadUInt32();
                result.TinySizes[level] = reader.ReadUInt32();
                result.Resolutions[level] = reader.ReadUInt32();
                result.Scales[level] = reader.ReadSingle();
            }
            if ((bigCount & 1) != 0)
                throw new InvalidDataException("Vega big hash must contain paired fp16 values");
            var expected = NeuralModelHeaderBytes + levels * NeuralLevelBytes
                           + checked(bigCount * 2 + mlpCount * 4);
            if (payload.Length != expected)
                throw new InvalidDataException("Vega neural model byte count is invalid");
            int offset = checked((int)reader.BaseStream.Position);
            result.BigHashWords = new uint[bigCount / 2];
            Buffer.BlockCopy(payload, offset, result.BigHashWords, 0, bigCount * 2);
            result.Mlp = new float[mlpCount];
            Buffer.BlockCopy(payload, offset + bigCount * 2, result.Mlp, 0, mlpCount * 4);
            result.AssetBytes = payload.LongLength;
            return result;
        }

        static VegaObjectFrame ParseNeuralFrame(byte[] payload, string expectedName,
            VegaNeuralModel model)
        {
            if (payload == null || payload.Length < NeuralFrameHeaderBytes)
                throw new InvalidDataException("truncated Vega neural frame");
            using var reader = new BinaryReader(new MemoryStream(payload, false));
            if (System.Text.Encoding.ASCII.GetString(reader.ReadBytes(4)) != "VNF1"
                || reader.ReadUInt16() != 2)
                throw new InvalidDataException("unsupported Vega neural frame header");
            var objectId = reader.ReadUInt16();
            var frame = checked((int)reader.ReadUInt32());
            var points = checked((int)reader.ReadUInt32());
            var halfStride = checked((int)reader.ReadUInt32());
            var encodedBytes = reader.ReadUInt64();
            var geometryHalfCount = checked((int)reader.ReadUInt32());
            var tinyCount = checked((int)reader.ReadUInt32());
            if (objectId != model.ObjectId || points <= 0
                || halfStride != NeuralHalfValuesPerSplat
                || geometryHalfCount != checked(points * halfStride)
                || (geometryHalfCount & 1) != 0)
                throw new InvalidDataException("invalid Vega neural frame dimensions");
            if ((tinyCount & 1) != 0)
                throw new InvalidDataException("Vega tiny hash must contain paired fp16 values");
            var expected = NeuralFrameHeaderBytes
                           + checked(geometryHalfCount * 2 + tinyCount * 2);
            if (payload.Length != expected)
                throw new InvalidDataException("Vega neural frame byte count is invalid");
            var words = new uint[geometryHalfCount / 2];
            int offset = checked((int)reader.BaseStream.Position);
            Buffer.BlockCopy(payload, offset, words, 0, geometryHalfCount * 2);
            var tiny = tinyCount == 0 ? Array.Empty<uint>() : new uint[tinyCount / 2];
            Buffer.BlockCopy(payload, offset + geometryHalfCount * 2, tiny, 0, tinyCount * 2);
            return new VegaObjectFrame
            {
                ObjectId = objectId, Frame = frame, PointCount = points,
                BoundsMin = model.BoundsMin, BoundsMax = model.BoundsMax,
                EncodedBytes = encodedBytes, AssetBytes = payload.LongLength,
                Name = expectedName, Words = words,
                TinyHashWords = tiny, NeuralModel = model,
            };
        }

        async Task<byte[]> Get(string relative, CancellationToken token, int? logicalSegment)
        {
            var escaped = string.Join("/", relative.Split('/').Select(Uri.EscapeDataString));
            var suffix = logicalSegment.HasValue
                ? $"?vs4dSegment={logicalSegment.Value}" : "";
            using var request = UnityWebRequest.Get(baseUrl + "/" + escaped + suffix);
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
                        $"Vega HTTP {request.responseCode} {relative}: {request.error}"));
                else completion.TrySetResult(true);
            }
            if (operation.isDone) Finish(); else operation.completed += _ => Finish();
            await completion.Task;
            var bytes = request.downloadHandler.data;
            Interlocked.Add(ref downloadedBytes, bytes.LongLength);
            return bytes;
        }

        long downloadedBytes;

        public void Dispose()
        {
            frames.Clear();
            models.Clear();
            renderer.Clear();
        }
    }
}
