using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using UnityEngine.Rendering;

namespace Vs4d.Quest
{
    /// <summary>Basic mobile 3DGS renderer for Vega Quest playback.</summary>
    public sealed class VegaRenderer : MonoBehaviour
    {
        const CameraEvent RenderEvent = CameraEvent.AfterSkybox;
        const int DepthBinCount = 1024;
        const int SortThreads = 256;
        const float SortIntervalSeconds = 1f / 30f;

        static readonly int SplatsId = Shader.PropertyToID("_Splats");
        static readonly int SortedIndicesId = Shader.PropertyToID("_SortedIndices");
        static readonly int HistogramId = Shader.PropertyToID("_Histogram");
        static readonly int CursorId = Shader.PropertyToID("_Cursor");
        static readonly int CountId = Shader.PropertyToID("_Count");
        static readonly int BoundsMinId = Shader.PropertyToID("_BoundsMin");
        static readonly int BoundsExtentId = Shader.PropertyToID("_BoundsExtent");
        static readonly int StreamToViewId = Shader.PropertyToID("_StreamToView");
        static readonly int DepthNearId = Shader.PropertyToID("_DepthNear");
        static readonly int InvDepthRangeId = Shader.PropertyToID("_InvDepthRange");
        static readonly int NeuralModeId = Shader.PropertyToID("_NeuralMode");
        static readonly int NeuralColorsId = Shader.PropertyToID("_NeuralColors");
        static readonly int BigHashId = Shader.PropertyToID("_BigHash");
        static readonly int TinyHashId = Shader.PropertyToID("_TinyHash");
        static readonly int MlpId = Shader.PropertyToID("_Mlp");
        static readonly int BigOffsetsId = Shader.PropertyToID("_BigOffsets");
        static readonly int BigSizesId = Shader.PropertyToID("_BigSizes");
        static readonly int TinyOffsetsId = Shader.PropertyToID("_TinyOffsets");
        static readonly int TinySizesId = Shader.PropertyToID("_TinySizes");
        static readonly int LevelResolutionsId = Shader.PropertyToID("_LevelResolutions");
        static readonly int LevelScalesId = Shader.PropertyToID("_LevelScales");
        static readonly int HasTinyId = Shader.PropertyToID("_HasTiny");
        static readonly int BboxMinId = Shader.PropertyToID("_BboxMin");
        static readonly int BboxExtentId = Shader.PropertyToID("_BboxExtent");
        static readonly int CameraStreamId = Shader.PropertyToID("_CameraStream");

        sealed class ObjectBuffers : IDisposable
        {
            public ComputeBuffer Splats;
            public ComputeBuffer SortedIndices;
            public ComputeBuffer Histogram;
            public ComputeBuffer Cursor;
            public ComputeBuffer NeuralColors, BigHash, TinyHash, Mlp;
            public ComputeBuffer BigOffsets, BigSizes, TinyOffsets, TinySizes;
            public ComputeBuffer LevelResolutions, LevelScales;
            public Material Material;
            public int WordCapacity, IndexCapacity, ColorCapacity, TinyCapacity, Count;
            public Vector3 BoundsMin, BoundsMax;
            public string Name;
            public bool Neural, HasTiny;
            public VegaNeuralModel Model;
            public void Dispose()
            {
                Splats?.Release();
                SortedIndices?.Release();
                Histogram?.Release();
                Cursor?.Release();
                NeuralColors?.Release();
                BigHash?.Release();
                TinyHash?.Release();
                Mlp?.Release();
                BigOffsets?.Release(); BigSizes?.Release();
                TinyOffsets?.Release(); TinySizes?.Release();
                LevelResolutions?.Release(); LevelScales?.Release();
                if (Material != null) Destroy(Material);
            }
        }

        readonly Dictionary<ushort, ObjectBuffers> objects = new();
        Transform sceneRoot;
        Camera renderCamera;
        Shader shader;
        ComputeShader depthSort;
        ComputeShader neuralDecoder;
        CommandBuffer commands;
        CommandBuffer sortCommands;
        CommandBuffer neuralCommands;
        int clearKernel, histogramKernel, prefixKernel, scatterKernel;
        int decodeKernel;
        float nextSortTime;
        bool sortDirty;
        float scaleLogMin = -12, scaleLogMax = 2, streamToOpen3dScale = 1;

        public int PointCount { get; private set; }
        public int VisibleObjectCount { get; private set; }
        public long UploadedBytes { get; private set; }
        public long NeuralDecodeDispatches { get; private set; }
        public long NeuralDecodedSplats { get; private set; }

        public void Initialize(Transform root, Camera camera)
        {
            root = root ?? throw new ArgumentNullException(nameof(root));
            camera = camera ?? throw new ArgumentNullException(nameof(camera));
            if (commands != null)
            {
                if (sceneRoot == root && renderCamera == camera)
                {
                    enabled = true;
                    return;
                }
                Deactivate();
            }
            sceneRoot = root;
            renderCamera = camera;
            shader = Resources.Load<Shader>("Vs4dVegaGaussianSplats");
            if (shader == null) throw new InvalidOperationException("Vega Gaussian shader is missing");
            depthSort = Resources.Load<ComputeShader>("Vs4dVegaDepthSort");
            if (depthSort == null)
                throw new InvalidOperationException("Vega GPU depth-sort compute shader is missing");
            clearKernel = depthSort.FindKernel("ClearBins");
            histogramKernel = depthSort.FindKernel("BuildHistogram");
            prefixKernel = depthSort.FindKernel("PrefixBins");
            scatterKernel = depthSort.FindKernel("ScatterSplats");
            neuralDecoder = Resources.Load<ComputeShader>("Vs4dVegaNeuralColor");
            if (neuralDecoder == null)
                throw new InvalidOperationException("Vega neural colour compute shader is missing");
            decodeKernel = neuralDecoder.FindKernel("DecodeColors");
            commands = new CommandBuffer { name = "VS4D Vega Gaussian splats" };
            sortCommands = new CommandBuffer { name = "VS4D Vega depth-bin sort" };
            neuralCommands = new CommandBuffer { name = "VS4D Vega neural colour decoder" };
            // Draw after the skybox so transparent splats above the horizon are
            // not overwritten, while retaining ZTest against opaque geometry.
            renderCamera.AddCommandBuffer(RenderEvent, commands);
            sortDirty = true;
            enabled = true;
        }

        public void Configure(float minimumScaleLog, float maximumScaleLog,
            float coordinateScale)
        {
            scaleLogMin = minimumScaleLog;
            scaleLogMax = maximumScaleLog;
            streamToOpen3dScale = coordinateScale > 0 ? coordinateScale : 1f;
            sortDirty = true;
        }

        public void Present(IEnumerable<VegaObjectFrame> frame)
        {
            PointCount = 0;
            var live = new HashSet<ushort>();
            foreach (var source in frame)
            {
                live.Add(source.ObjectId);
                if (!objects.TryGetValue(source.ObjectId, out var target))
                {
                    target = new ObjectBuffers { Material = new Material(shader), Name = source.Name };
                    objects[source.ObjectId] = target;
                }
                EnsureCapacity(target, source.Words.Length, source.PointCount, source.IsNeural);
                target.Splats.SetData(source.Words);
                target.Count = source.PointCount;
                target.BoundsMin = source.BoundsMin;
                target.BoundsMax = source.BoundsMax;
                target.Material.SetBuffer(SplatsId, target.Splats);
                target.Material.SetBuffer(SortedIndicesId, target.SortedIndices);
                target.Material.SetVector("_BoundsMin", source.BoundsMin);
                target.Material.SetVector("_BoundsExtent", source.BoundsMax - source.BoundsMin);
                target.Material.SetVector("_ScaleLogRange",
                    new Vector4(scaleLogMin, scaleLogMax, 0, 0));
                target.Material.SetInt(NeuralModeId, source.IsNeural ? 1 : 0);
                if (source.IsNeural) ApplyNeuralFrame(target, source);
                UploadedBytes += source.Words.LongLength * 4;
                PointCount += source.PointCount;
            }
            sortDirty = true;
            foreach (var stale in objects.Where(value => !live.Contains(value.Key)).ToArray())
            {
                stale.Value.Dispose();
                objects.Remove(stale.Key);
            }
            // Populate a newly allocated index buffer before the camera can
            // consume it; LateUpdate then keeps the order current during a
            // network freeze when no new Present call arrives.
            SortSplats();
            RebuildCommands();
        }

        void EnsureCapacity(ObjectBuffers value, int words, int points, bool neural)
        {
            if (value.Count > 0 && value.Neural != neural)
                throw new InvalidOperationException("cannot change a live Vega object's asset format");
            value.Neural = neural;
            if (words > value.WordCapacity)
            {
                value.Splats?.Release();
                value.WordCapacity = Mathf.NextPowerOfTwo(Mathf.Max(1024, words));
                value.Splats = new ComputeBuffer(value.WordCapacity, 4, ComputeBufferType.Raw);
            }
            if (points > value.IndexCapacity)
            {
                value.SortedIndices?.Release();
                value.IndexCapacity = Mathf.NextPowerOfTwo(Mathf.Max(1024, points));
                value.SortedIndices = new ComputeBuffer(value.IndexCapacity, sizeof(uint));
                var identity = new uint[value.IndexCapacity];
                for (var index = 0; index < identity.Length; index++) identity[index] = (uint)index;
                value.SortedIndices.SetData(identity);
            }
            if (neural && points > value.ColorCapacity)
            {
                value.NeuralColors?.Release();
                value.ColorCapacity = value.IndexCapacity;
                value.NeuralColors = new ComputeBuffer(value.ColorCapacity, 16);
            }
            if (value.Histogram == null)
            {
                value.Histogram = new ComputeBuffer(DepthBinCount, sizeof(uint));
                value.Cursor = new ComputeBuffer(DepthBinCount, sizeof(uint));
            }
        }

        static ComputeBuffer FloatBuffer(float[] values)
        {
            var buffer = new ComputeBuffer(Mathf.Max(1, values?.Length ?? 0), sizeof(float));
            if (values != null && values.Length > 0) buffer.SetData(values);
            return buffer;
        }

        static ComputeBuffer UIntBuffer(uint[] values)
        {
            var buffer = new ComputeBuffer(Mathf.Max(1, values?.Length ?? 0), sizeof(uint));
            if (values != null && values.Length > 0) buffer.SetData(values);
            return buffer;
        }

        static ComputeBuffer RawUIntBuffer(uint[] values)
        {
            var buffer = new ComputeBuffer(Mathf.Max(1, values?.Length ?? 0),
                sizeof(uint), ComputeBufferType.Raw);
            if (values != null && values.Length > 0) buffer.SetData(values);
            return buffer;
        }

        void ApplyNeuralFrame(ObjectBuffers target, VegaObjectFrame source)
        {
            var model = source.NeuralModel
                        ?? throw new InvalidOperationException("Vega neural frame has no model");
            if (!ReferenceEquals(target.Model, model))
            {
                target.BigHash?.Release(); target.Mlp?.Release();
                target.BigOffsets?.Release(); target.BigSizes?.Release();
                target.TinyOffsets?.Release(); target.TinySizes?.Release();
                target.LevelResolutions?.Release(); target.LevelScales?.Release();
                target.BigHash = RawUIntBuffer(model.BigHashWords);
                target.Mlp = FloatBuffer(model.Mlp);
                target.BigOffsets = UIntBuffer(model.BigOffsets);
                target.BigSizes = UIntBuffer(model.BigSizes);
                target.TinyOffsets = UIntBuffer(model.TinyOffsets);
                target.TinySizes = UIntBuffer(model.TinySizes);
                target.LevelResolutions = UIntBuffer(model.Resolutions);
                target.LevelScales = FloatBuffer(model.Scales);
                target.Model = model;
                UploadedBytes += model.AssetBytes;
            }
            var tiny = source.TinyHashWords ?? Array.Empty<uint>();
            if (target.TinyHash == null || tiny.Length > target.TinyCapacity)
            {
                target.TinyHash?.Release();
                target.TinyCapacity = Mathf.NextPowerOfTwo(Mathf.Max(1, tiny.Length));
                target.TinyHash = new ComputeBuffer(target.TinyCapacity, sizeof(uint),
                    ComputeBufferType.Raw);
            }
            if (tiny.Length > 0) target.TinyHash.SetData(tiny);
            target.HasTiny = tiny.Length > 0;
            target.Material.SetBuffer(NeuralColorsId, target.NeuralColors);
            UploadedBytes += tiny.LongLength * sizeof(uint);
        }

        Matrix4x4 StreamToWorld => sceneRoot.localToWorldMatrix
                                   * Matrix4x4.Scale(Vector3.one * streamToOpen3dScale);

        Matrix4x4 ObjectToWorld(ObjectBuffers value) =>
            value.Model == null ? StreamToWorld : StreamToWorld * value.Model.Placement;

        void DecodeNeuralColors()
        {
            if (neuralCommands == null || neuralDecoder == null || renderCamera == null
                || sceneRoot == null) return;
            var planes = GeometryUtility.CalculateFrustumPlanes(renderCamera);
            var neural = objects.Values.Where(value => value.Neural && value.Count > 0
                && GeometryUtility.TestPlanesAABB(planes, WorldBounds(value))).ToArray();
            if (neural.Length == 0) return;
            neuralCommands.Clear();
            foreach (var value in neural)
            {
                var cameraStream = ObjectToWorld(value).inverse.MultiplyPoint3x4(renderCamera.transform.position);
                cameraStream.z = -cameraStream.z;
                neuralCommands.SetComputeIntParam(neuralDecoder, CountId, value.Count);
                neuralCommands.SetComputeIntParam(neuralDecoder, HasTinyId,
                    value.HasTiny ? 1 : 0);
                neuralCommands.SetComputeVectorParam(neuralDecoder, BboxMinId,
                    value.Model.BoundsMin);
                neuralCommands.SetComputeVectorParam(neuralDecoder, BboxExtentId,
                    value.Model.BoundsMax - value.Model.BoundsMin);
                neuralCommands.SetComputeVectorParam(neuralDecoder, CameraStreamId, cameraStream);
                SetNeuralBuffers(value);
                const int dispatchWidth = 1024;
                neuralCommands.DispatchCompute(neuralDecoder, decodeKernel,
                    Mathf.Min(dispatchWidth, value.Count),
                    Mathf.CeilToInt(value.Count / (float)dispatchWidth), 1);
                NeuralDecodedSplats += value.Count;
            }
            Graphics.ExecuteCommandBuffer(neuralCommands);
            NeuralDecodeDispatches++;
        }

        void SetNeuralBuffers(ObjectBuffers value)
        {
            neuralCommands.SetComputeBufferParam(neuralDecoder, decodeKernel,
                SplatsId, value.Splats);
            neuralCommands.SetComputeBufferParam(neuralDecoder, decodeKernel,
                BigHashId, value.BigHash);
            neuralCommands.SetComputeBufferParam(neuralDecoder, decodeKernel,
                TinyHashId, value.TinyHash);
            neuralCommands.SetComputeBufferParam(neuralDecoder, decodeKernel,
                BigOffsetsId, value.BigOffsets);
            neuralCommands.SetComputeBufferParam(neuralDecoder, decodeKernel,
                BigSizesId, value.BigSizes);
            neuralCommands.SetComputeBufferParam(neuralDecoder, decodeKernel,
                TinyOffsetsId, value.TinyOffsets);
            neuralCommands.SetComputeBufferParam(neuralDecoder, decodeKernel,
                TinySizesId, value.TinySizes);
            neuralCommands.SetComputeBufferParam(neuralDecoder, decodeKernel,
                LevelResolutionsId, value.LevelResolutions);
            neuralCommands.SetComputeBufferParam(neuralDecoder, decodeKernel,
                LevelScalesId, value.LevelScales);
            neuralCommands.SetComputeBufferParam(neuralDecoder, decodeKernel,
                MlpId, value.Mlp);
            neuralCommands.SetComputeBufferParam(neuralDecoder, decodeKernel,
                NeuralColorsId, value.NeuralColors);
        }

        Bounds WorldBounds(ObjectBuffers value)
        {
            var matrix = ObjectToWorld(value);
            var first = true;
            var result = new Bounds();
            for (var x = 0; x < 2; x++) for (var y = 0; y < 2; y++) for (var z = 0; z < 2; z++)
            {
                var point = new Vector3(x == 0 ? value.BoundsMin.x : value.BoundsMax.x,
                    y == 0 ? value.BoundsMin.y : value.BoundsMax.y,
                    -(z == 0 ? value.BoundsMin.z : value.BoundsMax.z));
                point = matrix.MultiplyPoint3x4(point);
                if (first) { result = new Bounds(point, Vector3.zero); first = false; }
                else result.Encapsulate(point);
            }
            return result;
        }

        void LateUpdate()
        {
            DecodeNeuralColors();
            SortSplats();
            RebuildCommands();
        }

        void SortSplats()
        {
            if (sortCommands == null || depthSort == null || renderCamera == null
                || sceneRoot == null || objects.Count == 0) return;
            var now = Time.unscaledTime;
            if (!sortDirty && now < nextSortTime) return;
            nextSortTime = now + SortIntervalSeconds;
            sortDirty = false;
            sortCommands.Clear();
            foreach (var value in objects.Values.Where(value => value.Count > 0))
            {
                var streamToView = renderCamera.worldToCameraMatrix * ObjectToWorld(value);
                DepthRange(value, streamToView, out var near, out var far);
                SetSortParameters(value, streamToView, near, far);
                sortCommands.DispatchCompute(depthSort, clearKernel,
                    Mathf.CeilToInt(DepthBinCount / (float)SortThreads), 1, 1);
                sortCommands.DispatchCompute(depthSort, histogramKernel,
                    Mathf.CeilToInt(value.Count / (float)SortThreads), 1, 1);
                sortCommands.DispatchCompute(depthSort, prefixKernel, 1, 1, 1);
                sortCommands.DispatchCompute(depthSort, scatterKernel,
                    Mathf.CeilToInt(value.Count / (float)SortThreads), 1, 1);
            }
            Graphics.ExecuteCommandBuffer(sortCommands);
        }

        void SetSortParameters(ObjectBuffers value, Matrix4x4 streamToView,
            float near, float far)
        {
            sortCommands.SetComputeIntParam(depthSort, CountId, value.Count);
            sortCommands.SetComputeIntParam(depthSort, NeuralModeId, value.Neural ? 1 : 0);
            sortCommands.SetComputeVectorParam(depthSort, BoundsMinId, value.BoundsMin);
            sortCommands.SetComputeVectorParam(depthSort, BoundsExtentId,
                value.BoundsMax - value.BoundsMin);
            sortCommands.SetComputeMatrixParam(depthSort, StreamToViewId, streamToView);
            sortCommands.SetComputeFloatParam(depthSort, DepthNearId, near);
            sortCommands.SetComputeFloatParam(depthSort, InvDepthRangeId,
                1f / Mathf.Max(1e-5f, far - near));
            sortCommands.SetComputeBufferParam(
                depthSort, clearKernel, HistogramId, value.Histogram);
            sortCommands.SetComputeBufferParam(depthSort, clearKernel, CursorId, value.Cursor);
            sortCommands.SetComputeBufferParam(depthSort, histogramKernel, SplatsId, value.Splats);
            sortCommands.SetComputeBufferParam(
                depthSort, histogramKernel, HistogramId, value.Histogram);
            sortCommands.SetComputeBufferParam(
                depthSort, prefixKernel, HistogramId, value.Histogram);
            sortCommands.SetComputeBufferParam(depthSort, prefixKernel, CursorId, value.Cursor);
            sortCommands.SetComputeBufferParam(depthSort, scatterKernel, SplatsId, value.Splats);
            sortCommands.SetComputeBufferParam(depthSort, scatterKernel, CursorId, value.Cursor);
            sortCommands.SetComputeBufferParam(
                depthSort, scatterKernel, SortedIndicesId, value.SortedIndices);
        }

        static void DepthRange(ObjectBuffers value, Matrix4x4 streamToView,
            out float near, out float far)
        {
            near = float.PositiveInfinity;
            far = float.NegativeInfinity;
            for (var x = 0; x < 2; x++) for (var y = 0; y < 2; y++) for (var z = 0; z < 2; z++)
            {
                var point = new Vector3(x == 0 ? value.BoundsMin.x : value.BoundsMax.x,
                    y == 0 ? value.BoundsMin.y : value.BoundsMax.y,
                    -(z == 0 ? value.BoundsMin.z : value.BoundsMax.z));
                var depth = -streamToView.MultiplyPoint3x4(point).z;
                near = Mathf.Min(near, depth);
                far = Mathf.Max(far, depth);
            }
        }

        void RebuildCommands()
        {
            if (commands == null || renderCamera == null || sceneRoot == null) return;
            commands.Clear();
            var planes = GeometryUtility.CalculateFrustumPlanes(renderCamera);
            var visible = objects.Values.Where(value => value.Count > 0
                && GeometryUtility.TestPlanesAABB(planes, WorldBounds(value)))
                .OrderByDescending(value => Vector3.Distance(
                    renderCamera.transform.position, WorldBounds(value).center)).ToArray();
            VisibleObjectCount = visible.Length;
            foreach (var value in visible)
            {
                value.Material.SetMatrix("_StreamToWorld", ObjectToWorld(value));
                commands.DrawProcedural(Matrix4x4.identity, value.Material, 0,
                    MeshTopology.Triangles, value.Count * 6, 1);
            }
        }

        public void Clear()
        {
            commands?.Clear();
            foreach (var value in objects.Values) value.Dispose();
            objects.Clear();
            PointCount = VisibleObjectCount = 0;
            UploadedBytes = 0;
            NeuralDecodeDispatches = NeuralDecodedSplats = 0;
        }

        public void Deactivate()
        {
            Clear();
            if (renderCamera != null && commands != null)
                renderCamera.RemoveCommandBuffer(RenderEvent, commands);
            commands?.Release();
            sortCommands?.Release();
            neuralCommands?.Release();
            commands = null;
            sortCommands = null;
            neuralCommands = null;
            shader = null;
            depthSort = null;
            neuralDecoder = null;
            sceneRoot = null;
            renderCamera = null;
            enabled = false;
        }

        void OnDestroy() => Deactivate();
    }
}
