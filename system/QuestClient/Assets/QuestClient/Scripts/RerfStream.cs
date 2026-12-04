using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.Rendering;

namespace Vs4d.Quest
{
    sealed class RerfSegment
    {
        public int Epoch;
        public NevoCatalogObject[] Objects;
        public Dictionary<string, byte[]> Files;
    }

    sealed class RerfStream : IDisposable
    {
        readonly NevoCatalog catalog;
        readonly Func<string, CancellationToken, int?, Task<byte[]>> get;
        readonly ComputeShader shader;
        readonly RerfDisplay display;
        readonly Camera camera;
        readonly Dictionary<string, byte[]> models = new();
        readonly Dictionary<string, RerfVolume> volumes = new();
        readonly Dictionary<string, Task<RerfFrame>> pending = new();
        RerfSegment active;

        public int Visible => display.CountVisible(camera);
        public long UploadedBytes { get; private set; }

        public RerfStream(NevoCatalog catalog, NevoRenderer renderer,
            Func<string, CancellationToken, int?, Task<byte[]>> get)
        {
            this.catalog = catalog;
            this.get = get;
            camera = renderer.RenderCamera;
            shader = Resources.Load<ComputeShader>("Vs4dRerfDecode");
            if (shader == null || !SystemInfo.supportsComputeShaders)
                throw new InvalidOperationException("Quest ReRF compute decoder unavailable");
            display = new RerfDisplay(renderer.SceneRoot);
        }

        public async Task HoldFirstFrame(RerfDiagnostic probe, CancellationToken token)
        {
            var obj = catalog.objects.Single();
            var entry = obj.frames.Single();
            byte[] model = null, bytes = null;
            RerfFrame decoded = null;
            RerfVolume field = null;
            await probe.Measure("download", async () =>
            {
                model = await get(obj.model, token, null);
                bytes = await get(entry.file, token, 0);
                if (bytes.LongLength != entry.encodedBytes) throw new InvalidDataException("Incomplete UMA0 keyframe");
            });
            await probe.Measure("buffer_allocation", () =>
            {
                field = new RerfVolume(obj, model, shader);
                volumes.Add(obj.model, field);
                return Task.CompletedTask;
            });
            await probe.Measure("cpu_decode", async () =>
            {
                decoded = await Task.Run(() => RerfFrame.Decode(bytes, 0, bytes.Length, 0, obj.dims), token);
            });
            await probe.Measure("scratch_allocation", () =>
            {
                field.Reserve(decoded.Blocks);
                return Task.CompletedTask;
            });
            var gpuClock = new System.Diagnostics.Stopwatch();
            var gpuDone = new TaskCompletionSource<double>(TaskCreationOptions.RunContinuationsAsynchronously);
            await probe.Measure("gpu_decode_submit", () =>
            {
                if (!SystemInfo.supportsAsyncGPUReadback)
                    throw new NotSupportedException("ReRF timing requires asynchronous GPU readback");
                gpuClock.Start();
                field.Apply(decoded, 0);
                // The mask is written by the final kernel. Read a single word to
                // observe completion without copying the reconstructed volume.
                AsyncGPUReadback.Request(field.Mask, sizeof(uint), 0, request =>
                {
                    if (request.hasError) gpuDone.TrySetException(new IOException("ReRF mask readback failed"));
                    else gpuDone.TrySetResult(gpuClock.Elapsed.TotalMilliseconds);
                });
                return Task.CompletedTask;
            });
            await probe.Mark("gpu_decode", "awaiting_completion");
            using (token.Register(() => gpuDone.TrySetCanceled()))
            {
                double elapsed;
                try { elapsed = await gpuDone.Task; }
                catch (Exception error) when (!token.IsCancellationRequested)
                {
                    await probe.Mark("gpu_decode", "failed", detail: error.Message);
                    throw;
                }
                await probe.Mark("gpu_decode", "completed", elapsed, "upload and dispatch through mask readback");
            }
            MeshRenderer renderer = null;
            await probe.Measure("wait_for_view", async () =>
            {
                if (!SystemInfo.supportsGraphicsFence || GraphicsSettings.currentRenderPipeline != null)
                    throw new NotSupportedException("First draw probe requires graphics fences and the built-in XR camera");
                renderer = display.Bind(obj, field);
                renderer.enabled = false;
                var planes = new Plane[6];
                while (true)
                {
                    token.ThrowIfCancellationRequested();
                    GeometryUtility.CalculateFrustumPlanes(camera, planes);
                    if (GeometryUtility.TestPlanesAABB(planes, renderer.bounds)) break;
                    await Task.Yield();
                }
            });
            await probe.Measure("first_draw", () =>
                renderer.gameObject.AddComponent<RerfFirstDraw>().Observe(camera, token));
        }

        public async Task<NevoStreamSegment> Download(int segment, int window, IEnumerable<string> names,
                                                       CancellationToken token)
        {
            var selected = names == null ? null : new HashSet<string>(names, StringComparer.Ordinal);
            var objects = catalog.objects.Where(o => selected == null || selected.Contains(o.name)).ToArray();
            if (selected != null && selected.Count != objects.Length) throw new InvalidDataException("Unknown ReRF object");
            int first = VisualSourceWindow.FirstFrame(segment, window, catalog.frameCount);
            int epoch = segment / (catalog.frameCount / window);
            var files = new Dictionary<string, byte[]>();
            // Newly visible subjects may enter on a P-frame. Keep the compressed
            // first segment as its reference, or fetch it on a cold entry.
            var previous = active;
            async Task Fetch(NevoCatalogObject o)
            {
                if (!models.ContainsKey(o.model)) models[o.model] = await get(o.model, token, null);
                for (int s = 0; s <= (first + window - 1) / catalog.fps; s++)
                {
                    string path = o.segments[s];
                    if (s < first / catalog.fps && previous != null && previous.Epoch == epoch
                        && previous.Files.TryGetValue(path, out var cached))
                        files[path] = cached;
                    else
                        files[path] = await get(path, token, segment);
                    var end = o.frames[(s + 1) * catalog.fps - 1];
                    if (files[path].LongLength != end.offset + end.encodedBytes)
                        throw new InvalidDataException("Incomplete ReRF segment " + path);
                }
            }
            await Task.WhenAll(objects.GroupBy(o => o.model).Select(group => Fetch(group.First())));
            return new NevoStreamSegment(segment, new RerfSegment { Epoch = epoch, Objects = objects, Files = files });
        }

        public void Activate(RerfSegment segment)
        {
            active = segment;
            pending.Clear();
            display.Retain(new HashSet<string>(active.Objects.Select(o => o.name)));
            var keep = new HashSet<string>(active.Objects.Select(o => o.model));
            foreach (var id in volumes.Keys.Where(id => !keep.Contains(id)).ToArray())
            {
                volumes[id].Dispose();
                volumes.Remove(id);
            }
        }

        Task<RerfFrame> Decode(NevoCatalogObject o, int index, int[] reuse = null)
        {
            var f = o.frames[index];
            if (!active.Files.TryGetValue(f.file, out var blob)) return null;
            return Task.Run(() => RerfFrame.Decode(blob, f.offset, checked((int)f.encodedBytes), index, o.dims, reuse));
        }

        public bool TryPresent(int target, out NevoPresentedFrame presented, bool waitForDecode = false)
        {
            presented = null;
            bool ready = true;
            foreach (var o in active.Objects.GroupBy(o => o.model).Select(group => group.First()))
            {
                if (!volumes.TryGetValue(o.model, out var field))
                    volumes[o.model] = field = new RerfVolume(o, models[o.model], shader);
                if (field.Epoch == active.Epoch && field.Frame == target) continue;
                int next = field.Epoch == active.Epoch ? field.Frame + 1 : 0;
                if (next > target) throw new InvalidDataException("ReRF presentation moved backwards inside a GOP");
                if (!pending.TryGetValue(o.model, out var task))
                    pending[o.model] = task = Decode(o, next) ?? throw new InvalidDataException("Missing ReRF predecessor");
                if (!waitForDecode && !task.IsCompleted) { ready = false; continue; }
                var frame = task.GetAwaiter().GetResult();
                if (frame.Index != next) throw new InvalidDataException("Mismatched ReRF reference");
                field.Apply(frame, active.Epoch);
                UploadedBytes += 4L * (frame.Blocks * 13 * 256 + frame.BlockMap.Length + frame.Motion.Length + 157);
                pending.Remove(o.model);
                if (next + 1 < catalog.frameCount)
                {
                    var ahead = Decode(o, next + 1, frame.Coefficients);
                    if (ahead != null) pending[o.model] = ahead;
                }
                if (next != target) ready = false;
            }
            if (!ready) return false;
            foreach (var o in active.Objects) display.Bind(o, volumes[o.model]);
            var bytes = active.Objects.GroupBy(o => o.model).Sum(g => g.First().frames[target].encodedBytes);
            presented = new NevoPresentedFrame
            {
                Frame = target,
                Objects = active.Objects.Length,
                VisibleObjects = Visible,
                EncodedBytes = bytes,
                ExportBytes = bytes
            };
            return true;
        }

        public void Dispose()
        {
            display.Dispose();
            foreach (var field in volumes.Values) field.Dispose();
            volumes.Clear();
            models.Clear(); pending.Clear(); active = null;
        }
    }
}
