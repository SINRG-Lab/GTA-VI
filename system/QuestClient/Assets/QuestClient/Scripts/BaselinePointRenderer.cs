using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.XR;

namespace Vs4d.Quest
{
    public sealed class BaselinePointRenderer : MonoBehaviour
    {
        sealed class ObjectBuffers : IDisposable
        {
            public ComputeBuffer Positions;
            public ComputeBuffer Colors;
            public Material Material;
            public int[] ViewRanges;
            public Vector3[] CameraOrigins;
            public int Capacity;
            public int Count;
            public void Dispose()
            {
                Positions?.Release(); Colors?.Release();
                if (Material != null) Destroy(Material);
            }
        }

        readonly Dictionary<ushort, ObjectBuffers> objects = new();
        readonly RenderTexture[] front = new RenderTexture[2];
        readonly RenderTexture[] sum = new RenderTexture[2];
        bool hasLivo;
        static readonly int FirstPoint = Shader.PropertyToID("_LivoFirstPoint");
        static readonly int Origin = Shader.PropertyToID("_LivoCameraOrigin");
        Shader shader, blendShader;
        Transform sceneRoot;
        Camera renderCamera;
        CommandBuffer prepareBlend, drawCommands;
        const float LivoPointRadiusMetres = 0.00368f;
        float splatSize;
        bool loggedFirstDraw;

        public ulong DisplayedFrameId { get; private set; }
        public long UploadedBytes { get; private set; }
        public int PointCount { get; private set; }

        public void Initialize(Transform root, float pointSplatSize, Camera camera)
        {
            sceneRoot = root;
            renderCamera = camera != null ? camera
                : throw new ArgumentNullException(nameof(camera));
            splatSize = Mathf.Clamp(pointSplatSize, 0.0005f, 0.1f);
            shader = Resources.Load<Shader>("Vs4dBaselinePointSplats");
            if (shader == null) throw new InvalidOperationException("Baseline point-splat shader is missing");
            blendShader = Resources.Load<Shader>("Vs4dLivoViewBlend");
            if (blendShader == null) throw new InvalidOperationException("LiVo blend shader is missing");
            drawCommands = new CommandBuffer { name = "VS4D baseline point splats" };
            // A camera command buffer executes inside OpenXR's Vulkan render
            // pass. Graphics.DrawProcedural queued from OnRenderObject runs
            // after that pass and can silently miss the XR camera entirely.
            prepareBlend = new CommandBuffer { name = "LiVo eye-space surfaces" };
            Camera.onPreCull += PrepareLivo;
            renderCamera.AddCommandBuffer(CameraEvent.AfterForwardOpaque, drawCommands);
        }

        /// <summary>
        /// Drops every buffered object and stops drawing.
        ///
        /// Called between runs. A finished baseline run leaves its last frame
        /// splatted on screen, which in a back-to-back session (the user study
        /// plays four conditions without leaving the app) means the previous
        /// condition is still visible through the next one's connect, and stays
        /// mixed into a mesh condition that never touches these buffers. The
        /// counters go with it: UploadedBytes is reported as the run summary's
        /// gpuUploadedBytes, so leaving it running would charge every later
        /// baseline trial with the earlier ones' uploads.
        /// </summary>
        public void Clear()
        {
            // Commands first: they reference the buffers being released.
            hasLivo = false;
            prepareBlend?.Clear();
            drawCommands?.Clear();
            ReleaseBlendTargets();
            foreach (var buffers in objects.Values) buffers.Dispose();
            objects.Clear();
            PointCount = 0;
            DisplayedFrameId = 0;
            UploadedBytes = 0;
            loggedFirstDraw = false;
        }

        public void Present(BaselineDecodedFrame frame)
        {
            if (frame?.Objects == null) return;
            PointCount = 0;
            foreach (var source in frame.Objects)
            {
                var activeShader = source.ViewRanges == null ? shader : blendShader;
                if (!objects.TryGetValue(source.ObjectId, out var target) || target.Material.shader != activeShader)
                {
                    target?.Dispose();
                    target = new ObjectBuffers { Material = new Material(activeShader) };
                    if (source.ViewRanges != null)
                    {
                        target.Material.enableInstancing = true;
                        target.Material.SetFloat("_LivoObject", source.ObjectId + 1);
                    }
                    objects[source.ObjectId] = target;
                }
                EnsureCapacity(target, source.PointCount);
                if (source.PointCount > 0)
                {
                    target.Positions.SetData(source.Positions, 0, 0, source.PointCount * 3);
                    target.Colors.SetData(source.Colors, 0, 0, source.PointCount);
                    UploadedBytes += source.PointCount * 16L;
                }
                target.Material.SetFloat("_SplatSize", source.ViewRanges != null ? LivoPointRadiusMetres : splatSize);
                target.ViewRanges = source.ViewRanges;
                target.CameraOrigins = source.SourceCameraOrigins;
                target.Count = source.PointCount;
                PointCount += source.PointCount;
            }
            DisplayedFrameId = frame.FrameId;
            RebuildDrawCommands();
        }

        static int NextCapacity(int needed)
        {
            var result = 1024;
            while (result < needed && result <= int.MaxValue / 2) result *= 2;
            return Math.Max(result, needed);
        }

        void EnsureCapacity(ObjectBuffers buffers, int needed)
        {
            if (needed <= buffers.Capacity) return;
            buffers.Positions?.Release(); buffers.Colors?.Release();
            buffers.Capacity = NextCapacity(needed);
            buffers.Positions = new ComputeBuffer(buffers.Capacity * 3, 4, ComputeBufferType.Structured);
            buffers.Colors = new ComputeBuffer(buffers.Capacity, 4, ComputeBufferType.Structured);
            buffers.Material.SetBuffer("_Positions", buffers.Positions);
            buffers.Material.SetBuffer("_Colors", buffers.Colors);
        }

        void ReleaseBlendTargets()
        {
            for (int eye = 0; eye < 2; eye++)
            {
                if (front[eye] != null) Destroy(front[eye]);
                if (sum[eye] != null) Destroy(sum[eye]);
                front[eye] = sum[eye] = null;
            }
        }

        static RenderTexture BlendTarget(int width, int height, RenderTextureFormat format, bool stencil)
        {
            var desc = new RenderTextureDescriptor(width, height, format, 24) { sRGB = false };
            if (stencil)
                desc.depthStencilFormat = UnityEngine.Experimental.Rendering.GraphicsFormatUtility
                    .GetDepthStencilFormat(24, 8);
            return new RenderTexture(desc) { filterMode = FilterMode.Point, wrapMode = TextureWrapMode.Clamp };
        }

        // Finish all target switches and depth/stencil clears before the XR camera
        // starts rendering. Its command buffer only draws depth-tested geometry.
        void PrepareLivo(Camera camera)
        {
            if (camera != renderCamera || !hasLivo) return;
            bool stereo = camera.stereoEnabled;
            int width = stereo ? XRSettings.eyeTextureWidth : camera.scaledPixelWidth;
            int height = stereo ? XRSettings.eyeTextureHeight : camera.scaledPixelHeight;
            width = Mathf.Max(1, width);
            height = Mathf.Max(1, height);
            if (front[0] != null && (front[0].width != width || front[0].height != height))
                ReleaseBlendTargets();

            prepareBlend.Clear();
            prepareBlend.SetGlobalVector("_LivoTargetSize",
                new Vector4(width, height, 1f / width, 1f / height));
            for (int eye = 0; eye < (stereo ? 2 : 1); eye++)
            {
                if (front[eye] == null)
                {
                    front[eye] = BlendTarget(width, height, RenderTextureFormat.RGFloat, false);
                    sum[eye] = BlendTarget(width, height, RenderTextureFormat.ARGBHalf, true);
                }
                if ((!front[eye].IsCreated() && !front[eye].Create()) ||
                    (!sum[eye].IsCreated() && !sum[eye].Create()))
                {
                    Debug.LogError($"LiVo could not allocate {width} × {height} render targets for eye {eye}");
                    drawCommands.Clear();
                    hasLivo = false;
                    return;
                }
                var side = (Camera.StereoscopicEye)eye;
                var view = stereo ? camera.GetStereoViewMatrix(side) : camera.worldToCameraMatrix;
                var projection = stereo ? camera.GetStereoProjectionMatrix(side) : camera.projectionMatrix;
                var vp = GL.GetGPUProjectionMatrix(projection, true) * view;
                var eyeToWorld = view.inverse;
                prepareBlend.SetGlobalMatrix("_LivoCaptureVP", vp);
                prepareBlend.SetGlobalVector("_LivoEyeRight", eyeToWorld.GetColumn(0));
                prepareBlend.SetGlobalVector("_LivoEyeUp", eyeToWorld.GetColumn(1));
                prepareBlend.SetGlobalVector("_LivoEyePosition", eyeToWorld.GetColumn(3));
                prepareBlend.SetGlobalVector("_LivoEyeDepth", -view.GetRow(2));

                prepareBlend.SetRenderTarget(front[eye]);
                prepareBlend.ClearRenderTarget(true, true, Color.clear);
                prepareBlend.SetGlobalInt(FirstPoint, 0);
                foreach (var obj in objects.Values)
                    if (obj.Count > 0 && obj.ViewRanges != null)
                        prepareBlend.DrawProcedural(Matrix4x4.identity, obj.Material, 0,
                            MeshTopology.Triangles, obj.Count * 6);

                prepareBlend.SetRenderTarget(sum[eye]);
                prepareBlend.ClearRenderTarget(true, true, Color.clear);
                prepareBlend.SetGlobalTexture("_LivoCaptureFront", front[eye]);
                foreach (var obj in objects.Values)
                    if (obj.Count > 0 && obj.ViewRanges != null) AccumulateViews(obj);

                prepareBlend.SetGlobalMatrix(eye == 0 ? "_LivoLeftVP" : "_LivoRightVP", vp);
                prepareBlend.SetGlobalTexture(eye == 0 ? "_LivoFront" : "_LivoFrontRight", front[eye]);
                prepareBlend.SetGlobalTexture(eye == 0 ? "_LivoSum" : "_LivoSumRight", sum[eye]);
            }
            // Multipass uses a mono shader invocation for each active eye.
            bool rightEye = camera.stereoActiveEye == Camera.MonoOrStereoscopicEye.Right;
            prepareBlend.SetGlobalInt("_LivoRightEye", rightEye ? 1 : 0);
            Graphics.ExecuteCommandBuffer(prepareBlend);
        }

        void AccumulateViews(ObjectBuffers obj)
        {
            for (int v = 0; v < obj.CameraOrigins.Length; v++)
            {
                int count = obj.ViewRanges[2 * v + 1];
                if (count == 0) continue;
                // Keep the weighted colors accumulated so far. Reset only this
                // view's depth and stencil, then contribute its nearest splat once.
                prepareBlend.ClearRenderTarget(true, false, Color.clear);
                prepareBlend.SetGlobalInt(FirstPoint, obj.ViewRanges[2 * v]);
                prepareBlend.SetGlobalVector(Origin, sceneRoot.TransformPoint(obj.CameraOrigins[v]));
                prepareBlend.DrawProcedural(Matrix4x4.identity, obj.Material, 1,
                    MeshTopology.Triangles, count * 6);
                prepareBlend.DrawProcedural(Matrix4x4.identity, obj.Material, 2,
                    MeshTopology.Triangles, count * 6);
            }
        }

        void RebuildDrawCommands()
        {
            if (sceneRoot == null || drawCommands == null) return;
            drawCommands.Clear();
            hasLivo = false;
            int drawCount = 0;
            foreach (var obj in objects.Values)
            {
                if (obj.Count <= 0) continue;
                obj.Material.SetMatrix("_StreamToWorld", sceneRoot.localToWorldMatrix);
                bool livo = obj.ViewRanges != null;
                hasLivo |= livo;
                drawCommands.DrawProcedural(Matrix4x4.identity, obj.Material, livo ? 3 : 0,
                    MeshTopology.Triangles, obj.Count * 6);
                drawCount++;
            }
            if (!loggedFirstDraw && drawCount > 0)
            {
                loggedFirstDraw = true;
                Debug.Log($"Quest baseline point renderer queued {drawCount} object draw(s), "
                          + $"{PointCount} points on camera={renderCamera.name}");
            }
        }

        void OnDestroy()
        {
            if (renderCamera != null && drawCommands != null)
                renderCamera.RemoveCommandBuffer(CameraEvent.AfterForwardOpaque, drawCommands);
            Camera.onPreCull -= PrepareLivo;
            ReleaseBlendTargets();
            prepareBlend?.Release();
            drawCommands?.Release();
            drawCommands = null;
            foreach (var buffers in objects.Values) buffers.Dispose();
            objects.Clear();
        }
    }
}
