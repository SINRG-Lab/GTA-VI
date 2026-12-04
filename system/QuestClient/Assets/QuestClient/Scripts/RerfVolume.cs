using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

namespace Vs4d.Quest
{
    // GPU state shared by placements of the same trained performer.
    sealed class RerfVolume : IDisposable
    {
        readonly NevoCatalogObject model;
        readonly ComputeShader shader;
        readonly int inverse, reconstruct, buildMask;
        readonly ComputeBuffer weights, map, motion, parameters, mask;
        ComputeBuffer current, previous, coefficients, residual;
        int capacity;
        readonly float[] parameterValues = new float[157];
        public int Frame { get; private set; } = -1;
        public int Epoch { get; private set; } = -1;
        public ComputeBuffer Field => current;
        public ComputeBuffer Mask => mask;
        public ComputeBuffer Weights => weights;

        public RerfVolume(NevoCatalogObject model, byte[] bytes, ComputeShader shader)
        {
            this.model = model;
            this.shader = shader;
            if (bytes.Length != 22832 * 4) throw new InvalidDataException("Incorrect ReRF network length");
            var network = new float[bytes.Length / 4];
            Buffer.BlockCopy(bytes, 0, network, 0, bytes.Length);
            inverse = shader.FindKernel("InverseDct");
            reconstruct = shader.FindKernel("Reconstruct");
            buildMask = shader.FindKernel("BuildMask");
            int[] d = model.dims;
            int voxels = checked(d[0] * d[1] * d[2]);
            int bricks = checked(((d[0] + 7) / 8) * ((d[1] + 7) / 8) * ((d[2] + 7) / 8));
            try
            {
                weights = new ComputeBuffer(network.Length, 4);
                weights.SetData(network);
                map = new ComputeBuffer(bricks, 4);
                mask = new ComputeBuffer(bricks * 17, 4);
                motion = new ComputeBuffer(bricks * 2, 4);
                parameters = new ComputeBuffer(parameterValues.Length, 4);
                current = new ComputeBuffer(checked(voxels * 7), 4);
                previous = new ComputeBuffer(checked(voxels * 7), 4);
            }
            catch { Dispose(); throw; }
        }

        public void Reserve(int blocks)
        {
            if (capacity < blocks)
            {
                coefficients?.Release();
                residual?.Release();
                capacity = Mathf.NextPowerOfTwo(blocks);
                coefficients = new ComputeBuffer(checked(capacity * 13 * 256), 4);
                residual = new ComputeBuffer(checked(capacity * 13 * 512), 4);
            }
        }

        public void Apply(RerfFrame f, int epoch)
        {
            if (f.Index != 0 && (epoch != Epoch || f.Index != Frame + 1))
                throw new InvalidDataException("Missing ReRF motion reference");
            Reserve(f.Blocks);
            coefficients.SetData(f.Coefficients, 0, 0, f.Blocks * 13 * 256);
            map.SetData(f.BlockMap);
            motion.SetData(f.Motion);
            Array.Copy(f.Quality, parameterValues, 13);
            Array.Copy(f.Pca, 0, parameterValues, 13, 144);
            parameters.SetData(parameterValues);
            shader.SetBuffer(inverse, "_Coeff", coefficients);
            shader.SetBuffer(inverse, "_Residual", residual);
            shader.SetBuffer(inverse, "_Model", weights);
            shader.SetBuffer(inverse, "_Params", parameters);
            shader.Dispatch(inverse, f.Blocks, 13, 1);
            int[] d = model.dims;
            shader.SetInts("_Dims", d);
            shader.SetVector("_Extent", Vector(model.upper) - Vector(model.lower));
            shader.SetInt("_Key", f.Index == 0 ? 1 : 0);
            shader.SetBuffer(reconstruct, "_Previous", current);
            shader.SetBuffer(reconstruct, "_Next", previous);
            shader.SetBuffer(reconstruct, "_BlockMap", map);
            shader.SetBuffer(reconstruct, "_Motion", motion);
            shader.SetBuffer(reconstruct, "_Params", parameters);
            shader.SetBuffer(reconstruct, "_Residual", residual);
            shader.Dispatch(reconstruct, (d[0] + 3) / 4, (d[1] + 3) / 4, (d[2] + 3) / 4);
            shader.SetBuffer(buildMask, "_Field", previous);
            shader.SetBuffer(buildMask, "_Mask", mask);
            double sigma = -Math.Log(1.0 - model.maskThreshold) / (model.interval * 2);
            shader.SetFloat("_RawThreshold", (float)Math.Log(Math.Exp(sigma) - 1) - model.actShift);
            shader.Dispatch(buildMask, (d[0] + 7) / 8, (d[1] + 7) / 8, (d[2] + 7) / 8);
            (current, previous) = (previous, current);
            Frame = f.Index;
            Epoch = epoch;
        }

        public static Vector3 Vector(float[] v) => new Vector3(v[0], v[1], v[2]);

        public void Dispose()
        {
            current?.Release(); previous?.Release(); weights?.Release(); coefficients?.Release();
            residual?.Release(); mask?.Release(); map?.Release(); parameters?.Release(); motion?.Release();
        }
    }

    sealed class RerfDisplay : IDisposable
    {
        readonly Transform root;
        readonly Shader shader;
        readonly Dictionary<string, MeshRenderer> visuals = new();
        public RerfDisplay(Transform root)
        {
            this.root = root;
            shader = Resources.Load<Shader>("Vs4dRerfVolume");
            if (shader == null || !shader.isSupported) throw new InvalidOperationException("ReRF volume shader unavailable");
        }

        public MeshRenderer Bind(NevoCatalogObject o, RerfVolume volume)
        {
            if (!visuals.TryGetValue(o.name, out var renderer))
            {
                var node = GameObject.CreatePrimitive(PrimitiveType.Cube);
                node.name = "ReRF " + o.name;
                UnityEngine.Object.Destroy(node.GetComponent<Collider>());
                node.transform.SetParent(root, false);
                var matrix = Matrix4x4.identity;
                for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) matrix[r, c] = o.transform[r * 4 + c];
                var flip = Matrix4x4.Scale(new Vector3(1, 1, -1));
                var pose = flip * matrix * flip;
                var lower = RerfVolume.Vector(o.lower);
                var upper = RerfVolume.Vector(o.upper);
                var center = flip.MultiplyPoint3x4((lower + upper) / 2);
                node.transform.localPosition = pose.MultiplyPoint3x4(center);
                node.transform.localRotation = Quaternion.LookRotation(pose.GetColumn(2), pose.GetColumn(1));
                node.transform.localScale = Vector3.Scale(pose.lossyScale, upper - lower);
                renderer = node.GetComponent<MeshRenderer>();
                renderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                renderer.receiveShadows = false;
                var mat = new Material(shader);
                renderer.sharedMaterial = mat;
                mat.SetVector("_DimsFloat", new Vector4(o.dims[0], o.dims[1], o.dims[2], 0));
                mat.SetVector("_Extent", upper - lower);
                mat.SetFloat("_Step", o.step);
                mat.SetFloat("_Shift", o.actShift);
                mat.SetFloat("_Interval", o.interval);
                visuals.Add(o.name, renderer);
            }
            renderer.sharedMaterial.SetBuffer("_Field", volume.Field);
            renderer.sharedMaterial.SetBuffer("_Mask", volume.Mask);
            renderer.sharedMaterial.SetBuffer("_Model", volume.Weights);
            return renderer;
        }

        public void Retain(HashSet<string> selected)
        {
            foreach (var name in new List<string>(visuals.Keys))
                if (!selected.Contains(name)) Remove(name);
        }

        public int CountVisible(Camera camera)
        {
            var planes = GeometryUtility.CalculateFrustumPlanes(camera);
            int count = 0;
            foreach (var renderer in visuals.Values)
                if (GeometryUtility.TestPlanesAABB(planes, renderer.bounds)) count++;
            return count;
        }

        void Remove(string name)
        {
            var renderer = visuals[name];
            UnityEngine.Object.Destroy(renderer.sharedMaterial);
            UnityEngine.Object.Destroy(renderer.gameObject);
            visuals.Remove(name);
        }
        public void Dispose()
        {
            foreach (var name in new List<string>(visuals.Keys)) Remove(name);
        }
    }
}
