using System;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using UnityEngine;

namespace Vs4d.Quest
{
    public sealed class DecodedMeshData
    {
        public Vector3[] Vertices;
        public Vector3[] Normals;
        public Vector2[] Uvs;
        public Color[] Colors;
        public int[] Indices;
    }

    public static class DracoDecoder
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        const string Library = "vs4d_draco";
        [DllImport(Library)] static extern IntPtr vs4d_draco_decode(byte[] data, int size);
        [DllImport(Library)] static extern void vs4d_draco_counts(IntPtr mesh, out int vertices,
            out int indices, out int hasNormals, out int hasUvs, out int hasColors);
        [DllImport(Library)] static extern void vs4d_draco_copy(IntPtr mesh, float[] positions,
            float[] normals, float[] uvs, float[] colors, int[] indices);
        [DllImport(Library)] static extern void vs4d_draco_release(IntPtr mesh);
#endif

        public static Task<DecodedMeshData> DecodeAsync(byte[] bytes, float scale) =>
            Task.Run(() => Decode(bytes, scale));

        public static DecodedMeshData Decode(byte[] bytes, float scale)
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            var handle = vs4d_draco_decode(bytes, bytes.Length);
            if (handle == IntPtr.Zero) throw new InvalidOperationException("Draco rejected the mesh");
            try
            {
                vs4d_draco_counts(handle, out var vertexCount, out var indexCount,
                    out var hasNormals, out var hasUvs, out var hasColors);
                var p = new float[vertexCount * 3];
                var n = hasNormals != 0 ? new float[vertexCount * 3] : null;
                var uv = hasUvs != 0 ? new float[vertexCount * 2] : null;
                var c = hasColors != 0 ? new float[vertexCount * 3] : null;
                var indices = new int[indexCount];
                vs4d_draco_copy(handle, p, n, uv, c, indices);
                var result = new DecodedMeshData
                {
                    Vertices = new Vector3[vertexCount],
                    Normals = n == null ? null : new Vector3[vertexCount],
                    Uvs = uv == null ? null : new Vector2[vertexCount],
                    Colors = c == null ? null : new Color[vertexCount],
                    Indices = indices,
                };
                for (var i = 0; i < vertexCount; i++)
                {
                    result.Vertices[i] = new Vector3(p[i * 3], p[i * 3 + 1], -p[i * 3 + 2]) * scale;
                    if (n != null) result.Normals[i] = new Vector3(n[i * 3], n[i * 3 + 1], -n[i * 3 + 2]);
                    if (uv != null) result.Uvs[i] = new Vector2(uv[i * 2], uv[i * 2 + 1]);
                    if (c != null) result.Colors[i] = new Color(c[i * 3], c[i * 3 + 1], c[i * 3 + 2], 1);
                }
                for (var i = 0; i + 2 < indices.Length; i += 3)
                    (indices[i + 1], indices[i + 2]) = (indices[i + 2], indices[i + 1]);
                return result;
            }
            finally { vs4d_draco_release(handle); }
#else
            throw new PlatformNotSupportedException("Draco decoding is available in the Quest Android build");
#endif
        }
    }
}

