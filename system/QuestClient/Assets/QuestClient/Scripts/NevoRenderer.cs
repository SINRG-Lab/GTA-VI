using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;

namespace Vs4d.Quest
{
    /// <summary>Head-tracked renderer for NeVo's streamed nearest-yaw 2.5D views.</summary>
    public sealed class NevoRenderer : MonoBehaviour
    {
        sealed class ObjectVisual
        {
            public GameObject Node;
            public Renderer Renderer;
            public Material Material;
            public Texture Texture;
            public Vector2 Size;
        }

        readonly Dictionary<ushort, ObjectVisual> objects = new();
        readonly HashSet<Texture> accountedTextures = new();
        Transform sceneRoot;
        Camera renderCamera;
        Shader shader;

        internal Transform SceneRoot => sceneRoot;
        internal Camera RenderCamera => renderCamera;
        public int VisibleObjectCount { get; private set; }
        public long UploadedBytes { get; private set; }

        public void Initialize(Transform root, Camera camera)
        {
            sceneRoot = root ?? throw new ArgumentNullException(nameof(root));
            renderCamera = camera ?? throw new ArgumentNullException(nameof(camera));
            enabled = true;
        }

        public void Present(IEnumerable<NevoObjectFrame> frame)
        {
            if (shader == null) shader = Resources.Load<Shader>("Vs4dNevoBillboard");
            if (shader == null) throw new InvalidOperationException("NeVo billboard shader is missing");
            var live = new HashSet<ushort>();
            foreach (var source in frame)
            {
                live.Add(source.ObjectId);
                if (!objects.TryGetValue(source.ObjectId, out var visual))
                {
                    var node = GameObject.CreatePrimitive(PrimitiveType.Quad);
                    node.name = "NeVo " + source.Name;
                    node.transform.SetParent(sceneRoot, false);
                    var collider = node.GetComponent<Collider>();
                    if (collider != null) Destroy(collider);
                    var material = new Material(shader) { name = "NeVo " + source.Name };
                    var renderer = node.GetComponent<Renderer>();
                    renderer.sharedMaterial = material;
                    visual = new ObjectVisual { Node = node, Renderer = renderer, Material = material };
                    objects[source.ObjectId] = visual;
                }
                visual.Node.transform.localPosition = new Vector3(
                    source.Position.x, source.Position.y, -source.Position.z);
                visual.Node.transform.localScale = new Vector3(source.Size.x, source.Size.y, 1f);
                visual.Material.mainTexture = source.Texture;
                visual.Texture = source.Texture;
                visual.Size = source.Size;
                if (accountedTextures.Add(source.Texture))
                    UploadedBytes += (long)source.Texture.width * source.Texture.height * 4;
            }
            foreach (var stale in objects.Where(value => !live.Contains(value.Key)).ToArray())
            {
                DestroyVisual(stale.Value);
                objects.Remove(stale.Key);
            }
            FaceCamera();
        }

        void LateUpdate() => FaceCamera();

        void FaceCamera()
        {
            if (renderCamera == null || objects.Count == 0) { VisibleObjectCount = 0; return; }
            var planes = GeometryUtility.CalculateFrustumPlanes(renderCamera);
            VisibleObjectCount = 0;
            foreach (var visual in objects.Values)
            {
                var direction = renderCamera.transform.position - visual.Node.transform.position;
                direction.y = 0;
                if (direction.sqrMagnitude > 0.000001f)
                    visual.Node.transform.rotation = Quaternion.LookRotation(direction.normalized, Vector3.up);
                var visible = visual.Texture != null
                              && GeometryUtility.TestPlanesAABB(planes, visual.Renderer.bounds);
                visual.Renderer.enabled = visible;
                if (visible) VisibleObjectCount++;
            }
        }

        static void DestroyVisual(ObjectVisual visual)
        {
            if (visual.Material != null) Destroy(visual.Material);
            if (visual.Node != null) Destroy(visual.Node);
        }

        public void Clear()
        {
            foreach (var visual in objects.Values) DestroyVisual(visual);
            objects.Clear();
            accountedTextures.Clear();
            VisibleObjectCount = 0;
            UploadedBytes = 0;
        }

        void OnDestroy() => Clear();
    }
}
