using System.Linq;
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using Newtonsoft.Json.Linq;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.Rendering;

namespace Vs4d.Quest
{
    /// <summary>
    /// Loads the authored venue and representative first-frame meshes before a
    /// broadcast starts. Source files live in QuestClient/meshes while working
    /// in the editor and are staged into StreamingAssets by QuestBuild for APKs.
    /// </summary>
    public sealed class StartupEnvironment : MonoBehaviour
    {
        public const string StreamingFolder = "Vs4dStartup";

        public static string[] RequiredAssetFiles => PreviewAssets.Concat(GtaviPreviews)
            .SelectMany(asset => new[] { asset.mesh, asset.texture })
            .Prepend("outdoor_music_stage_venue.glb").Distinct().ToArray();

        public static readonly string[] RequiredSkyboxResources =
        {
            "StartupEnvironment/Skyboxes/kloppenheim_07_4k",
            "StartupEnvironment/Skyboxes/moonlit_golf_4k",
            "StartupEnvironment/Skyboxes/evening_field_4k",
        };

        public static readonly string[] RequiredGroundResources =
        {
            "StartupEnvironment/Ground/dense_grass_color",
            "StartupEnvironment/Ground/dense_grass_normal_gl",
            "StartupEnvironment/Ground/dense_grass_roughness",
            "StartupEnvironment/Ground/dense_grass_displacement",
            "StartupEnvironment/Ground/dense_grass_ao",
            "StartupEnvironment/Ground/worn_grass_color",
            "StartupEnvironment/Ground/worn_grass_normal_gl",
            "StartupEnvironment/Ground/worn_grass_roughness",
            "StartupEnvironment/Ground/worn_grass_displacement",
        };

        static readonly (string logicalName, string mesh, string texture)[] PreviewAssets =
        {
            ("dancer", "dancer_fr0001.obj", "dancer_fr0001.png"),
            ("basketball", "basketball_player_fr0001.obj", "basketball_player_fr0001.png"),
            ("mitch", "mitch_fr0001.obj", "mitch_fr0001.png"),
            ("thomas", "thomas_fr0618.obj", "thomas_fr0618.png"),
            ("uma0", "UMA0_000900.obj", "UMA0_000900.png"),
            ("uma1", "UMA1_001800.obj", "UMA1_001800.png"),
            ("uma2", "UMA2_003900.obj", "UMA2_003900.png"),
            ("uma3", "UMA3_004900.obj", "UMA3_004900.png"),
            ("uma4", "UMA4_000900.obj", "UMA4_000900.png"),
        };

        readonly Dictionary<string, GameObject> previews = new(StringComparer.OrdinalIgnoreCase);
        readonly Dictionary<string, Bounds> previewBounds = new(StringComparer.OrdinalIgnoreCase);
        static readonly (string logicalName, string mesh, string texture)[] GtaviPreviews =
        {
            ("UMA0", "UMA0_005088.obj", "UMA0_005088.png"),
            ("UMA0_offstage", "UMA0_offstage_005088.obj", "UMA0_005088.png"),
            ("UMA1", "UMA1_011376.obj", "UMA1_011376.png"),
            ("UMA1_offstage", "UMA1_offstage_011376.obj", "UMA1_011376.png"),
            ("UMA2", "UMA2_009396.obj", "UMA2_009396.png"),
            ("UMA2_offstage", "UMA2_offstage_009396.obj", "UMA2_009396.png"),
            ("UMA3", "UMA3_004563.obj", "UMA3_004563.png"),
            ("UMA3_offstage", "UMA3_offstage_004563.obj", "UMA3_004563.png"),
            ("UMA4", "UMA4_014007.obj", "UMA4_014007.png"),
            ("UMA4_offstage", "UMA4_offstage_014007.obj", "UMA4_014007.png"),
        };
        static readonly HashSet<string> LegacyOnlyNames = PreviewAssets
            .Select(asset => NormalizeName(asset.logicalName))
            .Except(GtaviPreviews.Select(asset => NormalizeName(asset.logicalName))).ToHashSet();
        bool gtaviScene = true;
        bool legacyPreviewsRequested;
        string PreviewKey(string name) => (gtaviScene ? "gtavi:" : "") + NormalizeName(name);

        readonly HashSet<string> hiddenPreviews = new(StringComparer.OrdinalIgnoreCase);
        const string SkyboxPreference = "vs4d.skybox";
        static readonly SkyboxOption[] Skyboxes =
        {
            new("Kloppenheim Night", RequiredSkyboxResources[0],
                new Color(0.045f, 0.055f, 0.09f), new Color(0.025f, 0.028f, 0.035f),
                new Color(0.008f, 0.009f, 0.012f), new Color(0.13f, 0.15f, 0.22f),
                new Color(0.52f, 0.58f, 0.72f), new Vector3(-0.25f, 0.82f, -0.5f)),
            new("Moonlit Golf", RequiredSkyboxResources[1],
                new Color(0.035f, 0.045f, 0.08f), new Color(0.018f, 0.022f, 0.032f),
                new Color(0.006f, 0.007f, 0.01f), new Color(0.1f, 0.12f, 0.2f),
                new Color(0.62f, 0.68f, 0.84f), new Vector3(0.12f, 0.9f, -0.4f)),
            new("Evening Field", RequiredSkyboxResources[2],
                new Color(0.32f, 0.3f, 0.31f), new Color(0.22f, 0.18f, 0.16f),
                new Color(0.055f, 0.045f, 0.04f), new Color(0.32f, 0.28f, 0.25f),
                new Color(1.0f, 0.58f, 0.32f), new Vector3(0.05f, 0.38f, -0.92f)),
        };

        Transform environmentRoot;
        Transform previewRoot;
        Shader meshShader;
        Material skyboxMaterial;
        Material groundMaterial;
        int selectedSkybox;

        public string SelectedSkyboxName => Skyboxes[Mathf.Clamp(selectedSkybox, 0, Skyboxes.Length - 1)].Name;
        public Task EnvironmentReady { get; private set; } = Task.CompletedTask;

        public void Initialize(Transform sceneRoot, Camera xrCamera)
        {
            var startupRoot = new GameObject("StartupSceneRoot").transform;
            startupRoot.SetParent(sceneRoot, false);
            environmentRoot = new GameObject("Startup Environment").transform;
            environmentRoot.SetParent(startupRoot, false);
            previewRoot = new GameObject("Initial Mesh Previews").transform;
            previewRoot.SetParent(startupRoot, false);
            meshShader = Resources.Load<Shader>("Vs4dQuestUnlitTexture");
            if (meshShader == null)
                throw new InvalidOperationException("Resources/Vs4dQuestUnlitTexture.shader is missing");

            CreateGrassGround();
            ConfigureSkybox(xrCamera);
            EnvironmentReady = LoadEnvironment();
            ShowPreviews();
            _ = LoadPreviews(EnvironmentReady, true);
        }

        public void HidePreview(string streamedObjectName)
        {
            // Only representative performers are replaceable. The authored
            // venue and ground remain active while stream content is staged.
            if (environmentRoot != null) environmentRoot.gameObject.SetActive(true);
            var key = PreviewKey(streamedObjectName);
            hiddenPreviews.Add(key);
            if (previews.TryGetValue(key, out var preview) && preview != null)
                preview.SetActive(false);
        }

        /// <summary>
        /// Puts the performer previews back, undoing every HidePreview.
        ///
        /// Called when a run starts, after the previous run's streamed objects
        /// have been cleared. Without it the first condition of a session would
        /// begin against the previews and every later one against an empty
        /// stage, which is a visible difference between conditions that has
        /// nothing to do with the system being rated.
        /// </summary>
        public void ShowPreviews()
        {
            ShowPreviews(null);
        }

        public static bool UsesGtaviPreviews(string scene, IEnumerable<string> objectNames)
        {
            var label = NormalizeName(scene);
            if (label.StartsWith("gtavi", StringComparison.Ordinal)) return true;
            if (label.StartsWith("orbit", StringComparison.Ordinal)) return false;
            return !LegacyOnlyNames.Overlaps(NormalizeNames(objectNames));
        }

        public void ShowPreviews(IEnumerable<string> objectNames, string scene = null)
        {
            var selected = new HashSet<string>(NormalizeNames(objectNames));
            gtaviScene = UsesGtaviPreviews(scene, selected);
            hiddenPreviews.Clear();
            foreach (var family in new[] { false, true })
            foreach (var asset in family ? GtaviPreviews : PreviewAssets)
            {
                var name = NormalizeName(asset.logicalName);
                var key = (family ? "gtavi:" : "") + name;
                var visible = gtaviScene == family && (selected.Count == 0 || selected.Contains(name));
                if (!visible) hiddenPreviews.Add(key);
                if (previews.TryGetValue(key, out var preview) && preview != null)
                    preview.SetActive(visible);
            }

            if (!gtaviScene && !legacyPreviewsRequested)
            {
                legacyPreviewsRequested = true;
                _ = LoadPreviews(EnvironmentReady, false);
            }
        }

        static IEnumerable<string> NormalizeNames(IEnumerable<string> values)
        {
            foreach (var value in values ?? Array.Empty<string>())
                yield return NormalizeName(value);
        }

        public static bool HasPreviewFor(string streamedObjectName)
        {
            var key = NormalizeName(streamedObjectName);
            foreach (var asset in PreviewAssets.Concat(GtaviPreviews))
                if (NormalizeName(asset.logicalName) == key) return true;
            return false;
        }

        // Preview meshes and streamed meshes use the same ORBIT world-space
        // coordinates under SceneRoot. Keeping their parsed bounds lets ABR
        // culling work before a streamed clip has been decoded.
        public bool TryGetObjectBounds(string streamedObjectName, out Bounds bounds) =>
            previewBounds.TryGetValue(PreviewKey(streamedObjectName), out bounds);

        public string CycleSkybox()
        {
            selectedSkybox = (selectedSkybox + 1) % Skyboxes.Length;
            ApplySkybox();
            PlayerPrefs.SetInt(SkyboxPreference, selectedSkybox);
            PlayerPrefs.Save();
            return SelectedSkyboxName;
        }

        public string SelectSkybox(string requested)
        {
            if (string.IsNullOrWhiteSpace(requested)) return SelectedSkyboxName;
            var key = NormalizeName(requested);
            for (var index = 0; index < Skyboxes.Length; index++)
            {
                if (NormalizeName(Skyboxes[index].Name) != key
                    && NormalizeName(Skyboxes[index].Resource) != key) continue;
                selectedSkybox = index;
                ApplySkybox();
                return SelectedSkyboxName;
            }
            throw new ArgumentException($"Unknown Quest skybox '{requested}'");
        }

        async Task LoadEnvironment()
        {
            try
            {
                var stageBytes = await ReadAsset("outdoor_music_stage_venue.glb");
                var stage = await Task.Run(() => StartupMeshParser.ParseGlb(stageBytes));
                UploadScene(stage, environmentRoot);
                environmentRoot.gameObject.SetActive(true);
                Debug.Log($"Quest startup venue loaded ({stage.Meshes.Count} mesh parts)");
                stageBytes = null;
                stage = null;
                await Task.Yield();
                GC.Collect();
            }
            catch (Exception error)
            {
                Debug.LogError($"Required Quest startup venue could not be loaded: {error}");
                throw;
            }
        }

        async Task LoadPreviews(Task environmentReady, bool gtavi)
        {
            try
            {
                await environmentReady;
            }
            catch
            {
                return; // StartRun reports the required-environment failure.
            }

            // Each GTAVI performer and its offstage copy use the same padded atlas.
            var textures = new Dictionary<string, Texture2D>(StringComparer.Ordinal);
            foreach (var asset in gtavi ? GtaviPreviews : PreviewAssets)
            {
                try
                {
                    var meshBytes = await ReadAsset(asset.mesh);
                    var parsed = await Task.Run(() => asset.mesh.EndsWith(".ply", StringComparison.OrdinalIgnoreCase)
                        ? StartupMeshParser.ParsePly(meshBytes, asset.logicalName)
                        : StartupMeshParser.ParseObj(meshBytes, asset.logicalName));
                    if (asset.texture != null)
                    {
                        if (!textures.TryGetValue(asset.texture, out var texture))
                        {
                            texture = LoadTexture(await ReadAsset(asset.texture), gtavi ? 1440 : 1024);
                            if (gtavi) texture.wrapMode = TextureWrapMode.Clamp;
                            textures.Add(asset.texture, texture);
                        }
                        parsed.Materials[0].Texture = texture;
                    }
                    var key = (gtavi ? "gtavi:" : "") + NormalizeName(asset.logicalName);
                    if (TryCalculateBounds(parsed, out var bounds))
                        previewBounds[key] = bounds;
                    var root = UploadScene(parsed, previewRoot);
                    root.name = $"Preview {asset.logicalName}";
                    previews[key] = root;
                    if (hiddenPreviews.Contains(key)) root.SetActive(false);
                    Debug.Log($"Quest startup preview loaded: {asset.logicalName}");
                    meshBytes = null;
                    parsed = null;
                    await Task.Yield();
                }
                catch (Exception error)
                {
                    Debug.LogWarning(
                        $"Quest startup preview {asset.logicalName} could not be loaded: {error}");
                }
            }
        }

        void ConfigureSkybox(Camera xrCamera)
        {
            var shader = Resources.Load<Shader>("Vs4dQuestPanoramicSkybox");
            if (shader == null)
            {
                Debug.LogWarning("Quest panoramic skybox shader is missing; using the camera background color");
                return;
            }
            selectedSkybox = Mathf.Clamp(PlayerPrefs.GetInt(SkyboxPreference, 0), 0, Skyboxes.Length - 1);
            skyboxMaterial = new Material(shader) { name = "Quest Selectable HDR Skybox" };
            RenderSettings.skybox = skyboxMaterial;
            RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Trilight;
            ApplySkybox();
            xrCamera.clearFlags = CameraClearFlags.Skybox;
        }

        void ApplySkybox()
        {
            if (skyboxMaterial == null) return;
            var option = Skyboxes[selectedSkybox];
            var panorama = Resources.Load<Texture2D>(option.Resource);
            if (panorama == null)
            {
                Debug.LogError($"Quest skybox resource is missing: {option.Resource}");
                return;
            }
            panorama.wrapModeU = TextureWrapMode.Repeat;
            panorama.wrapModeV = TextureWrapMode.Clamp;
            var previous = skyboxMaterial.mainTexture;
            skyboxMaterial.mainTexture = panorama;
            skyboxMaterial.SetFloat("_Exposure", option.Exposure);
            RenderSettings.ambientSkyColor = option.AmbientSky;
            RenderSettings.ambientEquatorColor = option.AmbientEquator;
            RenderSettings.ambientGroundColor = option.AmbientGround;
            RenderSettings.fog = false;
            if (groundMaterial != null)
            {
                groundMaterial.SetColor("_AmbientColor", option.GroundAmbient);
                groundMaterial.SetColor("_LightColor", option.GroundLight);
                groundMaterial.SetVector("_LightDirection", option.LightDirection.normalized);
                groundMaterial.SetTexture("_SkyboxTex", panorama);
                groundMaterial.SetFloat("_SkyboxExposure", option.Exposure);
            }
            if (previous != null && previous != panorama) Resources.UnloadAsset(previous);
            DynamicGI.UpdateEnvironment();
            Debug.Log($"Quest skybox selected: {option.Name}");
        }

        void CreateGrassGround()
        {
            var shader = Resources.Load<Shader>("Vs4dQuestGround");
            if (shader == null)
            {
                Debug.LogWarning("Quest ground shader is missing; the startup ground was not created");
                return;
            }
            var textures = new Texture2D[RequiredGroundResources.Length];
            for (var i = 0; i < textures.Length; i++)
            {
                textures[i] = Resources.Load<Texture2D>(RequiredGroundResources[i]);
                if (textures[i] == null)
                {
                    Debug.LogWarning($"Quest ground texture is missing: {RequiredGroundResources[i]}");
                    return;
                }
                textures[i].wrapMode = TextureWrapMode.Repeat;
            }
            groundMaterial = new Material(shader) { name = "Dense Concert Lawn with Worn Stage Ground" };
            groundMaterial.SetTexture("_DenseColor", textures[0]);
            groundMaterial.SetTexture("_DenseNormal", textures[1]);
            groundMaterial.SetTexture("_DenseRoughness", textures[2]);
            groundMaterial.SetTexture("_DenseHeight", textures[3]);
            groundMaterial.SetTexture("_DenseAO", textures[4]);
            groundMaterial.SetTexture("_WornColor", textures[5]);
            groundMaterial.SetTexture("_WornNormal", textures[6]);
            groundMaterial.SetTexture("_WornRoughness", textures[7]);
            groundMaterial.SetTexture("_WornHeight", textures[8]);
            var ground = new GameObject("Grass Ground");
            ground.transform.SetParent(environmentRoot, false);
            ground.transform.localPosition = new Vector3(0, -0.015f, 0);
            var mesh = new Mesh { name = "4km Horizon Ground" };
            mesh.vertices = new[]
            {
                new Vector3(-2000, 0, -2000), new Vector3(2000, 0, -2000),
                new Vector3(-2000, 0, 2000), new Vector3(2000, 0, 2000),
            };
            mesh.uv = new[] { new Vector2(0, 0), new Vector2(1, 0), new Vector2(0, 1), new Vector2(1, 1) };
            mesh.normals = new[] { Vector3.up, Vector3.up, Vector3.up, Vector3.up };
            mesh.triangles = new[] { 0, 2, 1, 1, 2, 3 };
            ground.AddComponent<MeshFilter>().sharedMesh = mesh;
            ground.AddComponent<MeshRenderer>().sharedMaterial = groundMaterial;
            var groundCollider = ground.AddComponent<BoxCollider>();
            groundCollider.center = Vector3.zero;
            groundCollider.size = new Vector3(4000, 0.03f, 4000);
        }

        sealed class SkyboxOption
        {
            public readonly string Name;
            public readonly string Resource;
            public readonly Color AmbientSky;
            public readonly Color AmbientEquator;
            public readonly Color AmbientGround;
            public readonly Color GroundAmbient;
            public readonly Color GroundLight;
            public readonly Vector3 LightDirection;
            public readonly float Exposure;

            public SkyboxOption(string name, string resource, Color ambientSky, Color ambientEquator,
                Color ambientGround, Color groundAmbient, Color groundLight, Vector3 lightDirection,
                float exposure = 1f)
            {
                Name = name;
                Resource = resource;
                AmbientSky = ambientSky;
                AmbientEquator = ambientEquator;
                AmbientGround = ambientGround;
                GroundAmbient = groundAmbient;
                GroundLight = groundLight;
                LightDirection = lightDirection;
                Exposure = exposure;
            }
        }

        GameObject UploadScene(StartupSceneData scene, Transform parent)
        {
            var root = new GameObject(scene.Name);
            root.transform.SetParent(parent, false);
            var materials = new Material[Math.Max(1, scene.Materials.Count)];
            for (var i = 0; i < materials.Length; i++)
            {
                var source = i < scene.Materials.Count ? scene.Materials[i] : new StartupMaterial();
                if (source.Texture == null && source.TextureBytes != null)
                    source.Texture = LoadTexture(source.TextureBytes, 1024);
                var usesVertexColors = false;
                foreach (var mesh in scene.Meshes)
                    if (mesh.MaterialIndex == i && mesh.Colors != null) { usesVertexColors = true; break; }
                materials[i] = CreateMaterial(source, usesVertexColors);
            }

            foreach (var source in scene.Meshes)
            {
                var child = new GameObject(source.Name);
                child.transform.SetParent(root.transform, false);
                var mesh = new Mesh { name = source.Name, indexFormat = IndexFormat.UInt32 };
                mesh.vertices = source.Vertices;
                if (source.Normals != null) mesh.normals = source.Normals;
                if (source.Uvs != null) mesh.uv = source.Uvs;
                if (source.Colors != null) mesh.colors32 = source.Colors;
                mesh.SetIndices(source.Indices, MeshTopology.Triangles, 0, true);
                child.AddComponent<MeshFilter>().sharedMesh = mesh;
                var renderer = child.AddComponent<MeshRenderer>();
                var materialIndex = Mathf.Clamp(source.MaterialIndex, 0, materials.Length - 1);
                renderer.sharedMaterial = materials[materialIndex];

                if (parent == environmentRoot && IsWalkableVenuePart(source.Name))
                {
                    // Exact static collision lets the CharacterController walk
                    // the deck, scene_layout riser, and the authored access
                    // stairs. These three parts are small enough for Quest's
                    // static non-convex collision cooking.
                    child.AddComponent<MeshCollider>().sharedMesh = mesh;
                }
                else if (parent == previewRoot)
                {
                    AddObjectBounds(child, mesh.bounds);
                }
                mesh.UploadMeshData(true);
            }
            return root;
        }

        public static bool IsWalkableVenuePart(string name) =>
            name != null && (name.StartsWith("Stage", StringComparison.OrdinalIgnoreCase)
                             || name.StartsWith("Stairs", StringComparison.OrdinalIgnoreCase));

        public static void AddObjectBounds(GameObject target, Bounds bounds)
        {
            var collider = target.AddComponent<BoxCollider>();
            collider.center = bounds.center;
            collider.size = PaddedObjectBounds(bounds.size);
        }

        public static Vector3 PaddedObjectBounds(Vector3 size) => new(
            Mathf.Max(0.2f, size.x + 0.12f),
            Mathf.Max(0.2f, size.y + 0.04f),
            Mathf.Max(0.2f, size.z + 0.12f));

        public static bool TryCalculateBounds(StartupSceneData scene, out Bounds bounds)
        {
            bounds = default;
            var initialized = false;
            if (scene == null) return false;
            foreach (var mesh in scene.Meshes)
            foreach (var vertex in mesh.Vertices ?? Array.Empty<Vector3>())
            {
                if (!initialized)
                {
                    bounds = new Bounds(vertex, Vector3.zero);
                    initialized = true;
                }
                else bounds.Encapsulate(vertex);
            }
            return initialized;
        }

        Material CreateMaterial(StartupMaterial source, bool vertexColors)
        {
            var material = new Material(meshShader) { name = source.Name ?? "Startup Material" };
            material.mainTexture = source.Texture != null ? source.Texture : Texture2D.whiteTexture;
            material.color = source.Color;
            material.SetFloat("_UseVertexColor", vertexColors ? 1f : 0f);
            material.SetFloat("_Cull", source.DoubleSided ? (float)CullMode.Off : (float)CullMode.Back);
            return material;
        }

        static Texture2D LoadTexture(byte[] bytes, int maxSize)
        {
            var texture = new Texture2D(2, 2, TextureFormat.RGBA32, true);
            if (!texture.LoadImage(bytes, false)) throw new InvalidDataException("Unity rejected an image asset");
            texture.wrapMode = TextureWrapMode.Repeat;
            texture.filterMode = FilterMode.Bilinear;
            if (texture.width <= maxSize && texture.height <= maxSize)
            {
                texture.Apply(true, true);
                return texture;
            }

            var ratio = Math.Min((float)maxSize / texture.width, (float)maxSize / texture.height);
            var width = Math.Max(1, Mathf.RoundToInt(texture.width * ratio));
            var height = Math.Max(1, Mathf.RoundToInt(texture.height * ratio));
            var temporary = RenderTexture.GetTemporary(width, height, 0, RenderTextureFormat.ARGB32,
                RenderTextureReadWrite.sRGB);
            var previous = RenderTexture.active;
            Graphics.Blit(texture, temporary);
            RenderTexture.active = temporary;
            var resized = new Texture2D(width, height, TextureFormat.RGBA32, true);
            resized.ReadPixels(new Rect(0, 0, width, height), 0, 0);
            resized.Apply(true, true);
            RenderTexture.active = previous;
            RenderTexture.ReleaseTemporary(temporary);
            Destroy(texture);
            resized.wrapMode = TextureWrapMode.Repeat;
            resized.filterMode = FilterMode.Bilinear;
            return resized;
        }

        static string NormalizeName(string value)
        {
            var builder = new StringBuilder();
            foreach (var c in value ?? "") if (char.IsLetterOrDigit(c)) builder.Append(char.ToLowerInvariant(c));
            return builder.ToString();
        }

        static async Task<byte[]> ReadAsset(string filename)
        {
            var path = AssetPath(filename);
            if (!path.Contains("://")) return await File.ReadAllBytesAsync(path);
            using var request = UnityWebRequest.Get(path);
            var operation = request.SendWebRequest();
            while (!operation.isDone) await Task.Yield();
            if (request.result != UnityWebRequest.Result.Success)
                throw new IOException($"Could not read {filename}: {request.error}");
            return request.downloadHandler.data;
        }

        static string AssetPath(string filename)
        {
#if UNITY_EDITOR
            var source = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "meshes", filename));
            if (File.Exists(source)) return source;
#endif
            return Path.Combine(Application.streamingAssetsPath, StreamingFolder, filename);
        }
    }

    public sealed class StartupSceneData
    {
        public string Name;
        public readonly List<StartupMeshData> Meshes = new();
        public readonly List<StartupMaterial> Materials = new();
    }

    public sealed class StartupMeshData
    {
        public string Name;
        public Vector3[] Vertices;
        public Vector3[] Normals;
        public Vector2[] Uvs;
        public Color32[] Colors;
        public int[] Indices;
        public int MaterialIndex;
    }

    public sealed class StartupMaterial
    {
        public string Name;
        public Color Color = Color.white;
        public bool DoubleSided;
        public byte[] TextureBytes;
        public Texture2D Texture;
    }

    public static class StartupMeshParser
    {
        readonly struct VertexKey : IEquatable<VertexKey>
        {
            readonly int position;
            readonly int uv;
            public VertexKey(int position, int uv) { this.position = position; this.uv = uv; }
            public bool Equals(VertexKey other) => position == other.position && uv == other.uv;
            public override bool Equals(object obj) => obj is VertexKey other && Equals(other);
            public override int GetHashCode() => (position * 397) ^ uv;
        }

        public static StartupSceneData ParseObj(byte[] bytes, string name)
        {
            var positions = new List<Vector3>();
            var textureCoordinates = new List<Vector2>();
            var vertices = new List<Vector3>();
            var uvs = new List<Vector2>();
            var indices = new List<int>();
            var lookup = new Dictionary<VertexKey, int>();
            using var reader = new StringReader(Encoding.UTF8.GetString(bytes));
            string line;
            while ((line = reader.ReadLine()) != null)
            {
                if (line.StartsWith("v ", StringComparison.Ordinal))
                {
                    var p = Split(line);
                    positions.Add(new Vector3(Float(p[1]), Float(p[2]), -Float(p[3])));
                }
                else if (line.StartsWith("vt ", StringComparison.Ordinal))
                {
                    var p = Split(line);
                    textureCoordinates.Add(new Vector2(Float(p[1]), Float(p[2])));
                }
                else if (line.StartsWith("f ", StringComparison.Ordinal))
                {
                    var p = Split(line);
                    if (p.Length < 4) continue;
                    var first = ObjVertex(p[1], positions, textureCoordinates, vertices, uvs, lookup);
                    for (var i = 2; i + 1 < p.Length; i++)
                    {
                        var second = ObjVertex(p[i], positions, textureCoordinates, vertices, uvs, lookup);
                        var third = ObjVertex(p[i + 1], positions, textureCoordinates, vertices, uvs, lookup);
                        indices.Add(first); indices.Add(third); indices.Add(second);
                    }
                }
            }
            var mesh = new StartupMeshData
            {
                Name = name,
                Vertices = vertices.ToArray(),
                Uvs = uvs.Count == vertices.Count ? uvs.ToArray() : null,
                Indices = indices.ToArray(),
                MaterialIndex = 0,
            };
            var scene = new StartupSceneData { Name = name };
            scene.Meshes.Add(mesh);
            scene.Materials.Add(new StartupMaterial { Name = $"{name} material" });
            return scene;
        }

        public static StartupSceneData ParsePly(byte[] bytes, string name)
        {
            var headerEnd = Find(bytes, Encoding.ASCII.GetBytes("end_header"));
            if (headerEnd < 0) throw new InvalidDataException($"{name}: missing PLY header terminator");
            var dataStart = headerEnd + "end_header".Length;
            while (dataStart < bytes.Length && (bytes[dataStart] == '\r' || bytes[dataStart] == '\n')) dataStart++;
            var header = Encoding.ASCII.GetString(bytes, 0, dataStart);
            if (!header.Contains("format binary_little_endian 1.0"))
                throw new InvalidDataException($"{name}: only binary little-endian PLY is supported");
            var vertexCount = ElementCount(header, "vertex");
            var faceCount = ElementCount(header, "face");
            var vertices = new Vector3[vertexCount];
            var colors = new Color32[vertexCount];
            using var stream = new MemoryStream(bytes, dataStart, bytes.Length - dataStart, false);
            using var reader = new BinaryReader(stream);
            for (var i = 0; i < vertexCount; i++)
            {
                vertices[i] = new Vector3((float)reader.ReadDouble(), (float)reader.ReadDouble(),
                    -(float)reader.ReadDouble());
                colors[i] = new Color32(reader.ReadByte(), reader.ReadByte(), reader.ReadByte(), reader.ReadByte());
            }
            var indices = new List<int>(faceCount * 3);
            for (var face = 0; face < faceCount; face++)
            {
                var count = reader.ReadByte();
                if (count < 3)
                {
                    for (var i = 0; i < count; i++) reader.ReadInt32();
                    continue;
                }
                var first = reader.ReadInt32();
                var previous = reader.ReadInt32();
                for (var i = 2; i < count; i++)
                {
                    var current = reader.ReadInt32();
                    indices.Add(first); indices.Add(current); indices.Add(previous);
                    previous = current;
                }
            }
            var mesh = new StartupMeshData
            {
                Name = name, Vertices = vertices, Colors = colors,
                Indices = indices.ToArray(), MaterialIndex = 0,
            };
            var scene = new StartupSceneData { Name = name };
            scene.Meshes.Add(mesh);
            scene.Materials.Add(new StartupMaterial { Name = $"{name} vertex colors" });
            return scene;
        }

        public static StartupSceneData ParseGlb(byte[] bytes)
        {
            if (bytes.Length < 28 || ReadUInt(bytes, 0) != 0x46546c67 || ReadUInt(bytes, 4) != 2)
                throw new InvalidDataException("The startup venue is not a glTF 2.0 GLB");
            var jsonLength = checked((int)ReadUInt(bytes, 12));
            if (ReadUInt(bytes, 16) != 0x4e4f534a) throw new InvalidDataException("GLB JSON chunk is missing");
            var json = Encoding.UTF8.GetString(bytes, 20, jsonLength).TrimEnd('\0', ' ', '\r', '\n', '\t');
            var document = JObject.Parse(json);
            var binHeader = 20 + jsonLength;
            var binLength = checked((int)ReadUInt(bytes, binHeader));
            if (ReadUInt(bytes, binHeader + 4) != 0x004e4942) throw new InvalidDataException("GLB BIN chunk is missing");
            var binStart = binHeader + 8;
            if (binStart + binLength > bytes.Length) throw new InvalidDataException("GLB BIN chunk is truncated");

            var result = new StartupSceneData { Name = "Outdoor Music Stage Venue" };
            var materials = (JArray)document["materials"] ?? new JArray();
            foreach (var token in materials)
            {
                var pbr = token["pbrMetallicRoughness"];
                var material = new StartupMaterial { Name = token.Value<string>("name") ?? "GLB material" };
                material.DoubleSided = token.Value<bool?>("doubleSided") ?? false;
                if (pbr?["baseColorFactor"] is JArray factor)
                    material.Color = new Color(factor[0].Value<float>(), factor[1].Value<float>(),
                        factor[2].Value<float>(), factor[3].Value<float>());
                var textureIndex = pbr?["baseColorTexture"]?.Value<int?>("index");
                if (textureIndex.HasValue)
                    material.TextureBytes = ImageBytes(document, bytes, binStart, textureIndex.Value);
                result.Materials.Add(material);
            }
            if (result.Materials.Count == 0) result.Materials.Add(new StartupMaterial());

            var sceneIndex = document.Value<int?>("scene") ?? 0;
            var sceneNodes = (JArray)document["scenes"]?[sceneIndex]?["nodes"] ?? new JArray();
            foreach (var node in sceneNodes)
                TraverseNode(document, bytes, binStart, node.Value<int>(), Matrix4x4.identity, result);
            return result;
        }

        static void TraverseNode(JObject document, byte[] bytes, int binStart, int nodeIndex,
            Matrix4x4 parent, StartupSceneData result)
        {
            var node = document["nodes"]?[nodeIndex] ?? throw new InvalidDataException("GLB node index is invalid");
            var world = parent * NodeMatrix(node);
            var meshIndex = node.Value<int?>("mesh");
            if (meshIndex.HasValue)
            {
                var mesh = document["meshes"]?[meshIndex.Value]
                           ?? throw new InvalidDataException("GLB mesh index is invalid");
                var primitiveIndex = 0;
                foreach (var primitive in (JArray)mesh["primitives"])
                {
                    if ((primitive.Value<int?>("mode") ?? 4) != 4)
                        throw new InvalidDataException("The startup GLB contains a non-triangle primitive");
                    var attributes = primitive["attributes"];
                    var positions = ReadVec3(document, bytes, binStart, attributes.Value<int>("POSITION"));
                    var uvs = attributes["TEXCOORD_0"] != null
                        ? ReadVec2(document, bytes, binStart, attributes.Value<int>("TEXCOORD_0"), true) : null;
                    for (var i = 0; i < positions.Length; i++)
                    {
                        var p = world.MultiplyPoint3x4(positions[i]);
                        positions[i] = new Vector3(p.x, p.y, -p.z);
                    }
                    var indices = ReadIndices(document, bytes, binStart, primitive.Value<int>("indices"));
                    for (var i = 0; i + 2 < indices.Length; i += 3)
                        (indices[i + 1], indices[i + 2]) = (indices[i + 2], indices[i + 1]);
                    result.Meshes.Add(new StartupMeshData
                    {
                        Name = $"{node.Value<string>("name") ?? mesh.Value<string>("name") ?? "GLB mesh"} {primitiveIndex++}",
                        Vertices = positions, Uvs = uvs, Indices = indices,
                        MaterialIndex = primitive.Value<int?>("material") ?? 0,
                    });
                }
            }
            if (node["children"] is JArray children)
                foreach (var child in children) TraverseNode(document, bytes, binStart, child.Value<int>(), world, result);
        }

        static Matrix4x4 NodeMatrix(JToken node)
        {
            if (node["matrix"] is JArray values)
            {
                var matrix = Matrix4x4.identity;
                for (var column = 0; column < 4; column++)
                for (var row = 0; row < 4; row++) matrix[row, column] = values[column * 4 + row].Value<float>();
                return matrix;
            }
            var t = node["translation"] as JArray;
            var r = node["rotation"] as JArray;
            var s = node["scale"] as JArray;
            var translation = t == null ? Vector3.zero : new Vector3(t[0].Value<float>(), t[1].Value<float>(), t[2].Value<float>());
            var rotation = r == null ? Quaternion.identity : new Quaternion(r[0].Value<float>(), r[1].Value<float>(), r[2].Value<float>(), r[3].Value<float>());
            var scale = s == null ? Vector3.one : new Vector3(s[0].Value<float>(), s[1].Value<float>(), s[2].Value<float>());
            return Matrix4x4.TRS(translation, rotation, scale);
        }

        static Vector3[] ReadVec3(JObject document, byte[] bytes, int binStart, int accessorIndex)
        {
            var info = Accessor(document, accessorIndex, 3, 5126);
            var values = new Vector3[info.count];
            for (var i = 0; i < values.Length; i++)
            {
                var offset = binStart + info.offset + i * info.stride;
                values[i] = new Vector3(BitConverter.ToSingle(bytes, offset),
                    BitConverter.ToSingle(bytes, offset + 4), BitConverter.ToSingle(bytes, offset + 8));
            }
            return values;
        }

        static Vector2[] ReadVec2(JObject document, byte[] bytes, int binStart, int accessorIndex, bool flipY)
        {
            var info = Accessor(document, accessorIndex, 2, 5126);
            var values = new Vector2[info.count];
            for (var i = 0; i < values.Length; i++)
            {
                var offset = binStart + info.offset + i * info.stride;
                var y = BitConverter.ToSingle(bytes, offset + 4);
                values[i] = new Vector2(BitConverter.ToSingle(bytes, offset), flipY ? 1f - y : y);
            }
            return values;
        }

        static int[] ReadIndices(JObject document, byte[] bytes, int binStart, int accessorIndex)
        {
            var accessor = document["accessors"]?[accessorIndex]
                           ?? throw new InvalidDataException("GLB accessor index is invalid");
            var component = accessor.Value<int>("componentType");
            var size = component switch { 5121 => 1, 5123 => 2, 5125 => 4, _ => 0 };
            if (size == 0 || accessor.Value<string>("type") != "SCALAR")
                throw new InvalidDataException("GLB uses an unsupported index accessor");
            var info = Accessor(document, accessorIndex, 1, component);
            var values = new int[info.count];
            for (var i = 0; i < values.Length; i++)
            {
                var offset = binStart + info.offset + i * info.stride;
                values[i] = component switch
                {
                    5121 => bytes[offset],
                    5123 => bytes[offset] | bytes[offset + 1] << 8,
                    _ => checked((int)ReadUInt(bytes, offset)),
                };
            }
            return values;
        }

        static (int offset, int stride, int count) Accessor(JObject document, int index,
            int components, int requiredComponent)
        {
            var accessor = document["accessors"]?[index]
                           ?? throw new InvalidDataException("GLB accessor index is invalid");
            if (accessor.Value<int>("componentType") != requiredComponent)
                throw new InvalidDataException("GLB accessor has an unsupported component type");
            var view = document["bufferViews"]?[accessor.Value<int>("bufferView")]
                       ?? throw new InvalidDataException("GLB buffer view index is invalid");
            var componentBytes = requiredComponent switch { 5121 => 1, 5123 => 2, _ => 4 };
            var packed = components * componentBytes;
            return ((view.Value<int?>("byteOffset") ?? 0) + (accessor.Value<int?>("byteOffset") ?? 0),
                view.Value<int?>("byteStride") ?? packed, accessor.Value<int>("count"));
        }

        static byte[] ImageBytes(JObject document, byte[] bytes, int binStart, int textureIndex)
        {
            var texture = document["textures"]?[textureIndex]
                          ?? throw new InvalidDataException("GLB texture index is invalid");
            var image = document["images"]?[texture.Value<int>("source")]
                        ?? throw new InvalidDataException("GLB image index is invalid");
            var view = document["bufferViews"]?[image.Value<int>("bufferView")]
                       ?? throw new InvalidDataException("GLB image buffer view is invalid");
            var length = view.Value<int>("byteLength");
            var result = new byte[length];
            Buffer.BlockCopy(bytes, binStart + (view.Value<int?>("byteOffset") ?? 0), result, 0, length);
            return result;
        }

        static int ObjVertex(string token, List<Vector3> positions, List<Vector2> sourceUvs,
            List<Vector3> vertices, List<Vector2> uvs, Dictionary<VertexKey, int> lookup)
        {
            var fields = token.Split('/');
            var position = ResolveIndex(int.Parse(fields[0], CultureInfo.InvariantCulture), positions.Count);
            var uv = fields.Length > 1 && fields[1].Length > 0
                ? ResolveIndex(int.Parse(fields[1], CultureInfo.InvariantCulture), sourceUvs.Count) : -1;
            var key = new VertexKey(position, uv);
            if (lookup.TryGetValue(key, out var existing)) return existing;
            var index = vertices.Count;
            vertices.Add(positions[position]);
            uvs.Add(uv >= 0 ? sourceUvs[uv] : Vector2.zero);
            lookup[key] = index;
            return index;
        }

        static int ResolveIndex(int index, int count) => index > 0 ? index - 1 : count + index;
        static float Float(string value) => float.Parse(value, NumberStyles.Float, CultureInfo.InvariantCulture);
        static string[] Split(string line) => line.Split((char[])null, StringSplitOptions.RemoveEmptyEntries);

        static int ElementCount(string header, string element)
        {
            foreach (var line in header.Split('\n'))
            {
                var fields = line.Trim().Split(' ');
                if (fields.Length == 3 && fields[0] == "element" && fields[1] == element)
                    return int.Parse(fields[2], CultureInfo.InvariantCulture);
            }
            throw new InvalidDataException($"PLY header has no {element} element");
        }

        static int Find(byte[] source, byte[] target)
        {
            for (var i = 0; i <= source.Length - target.Length; i++)
            {
                var match = true;
                for (var j = 0; j < target.Length; j++)
                    if (source[i + j] != target[j]) { match = false; break; }
                if (match) return i;
            }
            return -1;
        }

        static uint ReadUInt(byte[] bytes, int offset) =>
            (uint)(bytes[offset] | bytes[offset + 1] << 8 | bytes[offset + 2] << 16 | bytes[offset + 3] << 24);
    }
}
