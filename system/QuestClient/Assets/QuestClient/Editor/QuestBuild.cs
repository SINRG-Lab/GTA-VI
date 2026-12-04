#if UNITY_EDITOR
using System;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEditor.XR.Management;
using UnityEditor.XR.Management.Metadata;
using UnityEditor.XR.OpenXR.Features;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.XR.Management;

namespace Vs4d.Quest.Editor
{
    public static class QuestBuild
    {
        const string Scene = "Assets/Scenes/QuestClient.unity";
        const string QuestPackage = "com.vstream.questclient";
        // A separate package so a phone build cannot overwrite the headset's
        // app-scoped data. The decoded-geometry cache lives in shared storage
        // (geometryCacheRoot), so the flat-screen build still reads whatever a
        // Quest already decoded.
        const string FlatscreenPackage = "com.vstream.flatclient";
        const string ManifestAsset = "Assets/Plugins/Android/AndroidManifest.xml";

        [MenuItem("VS4D/Sync Startup Environment Assets")]
        public static void SyncStartupEnvironmentAssets()
        {
            var sourceRoot = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "meshes"));
            var destinationRoot = Path.Combine(Application.dataPath, "StreamingAssets",
                StartupEnvironment.StreamingFolder);
            if (!Directory.Exists(sourceRoot))
                throw new DirectoryNotFoundException(
                    $"Startup mesh source directory is missing: {sourceRoot}");
            Directory.CreateDirectory(destinationRoot);
            var required = StartupEnvironment.RequiredAssetFiles.ToHashSet(
                StringComparer.OrdinalIgnoreCase);
            // StreamingAssets is generated from meshes/. Remove model files
            // that disappeared or were replaced there (for example the old
            // UMA PLY previews) so an incremental Unity project does not keep
            // stale startup content in the APK.
            foreach (var staged in Directory.EnumerateFiles(destinationRoot))
            {
                var extension = Path.GetExtension(staged);
                if ((extension.Equals(".obj", StringComparison.OrdinalIgnoreCase)
                     || extension.Equals(".png", StringComparison.OrdinalIgnoreCase)
                     || extension.Equals(".ply", StringComparison.OrdinalIgnoreCase)
                     || extension.Equals(".glb", StringComparison.OrdinalIgnoreCase))
                    && !required.Contains(Path.GetFileName(staged)))
                {
                    File.Delete(staged);
                    var stagedMeta = staged + ".meta";
                    if (File.Exists(stagedMeta)) File.Delete(stagedMeta);
                }
            }
            foreach (var filename in StartupEnvironment.RequiredAssetFiles)
            {
                var source = Path.Combine(sourceRoot, filename);
                if (!File.Exists(source))
                    throw new FileNotFoundException($"Required startup environment asset is missing: {source}");
                var destination = Path.Combine(destinationRoot, filename);
                var sourceInfo = new FileInfo(source);
                var destinationInfo = new FileInfo(destination);
                if (!destinationInfo.Exists || destinationInfo.Length != sourceInfo.Length
                    || destinationInfo.LastWriteTimeUtc < sourceInfo.LastWriteTimeUtc)
                    File.Copy(source, destination, true);
            }
            AssetDatabase.Refresh();
            Debug.Log($"Synced {StartupEnvironment.RequiredAssetFiles.Length} startup environment assets "
                      + $"to {destinationRoot}");
        }

        [MenuItem("VS4D/Configure Quest Project")]
        public static void Configure()
        {
            ConfigureShared("4D Video Streaming Quest", QuestPackage,
                "AndroidManifest.quest.xml");
            ConfigureQuestXr();
            AssetDatabase.SaveAssets();
            Debug.Log("Quest project configured for OpenXR, Oculus Touch, Vulkan, IL2CPP, and ARM64.");
        }

        /// <summary>
        /// Configures the same Android player for a phone or tablet: identical
        /// media pipeline, no headset. The client picks the touch controls up at
        /// run time from <c>displayMode</c>; this only has to stop the build
        /// shipping an XR runtime the device does not have.
        /// </summary>
        [MenuItem("VS4D/Configure Flatscreen Project")]
        public static void ConfigureFlatscreen()
        {
            ConfigureShared("4D Video Streaming", FlatscreenPackage,
                "AndroidManifest.flatscreen.xml");
            RemoveQuestXr();
            AssetDatabase.SaveAssets();
            Debug.Log("Flat-screen Android project configured: no XR loader, Vulkan, IL2CPP, ARM64.");
        }

        /// <summary>
        /// Installs the manifest for one display target. Unity merges exactly
        /// one Assets/Plugins/Android/AndroidManifest.xml, but a headset and a
        /// phone cannot share it: the Quest build declares
        /// android.hardware.vr.headtracking as required and launches through
        /// the Oculus VR category, and a phone satisfies neither, so shipping
        /// that manifest on a phone build hides the app from every device that
        /// filters on it. Both sources live under Manifests~ and the active one
        /// is copied in by whichever configure command runs, the same way the
        /// XR loader is assigned or stripped.
        /// </summary>
        static void InstallAndroidManifest(string sourceName)
        {
            var source = Path.GetFullPath(Path.Combine(Application.dataPath, "..",
                "Manifests~", sourceName));
            if (!File.Exists(source))
                throw new FileNotFoundException(
                    $"Android manifest source is missing: {source}");
            var destination = Path.Combine(Application.dataPath, "Plugins", "Android",
                "AndroidManifest.xml");
            Directory.CreateDirectory(Path.GetDirectoryName(destination));
            File.Copy(source, destination, true);
            AssetDatabase.ImportAsset(ManifestAsset,
                ImportAssetOptions.ForceUpdate | ImportAssetOptions.ForceSynchronousImport);
            Debug.Log($"Installed Android manifest from Manifests~/{sourceName}");
        }

        static void ConfigureShared(string productName, string packageId, string manifest)
        {
            EnsureTextMeshProEssentials();
            ConfigureQuestionnaireTextures();
            SyncStartupEnvironmentAssets();
            InstallAndroidManifest(manifest);
            PlayerSettings.companyName = "VS4D Research";
            PlayerSettings.productName = productName;
            ConfigureInputSystem();
            PlayerSettings.SetApplicationIdentifier(NamedBuildTarget.Android, packageId);
            PlayerSettings.SetScriptingBackend(NamedBuildTarget.Android, ScriptingImplementation.IL2CPP);
            PlayerSettings.Android.targetArchitectures = AndroidArchitecture.ARM64;
            PlayerSettings.Android.applicationEntry = AndroidApplicationEntry.Activity;
            PlayerSettings.Android.minSdkVersion = AndroidSdkVersions.AndroidApiLevel32;
            PlayerSettings.Android.targetSdkVersion = AndroidSdkVersions.AndroidApiLevel35;
            PlayerSettings.Android.forceInternetPermission = true;
            PlayerSettings.insecureHttpOption = InsecureHttpOption.AlwaysAllowed;
            PlayerSettings.SetUseDefaultGraphicsAPIs(BuildTarget.Android, false);
            PlayerSettings.SetGraphicsAPIs(BuildTarget.Android, new[] { GraphicsDeviceType.Vulkan });
            PlayerSettings.colorSpace = ColorSpace.Linear;
            PlayerSettings.defaultInterfaceOrientation = UIOrientation.LandscapeLeft;
            PlayerSettings.virtualRealitySplashScreen = null;
            EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(Scene, true) };
        }

        static void ConfigureQuestXr()
        {
            var general = XRGeneralSettingsPerBuildTarget.XRGeneralSettingsForBuildTarget(BuildTargetGroup.Android);
            if (general == null || general.AssignedSettings == null)
                throw new InvalidOperationException(
                    "Open Edit > Project Settings > XR Plug-in Management once, select Android, then rerun this command.");
            XRPackageMetadataStore.AssignLoader(general.AssignedSettings,
                "UnityEngine.XR.OpenXR.OpenXRLoader", BuildTargetGroup.Android);

            // RefreshFeatures creates the per-platform feature assets before we
            // look them up. Quest 3 can expose either the standard Oculus Touch
            // profile or the newer Meta Touch Plus extension, so include both.
            FeatureHelpers.RefreshFeatures(BuildTargetGroup.Android);
            if (!EnableMetaQuestSupport())
                throw new InvalidOperationException(
                    "The Android OpenXR Meta Quest Support feature was not found after refreshing features.");
            var oculusTouch = EnableOpenXrFeature(
                "com.unity.openxr.feature.input.oculustouch", "Oculus Touch Controller Profile");
            var questTouchPlus = EnableOpenXrFeature(
                "com.unity.openxr.feature.input.metaquestplus", "Meta Quest Touch Plus Controller Profile");
            if (!oculusTouch && !questTouchPlus)
                throw new InvalidOperationException(
                    "No Android OpenXR Quest controller profile was found after refreshing features.");
            general.InitManagerOnStart = true;
        }

        /// <summary>
        /// Strips the headset configuration from the Android target. Leaving it
        /// in ships OpenXR's Meta Quest manifest entries and makes the app try
        /// to initialize a runtime a phone does not have.
        ///
        /// Both configure commands write the same shared ProjectSettings, so
        /// building for the other display always means running its configure
        /// again - which every Build menu item below does for you.
        /// </summary>
        static void RemoveQuestXr()
        {
            var general = XRGeneralSettingsPerBuildTarget.XRGeneralSettingsForBuildTarget(
                BuildTargetGroup.Android);
            if (general == null || general.AssignedSettings == null)
            {
                Debug.Log("No Android XR settings asset exists; nothing to strip.");
                return;
            }
            XRPackageMetadataStore.RemoveLoader(general.AssignedSettings,
                "UnityEngine.XR.OpenXR.OpenXRLoader", BuildTargetGroup.Android);
            general.InitManagerOnStart = false;
            FeatureHelpers.RefreshFeatures(BuildTargetGroup.Android);
            foreach (var featureId in new[]
                     {
                         "com.unity.openxr.feature.metaquest",
                         "com.unity.openxr.feature.input.oculustouch",
                         "com.unity.openxr.feature.input.metaquestplus",
                     })
            {
                var feature = FeatureHelpers.GetFeatureWithIdForBuildTarget(
                    BuildTargetGroup.Android, featureId);
                if (feature == null || !feature.enabled) continue;
                feature.enabled = false;
                EditorUtility.SetDirty(feature);
                Debug.Log($"Disabled Android OpenXR feature for the flat-screen build: {featureId}");
            }
            EditorUtility.SetDirty(general.AssignedSettings);
            EditorUtility.SetDirty(general);
        }

        static void EnsureTextMeshProEssentials()
        {
            const string settings = "Assets/TextMesh Pro/Resources/TMP Settings.asset";
            const string font = "Assets/TextMesh Pro/Resources/Fonts & Materials/LiberationSans SDF.asset";
            if (File.Exists(settings) && File.Exists(font)) return;

            var package = UnityEditor.PackageManager.PackageInfo.FindForAssetPath(
                "Packages/com.unity.ugui");
            if (package == null)
                throw new InvalidOperationException(
                    "Could not resolve com.unity.ugui to import TextMesh Pro Essentials.");
            var essentials = Path.Combine(package.resolvedPath, "Package Resources",
                "TMP Essential Resources.unitypackage");
            if (!File.Exists(essentials))
                throw new FileNotFoundException(
                    "TextMesh Pro Essential Resources package is missing.", essentials);
            AssetDatabase.ImportPackage(essentials, false);
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            if (!File.Exists(settings) || !File.Exists(font))
                throw new InvalidOperationException(
                    "TextMesh Pro Essentials did not finish importing. Run Configure Quest Project again.");
            Debug.Log("Imported TextMesh Pro Essential Resources for the Quest questionnaire.");
        }

        static void ConfigureQuestionnaireTextures()
        {
            const string star = "Assets/Resources/QuestUi/RatingStar.png";
            if (!File.Exists(star))
                throw new FileNotFoundException(
                    "The questionnaire rating star texture is missing.", star);
            AssetDatabase.ImportAsset(star,
                ImportAssetOptions.ForceUpdate | ImportAssetOptions.ForceSynchronousImport);
        }

        static bool EnableMetaQuestSupport()
        {
            const string featureId = "com.unity.openxr.feature.metaquest";
            var feature = FeatureHelpers.GetFeatureWithIdForBuildTarget(
                BuildTargetGroup.Android, featureId);
            if (feature == null) return false;
            feature.enabled = true;
            var serialized = new SerializedObject(feature);
            var systemKeyboard = serialized.FindProperty("enableSystemKeyboard");
            if (systemKeyboard == null)
                throw new InvalidOperationException(
                    "The Meta Quest Support feature does not expose its system keyboard setting.");
            systemKeyboard.boolValue = true;
            serialized.ApplyModifiedPropertiesWithoutUndo();
            EditorUtility.SetDirty(feature);
            Debug.Log($"Enabled Android OpenXR feature: Meta Quest Support ({featureId}), system keyboard on");
            return true;
        }

        static bool EnableOpenXrFeature(string featureId, string displayName)
        {
            var feature = FeatureHelpers.GetFeatureWithIdForBuildTarget(
                BuildTargetGroup.Android, featureId);
            if (feature == null) return false;
            feature.enabled = true;
            EditorUtility.SetDirty(feature);
            Debug.Log($"Enabled Android OpenXR feature: {displayName} ({featureId})");
            return true;
        }

        static void ConfigureInputSystem()
        {
            var projectSettings = AssetDatabase.LoadAllAssetsAtPath(
                "ProjectSettings/ProjectSettings.asset").FirstOrDefault();
            if (projectSettings == null)
                throw new InvalidOperationException("Could not load ProjectSettings/ProjectSettings.asset");
            var serialized = new SerializedObject(projectSettings);
            var activeInputHandler = serialized.FindProperty("activeInputHandler");
            if (activeInputHandler == null)
                throw new InvalidOperationException("Unity did not expose the Active Input Handling setting");
            // 0 = legacy Input Manager, 1 = Input System package, 2 = both.
            activeInputHandler.intValue = 1;
            serialized.ApplyModifiedPropertiesWithoutUndo();
        }

        static string Hex(byte[] bytes) => BitConverter.ToString(bytes).Replace("-", "").ToLowerInvariant();

        static void CheckLivoDepthPlugin()
        {
            const string plugin = "Assets/Plugins/Android/libvs4d_livo_depth.so";
            const string stamp = "Native~/livo_depth.sha256";
            if (!File.Exists(plugin) || !File.Exists(stamp))
                throw new BuildFailedException("Missing the Git-supplied LiVo decoder or its checksum. Pull the complete Quest project.");
            using (var sha = SHA256.Create())
            using (var binary = File.OpenRead(plugin))
            {
                var source = File.ReadAllText("Native~/livo_depth.c").Replace("\r\n", "\n").Replace('\r', '\n');
                var sourceHash = Hex(sha.ComputeHash(Encoding.UTF8.GetBytes(source)));
                var binaryHash = Hex(sha.ComputeHash(binary));
                if (File.ReadAllText(stamp).Trim() != sourceHash + " " + binaryHash)
                    throw new BuildFailedException("LiVo decoder or native source differs from its build checksum. Restore the matching Git files or run Native~/build_android.sh.");
            }
        }

        [MenuItem("VS4D/Build Development APK")]
        public static void BuildDevelopment()
        {
            Configure();
            ValidateBuildResources();
            BuildApk("Builds/QuestClient.apk");
        }

        [MenuItem("VS4D/Build Flatscreen APK")]
        public static void BuildFlatscreenApk()
        {
            BuildFlatscreen(BuildOptions.None);
        }

        [MenuItem("VS4D/Build and Run Flatscreen APK")]
        public static void BuildAndRunFlatscreenApk()
        {
            BuildFlatscreen(BuildOptions.AutoRunPlayer);
        }

        static void BuildFlatscreen(BuildOptions options)
        {
            ConfigureFlatscreen();
            ValidateBuildResources();
            BuildApk("Builds/FlatscreenClient.apk", options);
        }

        static void CheckNativePlugin(string name)
        {
            var plugin = $"Assets/Plugins/Android/libvs4d_{name}.so";
            var source = $"Native~/{name}_unity.cpp";
            if (!File.Exists(plugin) || File.GetLastWriteTimeUtc(plugin) < File.GetLastWriteTimeUtc(source))
                throw new BuildFailedException($"Missing or outdated {plugin}. Run Native~/build_android.sh before building.");
        }

        static void ValidateBuildResources()
        {
            CheckLivoDepthPlugin();
            CheckNativePlugin("draco");
            CheckNativePlugin("video");
            if (Resources.Load<Shader>("Vs4dQuestUnlitTexture") == null)
                throw new BuildFailedException(
                    "Assets/Resources/Vs4dQuestUnlitTexture.shader is missing or failed to import");
            if (Resources.Load<Shader>("Vs4dQuestUiRay") == null)
                throw new BuildFailedException(
                    "Assets/Resources/Vs4dQuestUiRay.shader is missing or failed to import");
            if (Resources.Load<Texture2D>("QuestUi/RatingStar") == null)
                throw new BuildFailedException(
                    "Assets/Resources/QuestUi/RatingStar.png is missing or failed to import");
            if (Resources.Load<Shader>("Vs4dQuestPanoramicSkybox") == null
                || Resources.Load<Shader>("Vs4dQuestGround") == null)
                throw new BuildFailedException(
                    "The startup ground or panoramic skybox shader is missing or failed to import");
            if (Resources.Load<Shader>("Vs4dLivoViewBlend") == null)
                throw new BuildFailedException("LiVo view-blending shader is missing or failed to import");
            if (Resources.Load<Shader>("Vs4dBaselinePointSplats") == null)
                throw new BuildFailedException(
                    "Assets/Resources/Vs4dBaselinePointSplats.shader is missing or failed to import");
            if (Resources.Load<Shader>("Vs4dVegaGaussianSplats") == null
                || Resources.Load<ComputeShader>("Vs4dVegaDepthSort") == null
                || Resources.Load<ComputeShader>("Vs4dVegaNeuralColor") == null)
                throw new BuildFailedException(
                    "Vega neural renderer resources are missing or failed to import");
            foreach (var resource in StartupEnvironment.RequiredSkyboxResources
                         .Concat(StartupEnvironment.RequiredGroundResources))
                if (Resources.Load<Texture2D>(resource) == null)
                    throw new BuildFailedException(
                        $"Startup environment texture is missing or failed to import: {resource}");
        }

        static void BuildApk(string locationPathName, BuildOptions extraOptions = BuildOptions.None)
        {
            EditorUserBuildSettings.buildAppBundle = false;
            EditorUserBuildSettings.exportAsGoogleAndroidProject = false;
            Directory.CreateDirectory("Builds");
            var options = new BuildPlayerOptions
            {
                scenes = new[] { Scene },
                locationPathName = locationPathName,
                target = BuildTarget.Android,
                options = BuildOptions.Development | BuildOptions.ConnectWithProfiler | extraOptions,
            };
            var report = BuildPipeline.BuildPlayer(options);
            if (report.summary.result != BuildResult.Succeeded)
                throw new BuildFailedException(report.summary.result.ToString());
            Debug.Log($"Built {Path.GetFullPath(options.locationPathName)}");
        }
    }

    public sealed class StartupEnvironmentTextureImporter : AssetPostprocessor
    {
        void OnPreprocessTexture()
        {
            if (!assetPath.StartsWith("Assets/Resources/StartupEnvironment/",
                    StringComparison.OrdinalIgnoreCase)) return;
            var importer = (TextureImporter)assetImporter;
            var skybox = assetPath.IndexOf("/Skyboxes/", StringComparison.OrdinalIgnoreCase) >= 0;
            var normal = assetPath.IndexOf("_normal_gl", StringComparison.OrdinalIgnoreCase) >= 0;
            var color = assetPath.IndexOf("_color.", StringComparison.OrdinalIgnoreCase) >= 0;
            importer.textureType = normal ? TextureImporterType.NormalMap : TextureImporterType.Default;
            importer.textureShape = TextureImporterShape.Texture2D;
            importer.sRGBTexture = color;
            importer.mipmapEnabled = true;
            importer.wrapModeU = TextureWrapMode.Repeat;
            importer.wrapModeV = skybox ? TextureWrapMode.Clamp : TextureWrapMode.Repeat;
            importer.filterMode = FilterMode.Trilinear;
            importer.maxTextureSize = skybox ? 2048 : 1024;
            var android = importer.GetPlatformTextureSettings("Android");
            android.overridden = true;
            android.maxTextureSize = importer.maxTextureSize;
            android.format = skybox ? TextureImporterFormat.RGBAHalf
                : normal || color ? TextureImporterFormat.ASTC_6x6 : TextureImporterFormat.R8;
            android.textureCompression = normal || color
                ? TextureImporterCompression.CompressedHQ : TextureImporterCompression.Uncompressed;
            importer.SetPlatformTextureSettings(android);
        }
    }

    public sealed class QuestQuestionnaireTextureImporter : AssetPostprocessor
    {
        void OnPreprocessTexture()
        {
            if (!assetPath.Equals("Assets/Resources/QuestUi/RatingStar.png",
                    StringComparison.OrdinalIgnoreCase)) return;
            var importer = (TextureImporter)assetImporter;
            importer.textureType = TextureImporterType.Default;
            importer.textureShape = TextureImporterShape.Texture2D;
            importer.sRGBTexture = true;
            importer.alphaSource = TextureImporterAlphaSource.FromInput;
            importer.alphaIsTransparency = true;
            importer.mipmapEnabled = false;
            importer.filterMode = FilterMode.Bilinear;
            importer.wrapMode = TextureWrapMode.Clamp;
            importer.npotScale = TextureImporterNPOTScale.None;
            importer.maxTextureSize = 512;
            importer.textureCompression = TextureImporterCompression.Uncompressed;
            var android = importer.GetPlatformTextureSettings("Android");
            android.overridden = true;
            android.maxTextureSize = 512;
            android.format = TextureImporterFormat.RGBA32;
            android.textureCompression = TextureImporterCompression.Uncompressed;
            importer.SetPlatformTextureSettings(android);
        }
    }
}
#endif
