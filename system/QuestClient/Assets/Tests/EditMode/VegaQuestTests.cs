using System.IO;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.Rendering;

namespace Vs4d.Quest.Tests
{
    public sealed class VegaQuestTests
    {
        [Test]
        public void VegaIsAnExplicitPipelineButNotATcpPointBaseline()
        {
            var config = new QuestClientConfig { pipeline = "VEGA" };
            Assert.AreEqual("vega", config.NormalizedPipeline);
            Assert.IsTrue(config.IsVega);
            Assert.IsTrue(config.IsBaseline);
            Assert.IsFalse(config.IsTcpBaseline);
        }

        [Test]
        public void VegaCatalogCannotExceedTheOfflineFrameLimit()
        {
            var catalog = new VegaCatalog
            {
                format = "vs4d-vega-quest", version = 1, offlineOnly = true,
                fps = 30, frameCount = 31, evaluationFrameLimit = 30,
                recordWords = 5, scaleLogMin = -12, scaleLogMax = 2,
                objects = new[] { new VegaCatalogObject
                    { frames = new VegaCatalogFrame[31] } },
            };
            Assert.Throws<InvalidDataException>(() => VegaQuestPlayer.ValidateCatalog(catalog));
        }

        [Test]
        public void VegaSupportsSixtyFrameCatalogLimit()
        {
            Assert.AreEqual(60, VegaQuestPlayer.MaximumEvaluationFrames);
        }

        [TestCase(102, 2, 89)]  // Hold the last eligible frame from the old window.
        [TestCase(102, 3, 102)] // A late window starts on offset 12.
        [TestCase(104, 3, 104)] // A missed callback advances to offset 14.
        [TestCase(359, 1, 59)]  // An expired window cannot claim the current loop.
        [TestCase(359, 11, 359)]
        public void StreamingTargetsNewestEligibleSlot(long due, int active, long expected)
        {
            Assert.AreEqual(expected, VisualSourceWindow.LatestReadySlot(due, active, 30));
        }

        [Test]
        public void VegaCoordinatesDefaultToQuestSceneUnits()
        {
            Assert.AreEqual(1f, new VegaCatalog().streamToOpen3dScale);
        }

        [Test]
        public void VegaDrawsAfterTheSkybox()
        {
            var root = new GameObject("Vega test root");
            var cameraObject = new GameObject("Vega test camera");
            var rendererObject = new GameObject("Vega test renderer");
            var camera = cameraObject.AddComponent<Camera>();
            var renderer = rendererObject.AddComponent<VegaRenderer>();
            try
            {
                renderer.Initialize(root.transform, camera);
                Assert.AreEqual(0,
                    camera.GetCommandBuffers(CameraEvent.AfterForwardOpaque).Length);
                Assert.AreEqual(1,
                    camera.GetCommandBuffers(CameraEvent.AfterSkybox).Length);
            }
            finally
            {
                Object.DestroyImmediate(rendererObject);
                Object.DestroyImmediate(cameraObject);
                Object.DestroyImmediate(root);
            }
        }

        [Test]
        public void VegaDepthSortComputeShaderIsPackaged()
        {
            Assert.IsNotNull(Resources.Load<ComputeShader>("Vs4dVegaDepthSort"));
        }

        [Test]
        public void VegaNeuralColorComputeShaderIsPackaged()
        {
            Assert.IsNotNull(Resources.Load<ComputeShader>("Vs4dVegaNeuralColor"));
        }

        [Test]
        public void NeuralVegaCatalogIsAcceptedWithoutPortableRgbRecords()
        {
            var catalog = new VegaCatalog
            {
                format = "vs4d-vega-neural-quest", version = 2, offlineOnly = true,
                fps = 30, frameCount = 30, evaluationFrameLimit = 30,
                recordHalfValues = 12, positionEncoding = "bbox-relative-unorm16",
                objects = new[] { new VegaCatalogObject
                    { model = "UMA0/color_model.vnm",
                      frames = new VegaCatalogFrame[30] } },
            };
            Assert.DoesNotThrow(() => VegaQuestPlayer.ValidateCatalog(catalog));
        }

        [Test]
        public void CaptureSpacePlacementMapsPositionsAndEyeDirections()
        {
            float[] placement = { 0, 0, 1, 3, 0, 1, 0, 2, -1, 0, 0, 5, 0, 0, 0, 1 };
            var matrix = VegaQuestPlayer.PlacementMatrix(placement);
            // Capture (1,2,3) becomes stage (6,4,4); Unity mirrors both Z axes.
            Assert.AreEqual(new Vector3(6, 4, -4), matrix.MultiplyPoint3x4(new Vector3(1, 2, -3)));
            Assert.AreEqual(new Vector3(1, 2, -3), matrix.inverse.MultiplyPoint3x4(new Vector3(6, 4, -4)));
            Assert.AreEqual(Matrix4x4.identity, VegaQuestPlayer.PlacementMatrix(null));
        }

        [Test]
        public void NeuralVegaRejectsAbsoluteFp16PositionAssets()
        {
            var catalog = new VegaCatalog
            {
                format = "vs4d-vega-neural-quest", version = 1, offlineOnly = true,
                fps = 30, frameCount = 30, evaluationFrameLimit = 30,
                recordHalfValues = 12,
                objects = new[] { new VegaCatalogObject
                    { model = "UMA0/color_model.vnm",
                      frames = new VegaCatalogFrame[30] } },
            };
            Assert.Throws<InvalidDataException>(() => VegaQuestPlayer.ValidateCatalog(catalog));
        }
    }
}
