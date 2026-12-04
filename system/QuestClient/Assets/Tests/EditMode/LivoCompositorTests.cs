using System.Collections;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.TestTools;

namespace Vs4d.Quest.Tests
{
    public sealed class LivoCompositorTests
    {
        [UnityTest]
        public IEnumerator RepeatedFramePreservesVenueAndTracksTheEye()
        {
            yield return new EnterPlayMode();
            if (SystemInfo.graphicsDeviceType == GraphicsDeviceType.Null ||
                !SystemInfo.supportsComputeShaders)
            {
                yield return new ExitPlayMode();
                Assert.Ignore("Requires a graphics device with structured buffers.");
            }

            var root = new GameObject("LiVo compositor test");
            var streamSpace = new GameObject("Stream space");
            var camera = root.AddComponent<Camera>();
            camera.enabled = false;
            camera.stereoTargetEye = StereoTargetEyeMask.None;
            camera.renderingPath = RenderingPath.Forward;
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = Color.blue;
            camera.fieldOfView = 30;
            camera.nearClipPlane = 0.01f;
            camera.cullingMask = 1 << 31;
            var target = new RenderTexture(256, 256, 24);
            var pixels = new Texture2D(256, 256, TextureFormat.RGBA32, false);
            var previous = RenderTexture.active;
            var venue = GameObject.CreatePrimitive(PrimitiveType.Cube);
            var material = new Material(Shader.Find("Unlit/Color")) { color = Color.green };
            var stale = new CommandBuffer();
            try
            {
                camera.targetTexture = target;
                venue.layer = 31;
                venue.transform.position = new Vector3(-0.02f, 0.01f, 0.25f);
                venue.transform.localScale = new Vector3(0.02f, 0.02f, 0.01f);
                venue.GetComponent<Renderer>().sharedMaterial = material;
                camera.AddCommandBuffer(CameraEvent.AfterForwardOpaque, stale);
                var renderer = root.AddComponent<BaselinePointRenderer>();
                renderer.Initialize(streamSpace.transform, 0.006f, camera);
                renderer.Present(new BaselineDecodedFrame { Objects = new[] {
                    new BaselineObjectFrame {
                        ObjectId = 0, PointCount = 3,
                        Positions = new[] { -0.04f, 0.02f, -0.5f, 0.04f, 0.02f, -0.5f,
                                            0.04f, 0.02f, -0.5f },
                        Colors = new[] { 0xff0000ffu, 0xff0000ffu, 0xff00ff00u },
                        ViewRanges = new[] { 0, 2, 2, 1 },
                        SourceCameraOrigins = new[] { Vector3.zero, Vector3.zero }
                    }
                } });
                Assert.That(camera.GetCommandBuffers(CameraEvent.BeforeForwardOpaque), Is.Empty,
                    "LiVo must keep its depth/stencil clears outside the scene camera");

                Color Sample(Vector3 world)
                {
                    var screen = camera.WorldToScreenPoint(world);
                    return pixels.GetPixel(Mathf.FloorToInt(screen.x), Mathf.FloorToInt(screen.y));
                }

                var visible = new Vector3(0.04f, 0.02f, 0.5f);
                foreach (var eyeX in new[] { 0f, 0.012f })
                {
                    camera.transform.position = new Vector3(eyeX, 0f, 0f);
                    camera.Render();
                    RenderTexture.active = target;
                    pixels.ReadPixels(new Rect(0, 0, 256, 256), 0, 0);
                    var blend = Sample(visible);
                    Assert.That(blend.r, Is.GreaterThan(0.15f), "first source camera");
                    Assert.That(blend.g, Is.EqualTo(blend.r).Within(0.03f), "equal-weight second camera");
                    Assert.That(Sample(venue.transform.position).g, Is.GreaterThan(0.9f), "opaque stage");
                    Assert.That(pixels.GetPixel(8, 8).b, Is.GreaterThan(0.9f), "uncovered eye pixel");
                    if (eyeX > 0)
                        Assert.That(Sample(visible + Vector3.right * eyeX).b,
                            Is.GreaterThan(0.9f), "previous eye position left a ghost");
                }

                // Even if a scratch texture contains a contribution everywhere,
                // only the performer's projected geometry may write into the eye.
                stale.SetGlobalTexture("_LivoSum", Texture2D.whiteTexture);
                stale.SetGlobalTexture("_LivoFront", Texture2D.whiteTexture);
                camera.Render();
                RenderTexture.active = target;
                pixels.ReadPixels(new Rect(0, 0, 256, 256), 0, 0);
                Assert.That(Sample(visible).b, Is.GreaterThan(0.9f), "injected blend reached resolve");
                Assert.That(pixels.GetPixel(8, 8).r, Is.LessThan(0.05f), "outside performer coverage");
                Assert.That(Sample(venue.transform.position).r, Is.LessThan(0.05f), "stage occludes splat");

                renderer.Clear();
                camera.Render();
                RenderTexture.active = target;
                pixels.ReadPixels(new Rect(0, 0, 256, 256), 0, 0);
                Assert.That(Sample(visible).r, Is.LessThan(0.05f), "ended trial left a performer draw");
                Assert.That(Sample(venue.transform.position).g, Is.GreaterThan(0.9f), "idle stage");
            }
            finally
            {
                RenderTexture.active = previous;
                camera.RemoveCommandBuffer(CameraEvent.AfterForwardOpaque, stale);
                stale.Release();
                camera.targetTexture = null;
                Object.Destroy(root);
                Object.Destroy(streamSpace);
                Object.Destroy(venue);
                Object.Destroy(material);
                Object.Destroy(pixels);
                Object.Destroy(target);
            }
            yield return new ExitPlayMode();
        }
    }
}
