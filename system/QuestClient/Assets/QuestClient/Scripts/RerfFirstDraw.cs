using System.Threading;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.Rendering;

namespace Vs4d.Quest
{
    // Attach the fence only when Unity actually selects this volume for the XR camera.
    // The normal transparent stereo draw continues every frame after this probe is removed.
    public sealed class RerfFirstDraw : MonoBehaviour
    {
        Camera target;
        CommandBuffer commands;
        GraphicsFence fence;
        bool queued, submitted;

        internal async Task Observe(Camera camera, CancellationToken token)
        {
            target = camera;
            commands = new CommandBuffer { name = "UMA0 first transparent draw complete" };
            try
            {
                fence = commands.CreateGraphicsFence(GraphicsFenceType.AsyncQueueSynchronisation,
                    SynchronisationStageFlags.PixelProcessing);
                Camera.onPostRender += AfterCamera;
                GetComponent<MeshRenderer>().enabled = true;
                while (!submitted || !fence.passed)
                {
                    token.ThrowIfCancellationRequested();
                    await Task.Yield();
                }
            }
            finally
            {
                Camera.onPostRender -= AfterCamera;
                Detach();
                commands.Release();
                commands = null;
                Destroy(this);
            }
        }

        void OnWillRenderObject()
        {
            if (commands == null || queued || Camera.current != target) return;
            target.AddCommandBuffer(CameraEvent.AfterForwardAlpha, commands);
            queued = true;
        }

        void AfterCamera(Camera camera)
        {
            if (camera != target || !queued || submitted) return;
            Detach();
            submitted = true;
        }

        void Detach()
        {
            if (queued && !submitted && target != null)
                target.RemoveCommandBuffer(CameraEvent.AfterForwardAlpha, commands);
        }
    }
}
