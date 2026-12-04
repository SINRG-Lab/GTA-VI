"""CUDA rasterization for the ORBIT offline converter.

This module is intentionally imported only inside spawned GPU workers.  That
keeps the parent process from creating a CUDA context before it assigns one
persistent renderer process to each selected GPU.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass

import numpy as np

from .manifest import CameraCalibration


@dataclass(frozen=True)
class GpuRenderResult:
    rgb: np.ndarray       # [camera, height, width, 3], uint8 RGB
    depth_mm: np.ndarray  # [camera, height, width], uint16 millimetres
    normals_world: np.ndarray  # [camera, height, width, 3], float32 unit vectors


class CudaRgbdRenderer:
    """Persistent nvdiffrast renderer that batches all four object cameras."""

    def __init__(
        self,
        device_id: int,
        width: int,
        height: int,
        *,
        texture_filter: str = "linear",
        supersample: int = 1,
    ) -> None:
        # PyTorch extensions inherit the shell compiler. Ubuntu 24.04 defaults
        # to GCC 13, while the CUDA toolkit bundled with this environment accepts
        # GCC 11. Prefer the installed compatible pair unless the caller made an
        # explicit compiler choice.
        if "CC" not in os.environ and shutil.which("gcc-11"):
            os.environ["CC"] = shutil.which("gcc-11")
        if "CXX" not in os.environ and shutil.which("g++-11"):
            os.environ["CXX"] = shutil.which("g++-11")
        # Some Conda CUDA packages expose nvcc but leave an unversioned
        # libcudart symlink pointing at a removed runtime.  Prefer the matching
        # system toolkit when it is installed so nvdiffrast's one-time JIT link
        # is reproducible.
        if not os.environ.get("CUDA_HOME"):
            for toolkit in ("/usr/local/cuda-12.4", "/usr/local/cuda"):
                if os.path.isfile(os.path.join(toolkit, "bin", "nvcc")):
                    os.environ["CUDA_HOME"] = toolkit
                    os.environ["PATH"] = os.path.join(toolkit, "bin") + os.pathsep + os.environ.get("PATH", "")
                    break
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; the accelerated converter requires an NVIDIA GPU")
        if device_id < 0 or device_id >= torch.cuda.device_count():
            raise ValueError(f"invalid CUDA device {device_id}")
        torch.cuda.set_device(device_id)
        if not os.environ.get("TORCH_CUDA_ARCH_LIST"):
            major, minor = torch.cuda.get_device_capability(device_id)
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        import nvdiffrast.torch as dr
        if texture_filter not in {"nearest", "linear"}:
            raise ValueError("texture_filter must be nearest or linear")
        if supersample not in {1, 2, 4}:
            raise ValueError("supersample must be 1, 2, or 4")
        self.torch = torch
        self.dr = dr
        self.device = torch.device(f"cuda:{device_id}")
        self.width = int(width)
        self.height = int(height)
        self.supersample = int(supersample)
        self.render_width = self.width * self.supersample
        self.render_height = self.height * self.supersample
        self.texture_filter = texture_filter
        torch.cuda.set_device(self.device)
        # Inference-only conversion benefits from TF32 matrix transforms while
        # rasterization, barycentrics, depth, and texture interpolation remain
        # float32. The final metric depth is rounded only once to uint16 mm.
        torch.backends.cuda.matmul.allow_tf32 = True
        self.context = dr.RasterizeCudaContext(device=self.device)

    def _camera_vertices(self, vertices, cameras: tuple[CameraCalibration, ...]):
        torch = self.torch
        c2w = torch.as_tensor(
            np.asarray([camera.camera_to_world for camera in cameras]),
            dtype=torch.float32,
            device=self.device,
        )
        world_to_camera = torch.linalg.inv(c2w)
        rotation = world_to_camera[:, :3, :3]
        translation = world_to_camera[:, :3, 3]
        camera_xyz = torch.einsum("bij,vj->bvi", rotation, vertices) + translation[:, None, :]
        z = camera_xyz[..., 2]
        scale = float(self.supersample)
        fx = torch.as_tensor([camera.fx * scale for camera in cameras], device=self.device)[:, None]
        fy = torch.as_tensor([camera.fy * scale for camera in cameras], device=self.device)[:, None]
        cx = torch.as_tensor(
            [(camera.cx + 0.5) * scale - 0.5 for camera in cameras], device=self.device
        )[:, None]
        cy = torch.as_tensor(
            [(camera.cy + 0.5) * scale - 0.5 for camera in cameras], device=self.device
        )[:, None]

        # nvdiffrast's CUDA output row zero corresponds to NDC y=-1. Mapping
        # OpenCV's top-down v directly to that axis gives a top-down tensor and
        # avoids a post-raster flip.
        clip_x = (2.0 * fx / self.render_width) * camera_xyz[..., 0]
        clip_x += (2.0 * cx / self.render_width - 1.0) * z
        clip_y = (2.0 * fy / self.render_height) * camera_xyz[..., 1]
        clip_y += (2.0 * cy / self.render_height - 1.0) * z
        # A real projective z coordinate is essential: setting clip_z to zero
        # makes every triangle tie in the depth buffer and exposes whichever
        # face happens to rasterize last.  Derive conservative near/far planes
        # from this frame and use the standard +Z-camera OpenGL mapping.
        positive = z[z > 1e-5]
        if positive.numel() == 0:
            raise ValueError("mesh lies entirely behind the virtual cameras")
        near = torch.clamp(positive.min() * 0.5, min=1e-4)
        far = torch.maximum(positive.max() * 1.5, near + 1.0)
        depth_a = (far + near) / (far - near)
        depth_b = (2.0 * far * near) / (far - near)
        clip_z = depth_a * z - depth_b
        clip = torch.stack((clip_x, clip_y, clip_z, z), dim=-1)
        return camera_xyz.contiguous(), clip.contiguous()

    def _resolve(self, rgb, normals, depth, mask):
        torch = self.torch
        if self.supersample == 1:
            return rgb, normals, depth, mask
        batch = rgb.shape[0]
        factor = self.supersample
        rgb = rgb.reshape(batch, self.height, factor, self.width, factor, 3)
        depth = depth.reshape(batch, self.height, factor, self.width, factor)
        mask = mask.reshape(batch, self.height, factor, self.width, factor)
        # Choose the closest covered sample. This avoids averaging foreground
        # with the black background or blending two depth layers at silhouettes.
        candidate = torch.where(mask, depth, torch.full_like(depth, torch.inf))
        candidate = candidate.permute(0, 1, 3, 2, 4).reshape(
            batch, self.height, self.width, factor * factor
        )
        resolved_depth, selected = torch.min(candidate, dim=-1)
        resolved_mask = torch.isfinite(resolved_depth)
        packed_rgb = rgb.permute(0, 1, 3, 2, 4, 5).reshape(
            batch, self.height, self.width, factor * factor, 3
        )
        resolved_rgb = torch.gather(
            packed_rgb, 3, selected[..., None, None].expand(-1, -1, -1, 1, 3)
        ).squeeze(3)
        normals = normals.reshape(batch, self.height, factor, self.width, factor, 3)
        packed_normals = normals.permute(0, 1, 3, 2, 4, 5).reshape(
            batch, self.height, self.width, factor * factor, 3
        )
        resolved_normals = torch.gather(
            packed_normals, 3, selected[..., None, None].expand(-1, -1, -1, 1, 3)
        ).squeeze(3)
        return (
            resolved_rgb,
            resolved_normals,
            torch.where(resolved_mask, resolved_depth, 0),
            resolved_mask,
        )

    def render(self, mesh, cameras: tuple[CameraCalibration, ...]) -> GpuRenderResult:
        torch = self.torch
        dr = self.dr
        if not cameras:
            raise ValueError("at least one camera is required")
        with torch.inference_mode(), torch.cuda.device(self.device):
            vertices = torch.as_tensor(
                np.asarray(mesh.vertices, dtype=np.float32), device=self.device
            ).contiguous()
            triangles = torch.as_tensor(
                np.asarray(mesh.faces, dtype=np.int32), device=self.device
            ).contiguous()
            camera_xyz, clip = self._camera_vertices(vertices, cameras)
            raster, _ = dr.rasterize(
                self.context,
                clip,
                triangles,
                resolution=(self.render_height, self.render_width),
                grad_db=False,
            )
            mask = raster[..., 3] > 0
            depth, _ = dr.interpolate(camera_xyz[..., 2:3].contiguous(), raster, triangles)
            depth = depth[..., 0]

            # Area-weighted smooth vertex normals are built directly on the
            # GPU, then interpolated with the same perspective-correct
            # barycentrics as RGB and depth. Vertices remain in world space,
            # so the exported normals align across all four cameras.
            face_vectors = torch.linalg.cross(
                vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
                vertices[triangles[:, 2]] - vertices[triangles[:, 0]],
                dim=1,
            )
            vertex_normals = torch.zeros_like(vertices)
            for corner in range(3):
                vertex_normals.index_add_(0, triangles[:, corner].to(torch.int64), face_vectors)
            vertex_normals = torch.nn.functional.normalize(vertex_normals, dim=1, eps=1e-12)
            normals, _ = dr.interpolate(vertex_normals.contiguous(), raster, triangles)
            normals = torch.nn.functional.normalize(normals, dim=-1, eps=1e-12)

            if mesh.uv is not None and mesh.texture is not None:
                uv = torch.as_tensor(
                    np.asarray(mesh.uv, dtype=np.float32), device=self.device
                ).contiguous()
                interpolated_uv, _ = dr.interpolate(uv, raster, triangles)
                # OBJ v=0 is the texture bottom; image row zero is the top.
                texture = torch.as_tensor(
                    np.flip(np.asarray(mesh.texture, dtype=np.uint8), axis=0).copy(),
                    dtype=torch.float32,
                    device=self.device,
                )[None] / 255.0
                rgb = dr.texture(
                    texture,
                    interpolated_uv,
                    filter_mode=self.texture_filter,
                    boundary_mode="clamp",
                )
            elif mesh.vertex_colors is not None:
                colors = torch.as_tensor(
                    np.asarray(mesh.vertex_colors, dtype=np.float32) / 255.0,
                    device=self.device,
                ).contiguous()
                rgb, _ = dr.interpolate(colors, raster, triangles)
            else:
                rgb = torch.ones((*raster.shape[:3], 3), dtype=torch.float32, device=self.device)

            rgb, normals, depth, mask = self._resolve(rgb, normals, depth, mask)
            rgb = torch.where(mask[..., None], rgb, 0).clamp_(0, 1)
            normals = torch.where(mask[..., None], normals, 0)
            depth_mm = torch.where(mask, torch.round(depth * 1000.0), 0)
            maximum_depth = float(depth_mm.max().item())
            if maximum_depth > np.iinfo(np.uint16).max:
                raise ValueError(
                    f"rendered metric depth {maximum_depth:.0f} mm exceeds uint16"
                )
            rgb_cpu = torch.round(rgb * 255.0).to(torch.uint8).cpu().numpy()
            depth_cpu = depth_mm.to(torch.uint16).cpu().numpy()
            normals_cpu = normals.to(torch.float32).cpu().numpy()
            return GpuRenderResult(rgb_cpu, depth_cpu, normals_cpu)

    def render_rgb(self, mesh, cameras: tuple[CameraCalibration, ...], *, background: float = 0.0) -> np.ndarray:
        """Render an RGB-only camera batch without producing depth or normals.

        This is intentionally separate from :meth:`render`: Gaussian-splat
        training inputs do not need the large depth and normal tensors copied
        back to host memory. Supersampling is resolved as true RGB area
        averaging, including the specified grayscale background at silhouettes.
        """
        torch = self.torch
        dr = self.dr
        if not cameras:
            raise ValueError("at least one camera is required")
        with torch.inference_mode(), torch.cuda.device(self.device):
            vertices = torch.as_tensor(
                np.asarray(mesh.vertices, dtype=np.float32), device=self.device
            ).contiguous()
            triangles = torch.as_tensor(
                np.asarray(mesh.faces, dtype=np.int32), device=self.device
            ).contiguous()
            _, clip = self._camera_vertices(vertices, cameras)
            raster, _ = dr.rasterize(
                self.context,
                clip,
                triangles,
                resolution=(self.render_height, self.render_width),
                grad_db=False,
            )
            mask = raster[..., 3] > 0

            if mesh.uv is not None and mesh.texture is not None:
                uv = torch.as_tensor(
                    np.asarray(mesh.uv, dtype=np.float32), device=self.device
                ).contiguous()
                interpolated_uv, _ = dr.interpolate(uv, raster, triangles)
                texture = torch.as_tensor(
                    np.flip(np.asarray(mesh.texture, dtype=np.uint8), axis=0).copy(),
                    dtype=torch.float32,
                    device=self.device,
                )[None] / 255.0
                rgb = dr.texture(
                    texture,
                    interpolated_uv,
                    filter_mode=self.texture_filter,
                    boundary_mode="clamp",
                )
            elif mesh.vertex_colors is not None:
                colors = torch.as_tensor(
                    np.asarray(mesh.vertex_colors, dtype=np.float32) / 255.0,
                    device=self.device,
                ).contiguous()
                rgb, _ = dr.interpolate(colors, raster, triangles)
            else:
                rgb = torch.ones(
                    (*raster.shape[:3], 3), dtype=torch.float32, device=self.device
                )

            rgb = torch.where(mask[..., None], rgb, background).clamp_(0, 1)
            if self.supersample > 1:
                factor = self.supersample
                batch = rgb.shape[0]
                rgb = rgb.reshape(
                    batch, self.height, factor, self.width, factor, 3
                ).mean(dim=(2, 4))
            return torch.round(rgb * 255.0).to(torch.uint8).cpu().numpy()
