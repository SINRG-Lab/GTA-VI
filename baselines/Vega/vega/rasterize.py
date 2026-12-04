"""Thin adapter around the `diff_gaussian_rasterization` CUDA extension
(the same rasterizer used by the original 3DGS paper and by the Queen /
3DGStream repos already present in this environment).
"""
from __future__ import annotations

import math

import torch

from baselines.Vega.vega.cameras import Camera
from baselines.Vega.vega.gaussians import GaussianSet
from baselines.Vega.vega.sh import eval_sh


def render(camera: Camera, gaussians: GaussianSet, bg_color: torch.Tensor,
           sh_degree: int | None = None, colors_override: torch.Tensor | None = None):
    """Render `gaussians` from `camera`.

    Args:
        colors_override: (N, 3) precomputed per-Gaussian RGB in [0, 1] to use
            instead of evaluating SH (used by hierarchical color encoding,
            where color comes from the hash+MLP decoder rather than SH).
    Returns:
        dict with "render" (3, H, W) and "radii" (N,) (screen-space radius,
        used for early-culling sanity checks / visibility).
    """
    import diff_gaussian_rasterization as dgr

    sh_degree = gaussians.sh_degree if sh_degree is None else sh_degree

    screenspace_points = torch.zeros_like(gaussians.get_xyz, requires_grad=True)
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass

    tanfovx = math.tan(camera.FoVx * 0.5)
    tanfovy = math.tan(camera.FoVy * 0.5)

    settings = dict(
        image_height=camera.image_height,
        image_width=camera.image_width,
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        # Some installed forks expose the anti-alias kernel and auxiliary
        # outputs explicitly.  A zero kernel preserves the original 3DGS
        # footprint; the stock GraphDECO build simply has no such fields.
        kernel_size=0.0,
        bg=bg_color,
        scale_modifier=1.0,
        viewmatrix=camera.world_view_transform,
        projmatrix=camera.full_proj_transform,
        sh_degree=sh_degree,
        campos=camera.camera_center,
        prefiltered=False,
        require_depth=False,
        require_coord=False,
        debug=False,
    )
    fields = set(getattr(dgr.GaussianRasterizationSettings, "_fields", settings))
    raster_settings = dgr.GaussianRasterizationSettings(
        **{name: value for name, value in settings.items() if name in fields})
    rasterizer = dgr.GaussianRasterizer(raster_settings=raster_settings)

    means3D = gaussians.get_xyz
    means2D = screenspace_points
    opacity = gaussians.get_opacity
    scales = gaussians.get_scaling
    rotations = gaussians.get_rotation

    shs = None
    colors_precomp = None
    if colors_override is not None:
        colors_precomp = colors_override
    else:
        shs = gaussians.get_features

    rasterized = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=None,
    )
    # GraphDECO returns (color, radii); feature-rich forks append coordinate,
    # depth, alpha, and normal buffers.  Vega needs the common first two only.
    rendered_image, radii = rasterized[:2]
    return {"render": rendered_image, "radii": radii, "viewspace_points": screenspace_points}


def view_directions(camera: Camera, xyz: torch.Tensor) -> torch.Tensor:
    """Unit view directions from each Gaussian to the camera center."""
    d = xyz - camera.camera_center.unsqueeze(0)
    return torch.nn.functional.normalize(d, dim=-1)
