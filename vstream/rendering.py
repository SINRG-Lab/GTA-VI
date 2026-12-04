"""Open3D rendering, viewpoint selection, and image-quality metrics.

Split out of the original util.py; vstream.util re-exports everything.
"""
import json
import os
import random
import re
import shutil
import time
from pathlib import Path
import subprocess
import cv2
import joblib
import numpy as np
from matplotlib import pyplot as plt
import open3d as o3d
import pulp
from skimage.metrics import structural_similarity as ssim
from typing import List, Literal, Optional, Dict, Tuple, Any, Set
import math


def flip_uv_v_inplace(mesh: o3d.geometry.TriangleMesh):
    if not mesh.has_triangle_uvs():
        return
    uvs = np.asarray(mesh.triangle_uvs)
    uvs[:, 1] = 1.0 - uvs[:, 1]
    mesh.triangle_uvs = o3d.utility.Vector2dVector(uvs)

def render_mesh(mesh, width=512, height=512, camera_params=None, enable_lighting=False):
    """
    Render textured RGB + depth using OffscreenRenderer (Open3D 0.19.x).
    Returns: (rgb_uint8 HxWx3, depth_uint8 HxW, (dmin, dmax))
    """
    flip_uv_v_inplace(mesh)
    mesh_copy = mesh

    if enable_lighting and not mesh_copy.has_vertex_normals():
        mesh_copy.compute_vertex_normals()

    # ---- Make a "held" texture image if present ----
    tex_img = None
    if hasattr(mesh_copy, "textures") and len(mesh_copy.textures) > 0:
        # Convert to numpy and re-wrap -> ensures a held instance owned by Python
        tex_np = np.asarray(mesh_copy.textures[0])
        if tex_np is not None and tex_np.size > 0:
            tex_img = o3d.geometry.Image(np.ascontiguousarray(tex_np))

    use_texture = (tex_img is not None) and mesh_copy.has_triangle_uvs()

    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    renderer.scene.set_background([1.0, 1.0, 1.0, 1.0])

    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit" if enable_lighting else "defaultUnlit"
    mat.base_color = [1.0, 1.0, 1.0, 1.0]

    if use_texture:
        mat.albedo_img = tex_img
        if enable_lighting:
            mat.roughness = 1.0
            mat.metallic = 0.0

    renderer.scene.add_geometry("mesh", mesh_copy, mat)

    # Camera
    if camera_params is not None:
        intrinsic = camera_params.intrinsic.intrinsic_matrix
        extrinsic = camera_params.extrinsic
        renderer.setup_camera(intrinsic, extrinsic, width, height)
    else:
        center = mesh_copy.get_center()
        eye = center + np.array([0, 0, 2.0])
        renderer.scene.camera.look_at(center, eye, [0, 1, 0])

    rgb_img = np.asarray(renderer.render_to_image(), dtype=np.uint8)
    depth_f = np.asarray(renderer.render_to_depth_image())

    dmin, dmax = float(depth_f.min()), float(depth_f.max())
    if dmax > dmin:
        depth_img = ((depth_f - dmin) / (dmax - dmin) * 255.0).astype(np.uint8)
    else:
        depth_img = np.zeros_like(depth_f, dtype=np.uint8)

    renderer.scene.clear_geometry()
    del renderer

    return rgb_img, depth_img, (dmin, dmax)

def render_meshes(meshes,
                  width=512,
                  height=512,
                  camera_params=None,
                  enable_lighting=False):
    """
    Render textured RGB + depth for multiple meshes using OffscreenRenderer.
    Returns:
        rgb_uint8  (H, W, 3)
        depth_uint8 (H, W)
        (dmin, dmax)
    """

    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    renderer.scene.set_background([1.0, 1.0, 1.0, 1.0])

    # ---------- add meshes ----------
    for idx, mesh in enumerate(meshes):
        flip_uv_v_inplace(mesh)
        mesh_copy = mesh

        if enable_lighting and not mesh_copy.has_vertex_normals():
            mesh_copy.compute_vertex_normals()

        # Handle texture safely
        tex_img = None
        if hasattr(mesh_copy, "textures") and len(mesh_copy.textures) > 0:
            tex_np = np.asarray(mesh_copy.textures[0])
            if tex_np is not None and tex_np.size > 0:
                tex_img = o3d.geometry.Image(np.ascontiguousarray(tex_np))

        use_texture = (tex_img is not None) and mesh_copy.has_triangle_uvs()

        mat = o3d.visualization.rendering.MaterialRecord()
        mat.shader = "defaultLit" if enable_lighting else "defaultUnlit"
        mat.base_color = [1.0, 1.0, 1.0, 1.0]

        if use_texture:
            mat.albedo_img = tex_img
            if enable_lighting:
                mat.roughness = 1.0
                mat.metallic = 0.0

        renderer.scene.add_geometry(f"mesh_{idx}", mesh_copy, mat)

    # ---------- camera ----------
    if camera_params is not None:
        intrinsic = camera_params.intrinsic.intrinsic_matrix
        extrinsic = camera_params.extrinsic
        renderer.setup_camera(intrinsic, extrinsic, width, height)
    else:
        # auto-look-at combined bounding box
        bbox = meshes[0].get_axis_aligned_bounding_box()
        for m in meshes[1:]:
            bbox += m.get_axis_aligned_bounding_box()

        center = bbox.get_center()
        extent = np.linalg.norm(bbox.get_extent())
        eye = center + np.array([0, 0, extent * 1.5])
        renderer.scene.camera.look_at(center, eye, [0, 1, 0])

    # ---------- render ----------
    rgb_img = np.asarray(renderer.render_to_image(), dtype=np.uint8)
    depth_f = np.asarray(renderer.render_to_depth_image())

    dmin, dmax = float(depth_f.min()), float(depth_f.max())
    if dmax > dmin:
        depth_img = ((depth_f - dmin) / (dmax - dmin) * 255.0).astype(np.uint8)
    else:
        depth_img = np.zeros_like(depth_f, dtype=np.uint8)

    renderer.scene.clear_geometry()
    del renderer

    return rgb_img, depth_img, (dmin, dmax)

def select_viewpoints(mesh, num_views=4, width=1080, height=1920):
    """
    Interactively select viewpoints for rendering.

    Args:
        mesh (o3d.geometry.TriangleMesh): Mesh to visualize.
        num_views (int): Number of viewpoints to select.

    Returns:
        list: List of PinholeCameraParameters for selected viewpoints.
    """
    viewpoints = []
    print(f"Select {num_views} viewpoints. Adjust the view, press 'Q' to close the window, then choose to save via console.")

    for i in range(num_views * 2):  # Allow extra attempts
        vis = o3d.visualization.Visualizer()
        vis.create_window(width=width, height=height)
        vis.add_geometry(mesh)
        vis.run()

        # Get current view parameters
        param = vis.get_view_control().convert_to_pinhole_camera_parameters()
        vis.destroy_window()

        # Prompt user to save viewpoint
        response = input(f"Save viewpoint {len(viewpoints)+1}? (y/n): ").strip().lower()
        if response == 'y':
            # Check if viewpoint is unique
            is_unique = True
            for existing_param in viewpoints:
                if np.allclose(param.extrinsic, existing_param.extrinsic, atol=1e-3):
                    print("Viewpoint is too similar to a previous one. Please select a different view.")
                    is_unique = False
                    break
            if is_unique:
                viewpoints.append(param)
                print(f"Viewpoint {len(viewpoints)} saved. Extrinsic: {param.extrinsic}")
        else:
            print(f"Viewpoint skipped. Select another.")

        if len(viewpoints) >= num_views:
            break

    if len(viewpoints) < num_views:
        print(f"Warning: Only {len(viewpoints)} viewpoints saved. Proceeding with available views.")

    return viewpoints[:num_views]

def select_viewpoint(meshes, width=1080, height=1920):
    """
    Interactively select one viewpoint for rendering.

    Args:
        mesh (o3d.geometry.TriangleMesh): Mesh to visualize.
        num_views (int): Number of viewpoints to select.

    Returns:
        list: List of PinholeCameraParameters for the selected viewpoint.
    """

    vis = o3d.visualization.Visualizer()
    vis.create_window(width=width, height=height)
    for mesh in meshes:
        vis.add_geometry(mesh)
    vis.run()

    # Get current view parameters
    param = vis.get_view_control().convert_to_pinhole_camera_parameters()
    vis.destroy_window()

    return param

def compute_ssim(img1, img2, multichannel=False):
    """
    Compute SSIM between two images.

    Args:
        img1 (np.ndarray): First image.
        img2 (np.ndarray): Second image.
        multichannel (bool): True for RGB images, False for grayscale.

    Returns:
        float: SSIM score.
    """
    if multichannel:
        score = ssim(img1, img2, channel_axis=2, data_range=255)
    else:
        score = ssim(img1, img2, data_range=255)
    return score

def compute_psnr(img1, img2):
    """
    Compute PSNR between two images.

    Args:
        img1 (np.ndarray): First image.
        img2 (np.ndarray): Second image.

    Returns:
        float: PSNR score.
    """
    mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return psnr

def evaluate_meshes(gt_mesh, recon_mesh, viewpoints, output_dir="renderings", width=1080, height=1920):
    """
    Evaluate two meshes by rendering normal maps and depth images from multiple viewpoints
    and computing SSIM and PSNR scores.

    Args:
        gt_mesh (o3d.geometry.TriangleMesh): Ground truth mesh.
        recon_mesh (o3d.geometry.TriangleMesh): Reconstructed mesh.
        viewpoints (list): List of PinholeCameraParameters.
        output_dir (str): Directory to save rendered images.

    Returns:
        tuple: (avg_ssim_depth, avg_ssim_normal) - Average SSIM for depth and normal map images.
    """
    # Ensure meshes have vertex normals
    if not gt_mesh.has_vertex_normals():
        gt_mesh.compute_vertex_normals()
    if not recon_mesh.has_vertex_normals():
        recon_mesh.compute_vertex_normals()

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    ssim_scores_depth = []
    ssim_scores_normal = []
    psnr_scores_depth = []
    psnr_scores_normal = []

    # Render and compare for each viewpoint
    for i, view in enumerate(viewpoints):
        # Render both meshes (normal map and depth)
        gt_normal, gt_depth, gt_depth_range = render_mesh(gt_mesh, width=width, height=height, camera_params=view)
        recon_normal, recon_depth, recon_depth_range = render_mesh(recon_mesh, width=width, height=height, camera_params=view)

        # Save renderings
        cv2.imwrite(os.path.join(output_dir, f"gt_view_{i}_rgb.png"), cv2.cvtColor(gt_normal, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(output_dir, f"recon_view_{i}_rgb.png"), cv2.cvtColor(recon_normal, cv2.COLOR_RGB2BGR))
        #cv2.imwrite(os.path.join(output_dir, f"gt_view_{i}_depth.png"), gt_depth)
        #cv2.imwrite(os.path.join(output_dir, f"recon_view_{i}_depth.png"), recon_depth)

        # Save debug difference image (normal map)
        #normal_diff = np.abs(gt_normal.astype(float) - recon_normal.astype(float))
        #normal_diff = (normal_diff / normal_diff.max() * 255).astype(np.uint8) if normal_diff.max() > 0 else normal_diff.astype(np.uint8)
        #cv2.imwrite(os.path.join(output_dir, f"view_{i}_normal_diff.png"), cv2.cvtColor(normal_diff, cv2.COLOR_RGB2BGR))

        # Compute SSIM for depth and normal maps
        score_depth = compute_ssim(gt_depth, recon_depth, multichannel=False)
        score_normal = compute_ssim(gt_normal, recon_normal, multichannel=True)
        ssim_scores_depth.append(score_depth)
        ssim_scores_normal.append(score_normal)
        #print(f"View {i+1} - Depth SSIM: {score_depth:.4f}, Normal SSIM: {score_normal:.4f}")

        # Compute PSNR for completeness
        psnr_depth = compute_psnr(gt_depth, recon_depth)
        psnr_normal = compute_psnr(gt_normal, recon_normal)
        psnr_scores_depth.append(psnr_depth)
        psnr_scores_normal.append(psnr_normal)
        #print(f"View {i+1} - Depth PSNR: {psnr_depth:.4f}, Normal PSNR: {psnr_normal:.4f}")

    # Compute average SSIM
    avg_ssim_depth = np.mean(ssim_scores_depth) if ssim_scores_depth else 0
    avg_ssim_normal = np.mean(ssim_scores_normal) if ssim_scores_normal else 0
    #print(f"Average Depth SSIM: {avg_ssim_depth:.4f}")
    #print(f"Average Normal SSIM: {avg_ssim_normal:.4f}")

    avg_psnr_depth = np.mean(psnr_scores_depth) if psnr_scores_depth else 0
    avg_psnr_normal = np.mean(psnr_scores_normal) if psnr_scores_normal else 0
    # print(f"Average Depth PSNR: {avg_psnr_depth:.4f}")
    # print(f"Average Normal PSNR: {avg_psnr_normal:.4f}")

    return avg_ssim_depth, avg_ssim_normal, avg_psnr_depth, avg_psnr_normal

def get_prim_id_image(mesh_legacy: o3d.geometry.TriangleMesh,
                      camera_params: o3d.camera.PinholeCameraParameters,
                      width: int, height: int):
    """
    Returns:
      prim_id: (H, W) int32, triangle index per pixel, -1 if background
      t_hit:   (H, W) float32, ray hit distance, inf if no hit
    """

    # Legacy -> Tensor mesh
    tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh_legacy)

    # Raycasting scene
    scene = o3d.t.geometry.RaycastingScene()
    _ = scene.add_triangles(tmesh)

    # Build intrinsic (3x3) and extrinsic (4x4)
    K = camera_params.intrinsic.intrinsic_matrix.astype(np.float64)     # 3x3
    E = camera_params.extrinsic.astype(np.float64)                      # 4x4  (world -> camera)

    Kt = o3d.core.Tensor(K, dtype=o3d.core.Dtype.Float64)
    Et = o3d.core.Tensor(E, dtype=o3d.core.Dtype.Float64)

    # Correct overload (intrinsic_matrix, extrinsic_matrix, width, height)
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        intrinsic_matrix=Kt,
        extrinsic_matrix=Et,
        width_px=width,
        height_px=height
    )

    ans = scene.cast_rays(rays)
    prim_id = ans["primitive_ids"].numpy().astype(np.int32)  # (H,W), -1 background
    t_hit   = ans["t_hit"].numpy().astype(np.float32)        # (H,W), inf if none

    return prim_id, t_hit

def build_raycast_scenes(meshes):
    """Build one persistent RaycastingScene per mesh.

    Call once at startup and reuse across requests — get_prim_id_image
    rebuilds the tensor mesh and scene on every call, which dominates
    per-request raycasting cost.
    """
    scenes = []
    for m in meshes:
        tmesh = o3d.t.geometry.TriangleMesh.from_legacy(m)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(tmesh)
        scenes.append(scene)
    return scenes


def object_view_stats(scenes, camera_params, width, height):
    """
    Per-object view statistics from persistent scenes at an arbitrary
    (typically low) raycast resolution.

    Matches the semantics of compose_object_id_and_tri_id:
      mean_dists: list[float], mean hit distance per object over ALL of that
                  object's hits (occluded included), inf if no hit
      portions:   (K,) float64, fraction of image pixels where the object is
                  the closest visible surface

    The client camera intrinsics are defined for their native resolution
    (intrinsic.width/height); they are rescaled here so a low-res grid still
    covers the full field of view.
    """
    K_int = camera_params.intrinsic.intrinsic_matrix.astype(np.float64).copy()
    src_w = int(camera_params.intrinsic.width) or width
    src_h = int(camera_params.intrinsic.height) or height
    if (src_w, src_h) != (width, height):
        K_int[0, :] *= width / float(src_w)
        K_int[1, :] *= height / float(src_h)

    Kt = o3d.core.Tensor(K_int, dtype=o3d.core.Dtype.Float64)
    Et = o3d.core.Tensor(camera_params.extrinsic.astype(np.float64), dtype=o3d.core.Dtype.Float64)
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        intrinsic_matrix=Kt,
        extrinsic_matrix=Et,
        width_px=width,
        height_px=height,
    )

    n = len(scenes)
    t_hits = []
    mean_dists = []
    for scene in scenes:
        ans = scene.cast_rays(rays)
        t_hit = ans["t_hit"].numpy().astype(np.float32)
        t_hits.append(t_hit)
        hit = np.isfinite(t_hit)
        mean_dists.append(float(t_hit[hit].mean()) if hit.any() else np.inf)

    depth_best = np.full((height, width), np.inf, dtype=np.float32)
    obj_id_map = np.full((height, width), -1, dtype=np.int32)
    for obj_id in range(n):
        t_hit = t_hits[obj_id]
        visible = np.isfinite(t_hit) & (t_hit < depth_best)
        depth_best[visible] = t_hit[visible]
        obj_id_map[visible] = obj_id

    total_pixels = float(width * height)
    portions = np.zeros(n, dtype=np.float64)
    for i in range(n):
        portions[i] = float((obj_id_map == i).sum()) / total_pixels

    return mean_dists, portions


def compose_object_id_and_tri_id(meshes, cam, width, height):
    """
    Returns:
      obj_id_map: (H,W) int32, -1 background else object id [0..K-1]
      tri_id_map: (H,W) int32, -1 background else triangle id within that object
      depth_best: (H,W) float32, best (closest) hit distance, inf if none
      per_mesh: list of (prim_id, t_hit)
      order: compositing order (furthest->nearest by mean distance)
      mean_dists: mean hit distance per mesh
      portions_all: (K,) float, visible portion of image for each object (over all pixels)
      portions_hit: (K,) float, visible portion among hit pixels only (sums to 1 over objects if any hit)
    """
    H, W = height, width
    K = len(meshes)

    depth_best = np.full((H, W), np.inf, dtype=np.float32)
    obj_id_map = np.full((H, W), -1, dtype=np.int32)
    tri_id_map = np.full((H, W), -1, dtype=np.int32)

    per_mesh = []
    mean_dists = []

    # --- compute per-mesh prim_id and t_hit ---
    for m in meshes:
        prim_id, t_hit = get_prim_id_image(m, cam, width, height)
        per_mesh.append((prim_id, t_hit))

        hit = np.isfinite(t_hit)
        mean_dists.append(float(t_hit[hit].mean()) if hit.any() else np.inf)

    # furthest first (not required for correctness due to depth test, but fine)
    order = np.argsort(mean_dists)[::-1]

    # --- composite with depth test ---
    for obj_id in order:
        prim_id, t_hit = per_mesh[obj_id]
        hit = np.isfinite(t_hit)

        visible = hit & (t_hit.astype(np.float32) < depth_best)

        depth_best[visible] = t_hit[visible].astype(np.float32)
        obj_id_map[visible] = int(obj_id)
        tri_id_map[visible] = prim_id[visible].astype(np.int32)

    # --- final visible portions ---
    total_pixels = H * W
    portions_all = np.zeros(K, dtype=np.float64)
    for i in range(K):
        portions_all[i] = float((obj_id_map == i).sum()) / float(total_pixels)


    return obj_id_map, tri_id_map, depth_best, per_mesh, order, mean_dists, portions_all

def visualize_object_id_map(obj_id_map):
    """
    obj_id_map: (H,W), values in {-1, 0, 1, ...}
    """
    # Map background (-1) to black, objects to colors
    vis = obj_id_map.copy().astype(float)
    vis[vis < 0] = np.nan   # background transparent

    plt.figure(figsize=(6, 10))
    plt.imshow(vis, cmap="tab10")
    plt.colorbar(label="Object ID")
    plt.title("Visible Object ID Map")
    plt.axis("off")
    plt.show()

def masked_psnr(gt_rgb, recon_rgb, mask, max_val=255.0):
    """
    Compute PSNR over only pixels where mask==True.
    gt_rgb, recon_rgb: (H,W,3) uint8 or float
    mask: (H,W) bool
    """
    if mask.dtype != bool:
        mask = mask.astype(bool)

    if mask.sum() == 0:
        return float("nan")

    gt = gt_rgb.astype(np.float32)
    re = recon_rgb.astype(np.float32)

    # Select masked pixels (Nx3)
    gt_m = gt[mask]
    re_m = re[mask]

    mse = np.mean((gt_m - re_m) ** 2)
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * np.log10((max_val ** 2) / mse)

def masked_ssim(gt_rgb, recon_rgb, mask, max_val=255.0, win_size=11, gaussian_weights=True, sigma=1.5):
    """
    Compute SSIM over only pixels where mask==True.

    gt_rgb, recon_rgb: (H,W,3) uint8 or float
    mask: (H,W) bool (or 0/1)

    Returns: scalar masked SSIM (float)
    """
    if mask.dtype != bool:
        mask = mask.astype(bool)

    if mask.sum() == 0:
        return float("nan")

    gt = gt_rgb.astype(np.float32)
    re = recon_rgb.astype(np.float32)

    # --- crop to mask bounding box ---
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    gt_c = gt[y0:y1, x0:x1, :]
    re_c = re[y0:y1, x0:x1, :]
    m_c  = mask[y0:y1, x0:x1].astype(np.float32)

    h, w = m_c.shape
    min_hw = min(h, w)
    if min_hw < 3:
        return float("nan")

    win = 7 if win_size is None else int(win_size)
    if win > min_hw:
        win = min_hw if (min_hw % 2 == 1) else (min_hw - 1)
    if win < 3:
        return float("nan")

    # --- compute SSIM + map ---
    ssim_val, ssim_map = ssim(
        gt_c, re_c,
        data_range=float(max_val),
        channel_axis=-1,
        win_size=win,
        gaussian_weights=gaussian_weights,
        sigma=sigma,
        full=True
    )

    # skimage version differences:
    # - sometimes ssim_map is (H,W)
    # - sometimes it's (H,W,3) (per-channel SSIM map)
    if ssim_map.ndim == 3:
        # collapse to (H,W)
        ssim_map = np.mean(ssim_map, axis=2)

    denom = float(m_c.sum())
    if denom <= 0:
        return float("nan")

    return float((ssim_map * m_c).sum() / denom)
