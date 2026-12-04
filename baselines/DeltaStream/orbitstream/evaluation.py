from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
from skimage.metrics import structural_similarity

from .converter import load_textured_mesh, render_rgbd
from .manifest import CameraCalibration, DatasetManifest
from .reconstruction import PointCloud
from .replay import replay_packets


def camera_from_open3d(value: dict) -> CameraCalibration:
    intrinsic = value["intrinsic"]
    matrix = np.asarray(intrinsic["intrinsic_matrix"], np.float64).reshape((3, 3), order="F")
    world_to_camera = np.asarray(value["extrinsic"], np.float64).reshape((4, 4), order="F")
    camera_to_world = np.linalg.inv(world_to_camera)
    return CameraCalibration(
        0,
        int(intrinsic["width"]),
        int(intrinsic["height"]),
        float(matrix[0, 0]),
        float(matrix[1, 1]),
        float(matrix[0, 2]),
        float(matrix[1, 2]),
        camera_to_world,
    )


def render_points(
    clouds: Iterable[PointCloud], camera: CameraCalibration, splat_pixels: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    positions = np.concatenate([cloud.positions for cloud in clouds], axis=0)
    colors = np.concatenate([cloud.colors for cloud in clouds], axis=0)
    world_to_camera = np.linalg.inv(np.asarray(camera.camera_to_world, np.float64))
    points = positions @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    valid = points[:, 2] > 1e-5
    points, colors = points[valid], colors[valid]
    u = np.rint(points[:, 0] / points[:, 2] * camera.fx + camera.cx).astype(np.int64)
    v = np.rint(points[:, 1] / points[:, 2] * camera.fy + camera.cy).astype(np.int64)
    valid = (u >= 0) & (v >= 0) & (u < camera.width) & (v < camera.height)
    u, v, points, colors = u[valid], v[valid], points[valid], colors[valid]
    order = np.argsort(points[:, 2])[::-1]  # far-to-near; nearer points overwrite
    rgb = np.zeros((camera.height, camera.width, 3), np.uint8)
    depth = np.zeros((camera.height, camera.width), np.float32)
    radius = max(0, int(splat_pixels) // 2)
    for offset_y in range(-radius, radius + 1):
        for offset_x in range(-radius, radius + 1):
            x = u[order] + offset_x
            y = v[order] + offset_y
            inside = (x >= 0) & (y >= 0) & (x < camera.width) & (y < camera.height)
            rgb[y[inside], x[inside]] = colors[order][inside]
            depth[y[inside], x[inside]] = points[order, 2][inside]
    return rgb, depth


def render_point_billboards(
    clouds: Iterable[PointCloud], camera: CameraCalibration,
    half_size_metres: float = 0.006, minimum_radius_pixels: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize the circular, world-sized billboards used by the Quest client.

    ``BaselinePointRenderer`` expands every point by ``half_size_metres`` along
    the camera right/up axes and its fragment shader clips the quad to a disk.
    Projecting that radius separately through fx/fy reproduces the same
    perspective footprint.  A half-pixel floor gives subpixel billboards one
    deterministic sample at this evaluator's lower resolution, analogous to
    the Quest render target's multisampled coverage.
    """
    clouds = list(clouds)
    rgb = np.zeros((camera.height, camera.width, 3), np.uint8)
    depth = np.zeros((camera.height, camera.width), np.float32)
    if not clouds:
        return rgb, depth
    positions = np.concatenate([cloud.positions for cloud in clouds], axis=0)
    colors = np.concatenate([cloud.colors for cloud in clouds], axis=0)
    if not len(positions):
        return rgb, depth
    world_to_camera = np.linalg.inv(np.asarray(camera.camera_to_world, np.float64))
    points = positions @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    valid = points[:, 2] > 1e-5
    points, colors = points[valid], colors[valid]
    if not len(points):
        return rgb, depth
    u_float = points[:, 0] / points[:, 2] * camera.fx + camera.cx
    v_float = points[:, 1] / points[:, 2] * camera.fy + camera.cy
    radius_x = np.minimum(64.0, np.maximum(
        float(minimum_radius_pixels),
        camera.fx * float(half_size_metres) / points[:, 2]))
    radius_y = np.minimum(64.0, np.maximum(
        float(minimum_radius_pixels),
        camera.fy * float(half_size_metres) / points[:, 2]))
    valid = ((u_float + radius_x >= 0) & (v_float + radius_y >= 0)
             & (u_float - radius_x < camera.width)
             & (v_float - radius_y < camera.height))
    u_float, v_float = u_float[valid], v_float[valid]
    radius_x, radius_y = radius_x[valid], radius_y[valid]
    points, colors = points[valid], colors[valid]
    if not len(points):
        return rgb, depth
    u = np.rint(u_float).astype(np.int64)
    v = np.rint(v_float).astype(np.int64)

    def write_fragments(x: np.ndarray, y: np.ndarray,
                        indexes: np.ndarray) -> None:
        inside = (x >= 0) & (y >= 0) & (x < camera.width) & (y < camera.height)
        x, y, indexes = x[inside], y[inside], indexes[inside]
        if not len(indexes):
            return
        flat = y * camera.width + x
        # First row per pixel after this ordering is the nearest fragment.
        ordered = np.lexsort((points[indexes, 2], flat))
        flat_ordered = flat[ordered]
        first = np.r_[True, flat_ordered[1:] != flat_ordered[:-1]]
        chosen = ordered[first]
        x, y, indexes = x[chosen], y[chosen], indexes[chosen]
        z = points[indexes, 2]
        passes = (depth[y, x] == 0) | (z < depth[y, x])
        x, y, indexes, z = x[passes], y[passes], indexes[passes], z[passes]
        rgb[y, x] = colors[indexes]
        depth[y, x] = z

    all_indexes = np.arange(len(points), dtype=np.int64)
    write_fragments(u, v, all_indexes)
    # Almost every captured point projects below one pixel.  Process the
    # centre sample once for all points, then expand only the small subset whose
    # perspective footprint can actually reach a neighbouring pixel.  This
    # avoids a near-plane outlier multiplying work for the entire cloud.
    large = np.flatnonzero((radius_x > 0.75) | (radius_y > 0.75))
    if not len(large):
        return rgb, depth
    large_u, large_v = u[large], v[large]
    large_uf, large_vf = u_float[large], v_float[large]
    large_rx, large_ry = radius_x[large], radius_y[large]
    max_radius = int(math.ceil(max(large_rx.max(), large_ry.max())))
    for offset_y in range(-max_radius, max_radius + 1):
        for offset_x in range(-max_radius, max_radius + 1):
            if offset_x == 0 and offset_y == 0:
                continue
            plausible = ((np.abs(offset_x) <= large_rx + 0.5)
                         & (np.abs(offset_y) <= large_ry + 0.5))
            candidates = np.flatnonzero(plausible)
            if not len(candidates):
                continue
            inside_disk = (
                ((large_uf[candidates]
                  - (large_u[candidates] + offset_x)) / large_rx[candidates]) ** 2
                + ((large_vf[candidates]
                    - (large_v[candidates] + offset_y)) / large_ry[candidates]) ** 2
                <= 1.0)
            candidates = candidates[inside_disk]
            if not len(candidates):
                continue
            indexes = large[candidates]
            write_fragments(large_u[candidates] + offset_x,
                            large_v[candidates] + offset_y, indexes)
    return rgb, depth


def masked_metrics(reference: np.ndarray, streamed: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    reference = np.asarray(reference, np.uint8)
    streamed = np.asarray(streamed, np.uint8)
    mask = np.asarray(mask, bool)
    if reference.shape != streamed.shape or mask.shape != reference.shape[:2] or not mask.any():
        raise ValueError("invalid or empty QoE mask")
    error = (reference.astype(np.float64) - streamed.astype(np.float64)) ** 2
    mse = float(np.mean(error[mask]))
    psnr = math.inf if mse == 0 else 10.0 * math.log10(255.0**2 / mse)
    _, similarity = structural_similarity(
        reference, streamed, channel_axis=2, data_range=255, full=True
    )
    if similarity.ndim == 3:
        similarity = similarity.mean(axis=2)
    return psnr, float(np.mean(similarity[mask]))


def composite_ground_truth(frame_id: int, manifest: DatasetManifest, camera: CameraCalibration):
    from vstream import config

    rgb = np.zeros((camera.height, camera.width, 3), np.uint8)
    depth = np.full((camera.height, camera.width), np.inf, np.float64)
    for obj in manifest.objects:
        spec = config.OBJECT_SPECS[obj.name]
        source_frame = obj.source_frame(frame_id)
        mesh = load_textured_mesh(Path(spec.obj_template % source_frame))
        object_rgb, object_depth_mm = render_rgbd(mesh, camera)
        object_depth = object_depth_mm.astype(np.float64) * 0.001
        visible = (object_depth_mm > 0) & (object_depth < depth)
        rgb[visible] = object_rgb[visible]
        depth[visible] = object_depth[visible]
    return rgb, np.where(np.isfinite(depth), depth, 0).astype(np.float32)


def evaluate(
    packet_path: Path,
    manifest_path: Path,
    presentation_jsonl: Path,
    output_jsonl: Path,
    *,
    splat_pixels: int = 1,
) -> dict[str, float]:
    manifest = DatasetManifest.load(manifest_path)
    presentations: dict[int, list[dict]] = {}
    with Path(presentation_jsonl).open(encoding="utf-8") as source:
        for line in source:
            value = json.loads(line)
            if value.get("repeated") or "viewpoint" not in value:
                continue
            presentations.setdefault(int(value["frameId"]), []).append(value)
    psnr_values, ssim_values = [], []
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as output:
        for frame_id, clouds in replay_packets(packet_path, manifest_path=manifest_path):
            for presentation in presentations.get(frame_id, []):
                camera = camera_from_open3d(presentation["viewpoint"])
                streamed, _ = render_points(clouds.values(), camera, splat_pixels)
                reference, reference_depth = composite_ground_truth(frame_id, manifest, camera)
                psnr, ssim = masked_metrics(reference, streamed, reference_depth > 0)
                psnr_values.append(psnr)
                ssim_values.append(ssim)
                output.write(json.dumps({
                    "frame_id": frame_id, "psnr": psnr, "ssim": ssim,
                    "mask_pixels": int(np.count_nonzero(reference_depth)),
                }, separators=(",", ":")) + "\n")
    return {
        "frames": len(psnr_values),
        "mean_psnr": float(np.mean(psnr_values)) if psnr_values else math.nan,
        "mean_ssim": float(np.mean(ssim_values)) if ssim_values else math.nan,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate exact replayed point frames from recorded Quest views")
    parser.add_argument("--packets", type=Path, required=True)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--presentations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splat-pixels", type=int, default=1)
    args = parser.parse_args(argv)
    summary = evaluate(args.packets, args.dataset_manifest, args.presentations, args.output,
                       splat_pixels=args.splat_pixels)
    summary_path = args.output.with_name(args.output.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
