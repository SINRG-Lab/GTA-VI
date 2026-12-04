"""Render calibrated full-scene RGB-D from the baked GTAVI performers and venue."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

from baselines.DeltaStream.orbitstream.converter import _read_visualization_ply
from baselines.DeltaStream.orbitstream.manifest import (
    CameraCalibration,
    DatasetManifest,
    ObjectSequence,
)

from .pipeline import resize_camera

LEVELS = ((512, 424), (384, 318), (320, 264), (256, 212), (192, 158), (128, 106))
MAX_DEPTH_MM = 40000


def make_rig():
    """Fixed world-space cameras. Camera coordinates are right, down, forward."""
    width, height = LEVELS[0]
    target = np.array([-1.5, 1.5, 5.0])
    focal = width / (2 * np.tan(np.radians(40)))
    cameras = []
    for index in range(10):
        angle = 2 * np.pi * index / 10
        eye = target + [16 * np.sin(angle), 1.8 + 0.9 * (index % 2), 16 * np.cos(angle)]
        forward = target - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 1, 0])
        right /= np.linalg.norm(right)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
        pose[:3, 3] = eye
        cameras.append(
            CameraCalibration(
                index, width, height, focal, focal, (width - 1) / 2, (height - 1) / 2, pose
            )
        )
    return cameras


def load_venue(path, transform):
    scene = trimesh.load(path, force="scene", process=False)
    parts = []
    for node in scene.graph.nodes_geometry:
        local, name = scene.graph[node]
        mesh = scene.geometry[name].copy()
        mesh.apply_transform(transform @ local)
        texture = np.array(mesh.visual.material.baseColorTexture.convert("RGB"))
        parts.append((mesh, RayMeshIntersector(mesh), texture))
    return parts


def render_venue(parts, camera):
    """Trace the static scene once per camera; return aligned nearest RGB and camera Z."""
    pose = np.asarray(camera.camera_to_world)
    yy, xx = np.indices((camera.height, camera.width))
    rays = (
        np.column_stack(
            (
                ((xx - camera.cx) / camera.fx).ravel(),
                ((yy - camera.cy) / camera.fy).ravel(),
                np.ones(xx.size),
            )
        )
        @ pose[:3, :3].T
    )
    origins = np.broadcast_to(pose[:3, 3], rays.shape)
    zbuf = np.full(xx.size, np.inf, np.float32)
    rgb = np.zeros((xx.size, 3), np.uint8)
    for mesh, intersector, texture in parts:
        faces, pixels, positions = intersector.intersects_id(
            origins, rays, multiple_hits=False, return_locations=True
        )
        z = (positions - origins[0]) @ pose[:3, 2]
        keep = (z > 0) & (z < zbuf[pixels])
        faces, pixels, positions = faces[keep], pixels[keep], positions[keep]
        if len(faces):
            bary = trimesh.triangles.points_to_barycentric(mesh.triangles[faces], positions)
            uv = (bary[:, :, None] * mesh.visual.uv[mesh.faces[faces]]).sum(axis=1) % 1
            h, w = texture.shape[:2]
            rgb[pixels] = texture[
                np.rint((1 - uv[:, 1]) * (h - 1)).astype(int),
                np.rint(uv[:, 0] * (w - 1)).astype(int),
            ]
            zbuf[pixels] = z[keep]
    return rgb, zbuf


def project_cloud(points, colors, camera, rgb, depth, owners, object_id):
    pose = np.asarray(camera.camera_to_world, np.float32)
    local = points @ pose[:3, :3] - pose[:3, 3] @ pose[:3, :3]
    z = local[:, 2]
    # The GTAVI ring surrounds all performers. Reject out-of-view projections.
    u = np.rint(local[:, 0] * camera.fx / np.maximum(z, 1e-4) + camera.cx).astype(np.int32)
    v = np.rint(local[:, 1] * camera.fy / np.maximum(z, 1e-4) + camera.cy).astype(np.int32)
    keep = (z > 0) & (u >= 0) & (v >= 0) & (u < camera.width) & (v < camera.height)
    pixels = v[keep] * camera.width + u[keep]
    z = z[keep]
    np.minimum.at(depth, pixels, z)
    visible = z == depth[pixels]
    rgb[pixels[visible]] = colors[keep][visible]
    owners[pixels[visible]] = object_id


def render_dataset(pcd, layout_path, output, workers):
    source = DatasetManifest.load(pcd / "level_1/manifest.json")
    layout = json.loads(layout_path.read_text())
    scene_names = {obj["name"] for obj in layout["objects"]}
    if scene_names != {obj.name for obj in source.objects} or source.master_loop_frames != 60:
        raise ValueError("GTAVI layout and point cloud sequences disagree")
    venue = layout["background"]
    parts = load_venue(layout_path.parent / venue["path"], np.array(venue["transform"]))
    cameras = make_rig()
    backgrounds = [render_venue(parts, cam) for cam in cameras]
    bounds = np.array(
        [mesh.bounds for mesh, _, _ in parts]
        + [[o.bounds_min, o.bounds_max] for o in source.objects]
    )
    sequence = ObjectSequence(
        0,
        "GTAVI",
        0,
        60,
        60,
        "frames/{object}/camera_{camera}/rgb_{frame:06d}.png",
        "frames/{object}/camera_{camera}/depth_{frame:06d}.png",
        tuple(bounds[:, 0].min(axis=0)),
        tuple(bounds[:, 1].max(axis=0)),
        tuple(cameras),
    )
    manifests = []
    for level, (w, h) in enumerate(LEVELS, 1):
        obj = replace(sequence, cameras=tuple(resize_camera(c, w, h) for c in cameras))
        manifest = DatasetManifest(
            (obj,),
            width=w,
            height=h,
            block_size=2,
            fps=source.fps,
            master_loop_frames=60,
            capture_scope="scene",
            pointcloud_format="",
            visualization_ply_format="",
        )
        folder = output / f"level_{level}"
        for c in cameras:
            rgb, _ = obj.image_paths(folder, 0, c.camera_id)
            rgb.parent.mkdir(parents=True, exist_ok=True)
        manifests.append((folder, manifest))

    def render_frame(frame):
        buffers = [(rgb.copy(), z.copy(), np.zeros(len(z), np.int16)) for rgb, z in backgrounds]
        for index, obj in enumerate(source.objects, 1):
            path = obj.combined_visualization_ply_path(pcd / "level_1", frame)
            xyz, colors, _ = _read_visualization_ply(path)
            for camera, (rgb, depth, owners) in zip(cameras, buffers):
                project_cloud(xyz, colors, camera, rgb, depth, owners, index)
        seen = set()
        for camera, (rgb, depth, owners) in zip(cameras, buffers):
            seen.update(np.unique(owners))
            depth = np.where(np.isfinite(depth), depth, 0).reshape(camera.height, camera.width)
            if depth.max() * 1000 > MAX_DEPTH_MM:
                raise ValueError("scene exceeds the encoded depth range")
            depth_mm = np.rint(depth * 1000).astype(np.uint16)
            bgr = cv2.cvtColor(rgb.reshape(camera.height, camera.width, 3), cv2.COLOR_RGB2BGR)
            for folder, manifest in manifests:
                size = (manifest.width, manifest.height)
                paths = manifest.objects[0].image_paths(folder, frame, camera.camera_id)
                for image, path in zip((bgr, depth_mm), paths):
                    # Use identical pixel centers for RGB and depth at occlusion boundaries.
                    resized = cv2.resize(image, size, interpolation=cv2.INTER_NEAREST_EXACT)
                    if not cv2.imwrite(str(path), resized, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                        raise OSError(path)
        if not set(range(1, len(source.objects) + 1)) <= seen:
            raise ValueError(
                f"one or more performers invisible throughout camera rig in frame {frame}"
            )

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for count, _ in enumerate(pool.map(render_frame, range(60)), 1):
            if count % 10 == 0:
                print(f"Rendered {count}/60 scene frames", flush=True)
    for folder, manifest in manifests:
        manifest.save(folder / "manifest.json")
    metadata = dict(
        capture_scope="scene",
        source_layout=str(layout_path.resolve()),
        source_pointclouds=str(pcd.resolve()),
        level_sizes=LEVELS,
        fps=source.fps,
        frames=60,
        max_depth_mm=MAX_DEPTH_MM,
        background=venue,
        objects=layout["objects"],
        camera_count=len(cameras),
        rgb="Synthetic virtual views of the textured venue and RGB-colored 2 mm UMA clouds",
        depth="Nearest visible surface along camera Z in millimetres, zero for empty pixels",
    )
    (output / "scene.json").write_text(json.dumps(metadata, indent=2) + "\n")


def build(pcd, layout_path, output, workers):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"RGB-D build directory must be empty: {output}")
    with tempfile.TemporaryDirectory(prefix=".rgbd-build-", dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        staging.mkdir()
        render_dataset(pcd, layout_path, staging, workers)
        staging.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pointcloud-root", type=Path, required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    build(args.pointcloud_root, args.layout, args.output, args.workers)
