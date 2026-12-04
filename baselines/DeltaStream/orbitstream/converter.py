from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import multiprocessing.util
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image
import trimesh

from .manifest import CameraCalibration, DatasetManifest, ObjectSequence
from .reconstruction import load_reconstructed_pointcloud as _load_pointcloud, unproject_rgbd


@dataclass(frozen=True)
class RenderMesh:
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray | None
    texture: np.ndarray | None
    vertex_colors: np.ndarray | None


def load_textured_mesh(path: Path) -> RenderMesh:
    loaded = trimesh.load(path, force="scene", process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [geometry for geometry in loaded.geometry.values() if isinstance(geometry, trimesh.Trimesh)]
        if len(meshes) != 1:
            # ORBIT frames are one textured OBJ. Refuse to silently discard
            # material/UV assignments on an unexpected multi-geometry frame.
            raise ValueError(f"expected one textured mesh in {path}, found {len(meshes)}")
        mesh = meshes[0]
    else:
        mesh = loaded
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"empty mesh: {path}")
    uv = getattr(mesh.visual, "uv", None)
    material = getattr(mesh.visual, "material", None)
    image = getattr(material, "image", None)
    texture = np.asarray(image.convert("RGB"), dtype=np.uint8) if image is not None else None
    colors = getattr(mesh.visual, "vertex_colors", None)
    vertex_colors = None
    if colors is not None and len(colors) == len(mesh.vertices):
        vertex_colors = np.asarray(colors, dtype=np.uint8)[:, :3]
    return RenderMesh(
        np.asarray(mesh.vertices, np.float64),
        np.asarray(mesh.faces, np.int64),
        None if uv is None else np.asarray(uv, np.float64),
        texture,
        vertex_colors,
    )


def camera_ring(
    bounds_min: Iterable[float],
    bounds_max: Iterable[float],
    width: int,
    height: int,
    horizontal_fov_degrees: float = 60.0,
    *,
    viewpoints: int = 4,
) -> tuple[CameraCalibration, ...]:
    if viewpoints <= 0:
        raise ValueError("viewpoints must be positive")
    lower = np.asarray(bounds_min, np.float64)
    upper = np.asarray(bounds_max, np.float64)
    center = (lower + upper) * 0.5
    extent = upper - lower
    hfov = math.radians(horizontal_fov_degrees)
    vfov = 2.0 * math.atan(math.tan(hfov / 2.0) * height / width)
    required = max(
        0.5 * max(extent[0], extent[2]) / math.tan(hfov / 2.0),
        0.5 * extent[1] / math.tan(vfov / 2.0),
    )
    radius = max(0.25, required * 1.25 + 0.5 * max(extent[0], extent[2]))
    fx = width / (2.0 * math.tan(hfov / 2.0))
    fy = fx
    calibrations = []
    world_up = np.asarray((0.0, 1.0, 0.0), np.float64)
    for camera_id in range(viewpoints):
        angle_degrees = 360.0 * camera_id / viewpoints
        angle = math.radians(angle_degrees)
        eye = center + np.asarray((math.cos(angle) * radius, 0.0, math.sin(angle) * radius))
        forward = center - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, world_up)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, 0] = right
        c2w[:3, 1] = down
        c2w[:3, 2] = forward
        c2w[:3, 3] = eye
        calibrations.append(
            CameraCalibration(
                camera_id,
                width,
                height,
                fx,
                fy,
                (width - 1) * 0.5,
                (height - 1) * 0.5,
                tuple(tuple(float(v) for v in row) for row in c2w),
            )
        )
    return tuple(calibrations)


def _sample_colors(mesh: RenderMesh, face: np.ndarray, barycentric: np.ndarray) -> np.ndarray:
    if mesh.uv is not None and mesh.texture is not None:
        uv = barycentric @ mesh.uv[face]
        texture_h, texture_w = mesh.texture.shape[:2]
        tx = np.clip(np.rint(uv[:, 0] * (texture_w - 1)), 0, texture_w - 1).astype(np.int64)
        ty = np.clip(np.rint((1.0 - uv[:, 1]) * (texture_h - 1)), 0, texture_h - 1).astype(np.int64)
        return mesh.texture[ty, tx]
    if mesh.vertex_colors is not None:
        return np.clip(np.rint(barycentric @ mesh.vertex_colors[face]), 0, 255).astype(np.uint8)
    return np.full((len(barycentric), 3), 255, dtype=np.uint8)


def render_rgbd(mesh: RenderMesh, camera: CameraCalibration) -> tuple[np.ndarray, np.ndarray]:
    """CPU z-buffer renderer used by the offline converter.

    It intentionally has no lighting: colors come directly from the source
    texture (or vertex color fallback), and untouched pixels stay black/zero.
    """
    c2w = np.asarray(camera.camera_to_world, np.float64)
    w2c = np.linalg.inv(c2w)
    homogeneous = np.column_stack((mesh.vertices, np.ones(len(mesh.vertices))))
    vertices = (homogeneous @ w2c.T)[:, :3]
    z = vertices[:, 2]
    projected = np.empty((len(vertices), 2), np.float64)
    projected[:, 0] = vertices[:, 0] / z * camera.fx + camera.cx
    projected[:, 1] = vertices[:, 1] / z * camera.fy + camera.cy
    zbuffer = np.full((camera.height, camera.width), np.inf, np.float64)
    rgb = np.zeros((camera.height, camera.width, 3), np.uint8)

    for face in mesh.faces:
        face_z = z[face]
        if np.any(face_z <= 1e-5):
            continue
        triangle = projected[face]
        x0 = max(0, int(math.floor(float(np.min(triangle[:, 0])))))
        x1 = min(camera.width - 1, int(math.ceil(float(np.max(triangle[:, 0])))))
        y0 = max(0, int(math.floor(float(np.min(triangle[:, 1])))))
        y1 = min(camera.height - 1, int(math.ceil(float(np.max(triangle[:, 1])))))
        if x1 < x0 or y1 < y0:
            continue
        a, b, c = triangle
        denominator = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(denominator) < 1e-12:
            continue
        xs, ys = np.meshgrid(
            np.arange(x0, x1 + 1, dtype=np.float64) + 0.5,
            np.arange(y0, y1 + 1, dtype=np.float64) + 0.5,
        )
        w0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / denominator
        w1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / denominator
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-8) & (w1 >= -1e-8) & (w2 >= -1e-8)
        if not inside.any():
            continue
        flat_y, flat_x = np.nonzero(inside)
        screen_y = flat_y + y0
        screen_x = flat_x + x0
        bary = np.column_stack((w0[inside], w1[inside], w2[inside]))
        inv_z = bary @ (1.0 / face_z)
        depth = 1.0 / inv_z
        visible = depth < zbuffer[screen_y, screen_x]
        if not visible.any():
            continue
        screen_y = screen_y[visible]
        screen_x = screen_x[visible]
        depth = depth[visible]
        # Perspective-correct attributes.
        corrected = bary[visible] * (1.0 / face_z)[None, :]
        corrected /= corrected.sum(axis=1, keepdims=True)
        zbuffer[screen_y, screen_x] = depth
        rgb[screen_y, screen_x] = _sample_colors(mesh, face, corrected)

    depth_mm_float = np.where(np.isfinite(zbuffer), np.rint(zbuffer * 1000.0), 0.0)
    if np.max(depth_mm_float, initial=0.0) > np.iinfo(np.uint16).max:
        raise ValueError("rendered metric depth exceeds uint16 millimetres")
    return rgb, depth_mm_float.astype(np.uint16)


def validate_render(
    mesh: RenderMesh,
    rgb: np.ndarray,
    depth: np.ndarray,
    camera: CameraCalibration,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    *,
    max_samples: int = 2000,
) -> dict[str, float]:
    cloud = unproject_rgbd(rgb, depth, camera.fx, camera.fy, camera.cx, camera.cy)
    if cloud.point_count == 0:
        raise ValueError(f"camera {camera.camera_id} produced an empty frame")
    if np.any(rgb[depth == 0] != 0):
        raise ValueError("RGB background must be black where metric depth is zero")
    c2w = np.asarray(camera.camera_to_world, np.float32)
    world = cloud.positions @ c2w[:3, :3].T + c2w[:3, 3]
    tolerance = max(0.003, float(np.linalg.norm(bounds_max - bounds_min)) * 0.005)
    if np.any(world < bounds_min - tolerance) or np.any(world > bounds_max + tolerance):
        raise ValueError("unprojected points fall outside sequence bounds")
    visible_colors = rgb[depth > 0]
    if visible_colors.size == 0:
        raise ValueError("depth has no corresponding colors")
    sample = world
    if len(sample) > max_samples:
        sample = sample[np.linspace(0, len(sample) - 1, max_samples).astype(np.int64)]
    reference = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    try:
        closest, distance, _ = trimesh.proximity.closest_point(reference, sample)
    except (ImportError, ModuleNotFoundError):
        closest, distance, _ = trimesh.proximity.closest_point_naive(reference, sample)
    del closest
    max_distance = float(np.max(distance, initial=0.0))
    if max_distance > tolerance * 2.0:
        raise ValueError(f"point-to-mesh distance {max_distance:.6f} m exceeds tolerance")
    return {
        "points": float(cloud.point_count),
        "coverage": float(np.count_nonzero(depth) / depth.size),
        "max_point_to_mesh_m": max_distance,
    }


def _obj_bounds(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read only OBJ position records, avoiding textures/material processing."""
    rows = []
    with Path(path).open("rb") as source:
        for line in source:
            if line.startswith(b"v "):
                rows.append(line[2:].strip())
    if not rows:
        raise ValueError(f"OBJ has no vertices: {path}")
    values = np.fromstring(b" ".join(rows).decode("ascii"), sep=" ", dtype=np.float64)
    if values.size % 3:
        raise ValueError(f"malformed OBJ vertex records: {path}")
    vertices = values.reshape((-1, 3))
    return vertices.min(axis=0), vertices.max(axis=0)


def _sequence_bounds(spec, workers: int) -> tuple[np.ndarray, np.ndarray]:
    paths = [str(Path(spec.obj_template % source_frame))
             for source_frame in range(spec.start_frame, spec.start_frame + spec.n_frames)]
    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    if workers <= 1:
        results = map(_obj_bounds, paths)
    else:
        pool = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
        results = pool.map(_obj_bounds, paths, chunksize=max(1, len(paths) // (workers * 4)))
    try:
        for frame_lower, frame_upper in results:
            lower = np.minimum(lower, frame_lower)
            upper = np.maximum(upper, frame_upper)
    finally:
        if workers > 1:
            pool.shutdown()
    if not np.isfinite(lower).all() or np.any(upper <= lower):
        raise ValueError(f"could not derive stable bounds for {spec.name}")
    return lower, upper


def _all_sequence_bounds(specs, workers: int) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Compute every sequence bound with one shared all-core worker pool."""
    groups = [
        [str(Path(spec.obj_template % frame))
         for frame in range(spec.start_frame, spec.start_frame + spec.n_frames)]
        for spec in specs
    ]
    flat_paths = [path for group in groups for path in group]
    if workers <= 1:
        results = list(map(_obj_bounds, flat_paths))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(
                _obj_bounds,
                flat_paths,
                chunksize=max(1, len(flat_paths) // (workers * 8)),
            ))
    bounds = []
    offset = 0
    for spec, group in zip(specs, groups):
        frame_bounds = results[offset:offset + len(group)]
        offset += len(group)
        lower = np.minimum.reduce([value[0] for value in frame_bounds])
        upper = np.maximum.reduce([value[1] for value in frame_bounds])
        if not np.isfinite(lower).all() or np.any(upper <= lower):
            raise ValueError(f"could not derive stable bounds for {spec.name}")
        bounds.append((lower, upper))
    return tuple(bounds)


@dataclass(frozen=True)
class ConversionOptions:
    output_dir: str
    width: int
    height: int
    texture_filter: str
    supersample: int
    png_compression: int
    mesh_loaders: int
    io_workers: int
    pending_frames: int
    overwrite: bool
    validate: bool


_GPU_RENDERER = None
_GPU_OPTIONS: ConversionOptions | None = None
_MESH_LOADER_POOL = None


def _shutdown_mesh_loader_pool() -> None:
    global _MESH_LOADER_POOL
    if _MESH_LOADER_POOL is not None:
        _MESH_LOADER_POOL.shutdown(wait=True, cancel_futures=True)
        _MESH_LOADER_POOL = None


def _init_gpu_worker(device_queue, options: ConversionOptions) -> None:
    global _GPU_RENDERER, _GPU_OPTIONS, _MESH_LOADER_POOL
    # Each spawned process consumes exactly one device and keeps its CUDA
    # context alive across every frame assigned to it.
    device_id = int(device_queue.get())
    from .gpu_renderer import CudaRgbdRenderer

    _GPU_OPTIONS = options
    # OBJ parsing and 2K PNG texture decode dominate steady-state conversion.
    # Spawn persistent CPU loaders (never fork a live CUDA process) and pass
    # packed NumPy arrays back to this GPU owner over multiprocessing pipes.
    _MESH_LOADER_POOL = concurrent.futures.ProcessPoolExecutor(
        max_workers=options.mesh_loaders,
        mp_context=mp.get_context("spawn"),
    )
    # multiprocessing runs non-negative Finalize callbacks before it joins
    # child processes.  Plain atexit callbacks run too late here and would
    # deadlock the outer GPU worker while its loader children await sentinels.
    multiprocessing.util.Finalize(
        None, _shutdown_mesh_loader_pool, exitpriority=10
    )
    _GPU_RENDERER = CudaRgbdRenderer(
        device_id,
        options.width,
        options.height,
        texture_filter=options.texture_filter,
        supersample=options.supersample,
    )


def _artifact_paths(output_dir: Path, object_name: str, camera_id: int,
                    source_frame: int) -> tuple[Path, Path, Path, Path]:
    frame_dir = output_dir / "frames" / object_name / f"camera_{camera_id}"
    return (
        frame_dir / f"rgb_{source_frame:06d}.png",
        frame_dir / f"depth_{source_frame:06d}.png",
        frame_dir / f"points_{source_frame:06d}.npz",
        frame_dir / f"points_{source_frame:06d}.ply",
    )


def _combined_ply_path(output_dir: Path, object_name: str, source_frame: int) -> Path:
    return (
        output_dir / "frames" / object_name / "combined"
        / f"points_{source_frame:06d}.ply"
    )


def _complete_artifacts(paths: tuple[Path, ...]) -> bool:
    for path in paths:
        if not path.is_file() or path.stat().st_size <= 0:
            return False
        if path.suffix == ".ply":
            with path.open("rb") as source:
                header = source.read(1024)
            if b"property float nx\n" not in header:
                return False
    return True


def _atomic_bytes(path: Path, data: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as output:
        output.write(data)
    os.replace(temporary, path)


def _encode_binary_ply(
    positions: np.ndarray,
    colors: np.ndarray,
    *,
    normals: np.ndarray | None = None,
    comment: str = "ORBIT world-space camera view",
) -> bytes:
    """Encode a MeshLab-compatible colored point cloud without precision loss."""
    positions = np.ascontiguousarray(positions, dtype=np.float32)
    colors = np.ascontiguousarray(colors, dtype=np.uint8)
    if positions.ndim != 2 or positions.shape[1] != 3 or colors.shape != positions.shape:
        raise ValueError("PLY positions/colors must both have shape (N, 3)")
    if normals is None:
        normals = np.zeros_like(positions)
    normals = np.ascontiguousarray(normals, dtype=np.float32)
    if normals.shape != positions.shape or not np.isfinite(normals).all():
        raise ValueError("PLY normals must have shape (N, 3) and be finite")
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"comment {comment}\n"
        f"element vertex {len(positions)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    packed = np.empty(
        len(positions),
        dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
               ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
               ("r", "u1"), ("g", "u1"), ("b", "u1")],
    )
    for index, name in enumerate(("x", "y", "z")):
        packed[name] = positions[:, index]
    for index, name in enumerate(("r", "g", "b")):
        packed[name] = colors[:, index]
    for index, name in enumerate(("nx", "ny", "nz")):
        packed[name] = normals[:, index]
    return header + packed.tobytes()


def _encode_png(image: np.ndarray, compression: int, *, rgb: bool) -> bytes:
    source = np.ascontiguousarray(image[..., ::-1] if rgb else image)
    ok, encoded = cv2.imencode(
        ".png", source, [cv2.IMWRITE_PNG_COMPRESSION, int(compression)]
    )
    if not ok:
        raise RuntimeError("OpenCV failed to encode lossless PNG")
    return encoded.tobytes()


def _write_camera_artifacts(
    paths: tuple[Path, Path, Path, Path],
    rgb: np.ndarray,
    depth: np.ndarray,
    camera: CameraCalibration,
    source_frame: int,
    compression: int,
    normals_world_image: np.ndarray,
) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
    rgb_path, depth_path, points_path, ply_path = paths
    _atomic_bytes(rgb_path, _encode_png(rgb, compression, rgb=True))
    _atomic_bytes(depth_path, _encode_png(depth, compression, rgb=False))

    cloud = unproject_rgbd(rgb, depth, camera.fx, camera.fy, camera.cx, camera.cy)
    pixels = np.flatnonzero(depth).astype(np.uint32, copy=False)
    if cloud.point_count != len(pixels):
        raise RuntimeError("point/pixel correspondence changed during reconstruction")
    temporary = points_path.with_name(f".{points_path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as output:
        # np.savez is ZIP_STORED rather than lossy or compressed: it preserves
        # float32 XYZ and uint8 RGB exactly while remaining self-describing.
        np.savez(
            output,
            positions=cloud.positions,
            colors=cloud.colors,
            pixels=pixels,
            width=np.asarray(camera.width, np.uint16),
            height=np.asarray(camera.height, np.uint16),
            camera_id=np.asarray(camera.camera_id, np.uint16),
            source_frame=np.asarray(source_frame, np.uint32),
        )
    os.replace(temporary, points_path)
    camera_to_world = np.asarray(camera.camera_to_world, dtype=np.float32)
    world_positions = (
        cloud.positions @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]
    )
    world_normals = np.ascontiguousarray(normals_world_image[depth > 0], np.float32)
    _atomic_bytes(
        ply_path,
        _encode_binary_ply(world_positions, cloud.colors, normals=world_normals),
    )
    return (
        cloud.point_count,
        sum(path.stat().st_size for path in paths),
        world_positions,
        cloud.colors,
        world_normals,
    )


def _write_combined_ply(path: Path, camera_futures) -> tuple[int, int, None, None, None]:
    camera_results = [future.result() for future in camera_futures]
    positions = np.concatenate([result[2] for result in camera_results], axis=0)
    colors = np.concatenate([result[3] for result in camera_results], axis=0)
    normals = np.concatenate([result[4] for result in camera_results], axis=0)
    _atomic_bytes(
        path,
        _encode_binary_ply(
            positions,
            colors,
            normals=normals,
            comment="ORBIT combined four-camera world-space point cloud",
        ),
    )
    # The points were already counted by the four camera artifact writers.
    return 0, path.stat().st_size, None, None, None


def _read_visualization_ply(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with path.open("rb") as source:
        header_lines = []
        while True:
            line = source.readline()
            if not line:
                raise ValueError(f"truncated PLY header: {path}")
            header_lines.append(line)
            if line == b"end_header\n":
                break
        header = b"".join(header_lines)
        if b"format binary_little_endian 1.0\n" not in header:
            raise ValueError(f"unsupported visualization PLY encoding: {path}")
        vertex_line = next(
            (line for line in header_lines if line.startswith(b"element vertex ")), None
        )
        if vertex_line is None or b"property float nx\n" not in header:
            raise ValueError(f"visualization PLY lacks vertices or normals: {path}")
        count = int(vertex_line.split()[2])
        dtype = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
            ("r", "u1"), ("g", "u1"), ("b", "u1"),
        ])
        packed = np.frombuffer(source.read(), dtype=dtype, count=count)
    if len(packed) != count:
        raise ValueError(f"truncated visualization PLY payload: {path}")
    positions = np.column_stack([packed[name] for name in ("x", "y", "z")])
    normals = np.column_stack([packed[name] for name in ("nx", "ny", "nz")])
    colors = np.column_stack([packed[name] for name in ("r", "g", "b")])
    return positions, colors, normals


def _write_combined_from_camera_plys(
    output_dir: Path,
    object_name: str,
    source_frame: int,
    cameras: tuple[CameraCalibration, ...],
) -> tuple[int, int, None, None, None]:
    """Create a missing combined PLY without rerendering completed cameras."""
    world_positions = []
    colors = []
    normals = []
    for camera in cameras:
        ply_path = _artifact_paths(
            output_dir, object_name, camera.camera_id, source_frame
        )[3]
        camera_positions, camera_colors, camera_normals = _read_visualization_ply(ply_path)
        world_positions.append(camera_positions)
        colors.append(camera_colors)
        normals.append(camera_normals)
    path = _combined_ply_path(output_dir, object_name, source_frame)
    _atomic_bytes(
        path,
        _encode_binary_ply(
            np.concatenate(world_positions, axis=0),
            np.concatenate(colors, axis=0),
            normals=np.concatenate(normals, axis=0),
            comment="ORBIT combined four-camera world-space point cloud",
        ),
    )
    return 0, path.stat().st_size, None, None, None


def load_reconstructed_pointcloud(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a converter point cloud without changing its packed precision."""
    cloud, pixels = _load_pointcloud(path)
    return cloud.positions, cloud.colors, pixels


def _drain_frame_writes(pending) -> tuple[int, int]:
    points = bytes_written = 0
    futures = pending.pop(0)
    for future in futures:
        camera_points, camera_bytes, _, _, _ = future.result()
        points += camera_points
        bytes_written += camera_bytes
    return points, bytes_written


def _convert_gpu_chunk(job) -> dict:
    spec, object_id, cameras, bounds_min, bounds_max, source_frames = job
    options = _GPU_OPTIONS
    renderer = _GPU_RENDERER
    loader = _MESH_LOADER_POOL
    if options is None or renderer is None or loader is None:
        raise RuntimeError("GPU worker was not initialized")
    output_dir = Path(options.output_dir)
    rendered = points = bytes_written = 0
    render_seconds = load_seconds = 0.0
    pending = []
    started = time.monotonic()
    work_frames = []
    combine_only_frames = []
    for source_frame in source_frames:
        paths = tuple(
            _artifact_paths(output_dir, spec.name, camera.camera_id, source_frame)
            for camera in cameras
        )
        if not options.overwrite and all(_complete_artifacts(value) for value in paths):
            combined = _combined_ply_path(
                output_dir, spec.name, source_frame
            )
            if _complete_artifacts((combined,)):
                continue
            combine_only_frames.append(source_frame)
            continue
        work_frames.append(source_frame)
    skipped = len(source_frames) - len(work_frames)
    if not work_frames and not combine_only_frames:
        return {
            "object": spec.name,
            "object_id": object_id,
            "rendered_frames": 0,
            "skipped_frames": skipped,
            "camera_frames": 0,
            "points": 0,
            "bytes": 0,
            "load_seconds": 0.0,
            "render_seconds": 0.0,
            "wall_seconds": time.monotonic() - started,
        }
    with concurrent.futures.ThreadPoolExecutor(max_workers=options.io_workers) as writers:
        # Texture decode and most NumPy/trimesh parsing release the GIL.  Load
        # the bounded chunk concurrently so both the GPU and storage writers
        # stay busy instead of waiting on a serial PNG decode every frame.
        load_futures = [
            loader.submit(load_textured_mesh, Path(spec.obj_template % source_frame))
            for source_frame in work_frames
        ]
        for source_frame in combine_only_frames:
            pending.append([writers.submit(
                _write_combined_from_camera_plys,
                output_dir,
                spec.name,
                source_frame,
                cameras,
            )])
            while len(pending) >= options.pending_frames:
                frame_points, frame_bytes = _drain_frame_writes(pending)
                points += frame_points
                bytes_written += frame_bytes
        for frame_index, source_frame in enumerate(work_frames):
            all_paths = tuple(
                _artifact_paths(output_dir, spec.name, camera.camera_id, source_frame)
                for camera in cameras
            )
            combined_path = _combined_ply_path(output_dir, spec.name, source_frame)
            load_started = time.monotonic()
            mesh = load_futures[frame_index].result()
            load_seconds += time.monotonic() - load_started
            render_started = time.monotonic()
            result = renderer.render(mesh, cameras)
            render_seconds += time.monotonic() - render_started
            if options.validate and source_frame == spec.start_frame:
                for camera_index, camera in enumerate(cameras):
                    validate_render(
                        mesh,
                        result.rgb[camera_index],
                        result.depth_mm[camera_index],
                        camera,
                        np.asarray(bounds_min, np.float64),
                        np.asarray(bounds_max, np.float64),
                    )
            # Render the next frame before waiting for older PNG/NPZ writes,
            # bounded by pending_frames to cap host RAM.
            while len(pending) >= options.pending_frames:
                frame_points, frame_bytes = _drain_frame_writes(pending)
                points += frame_points
                bytes_written += frame_bytes
            camera_futures = [
                writers.submit(
                    _write_camera_artifacts,
                    all_paths[camera_index],
                    result.rgb[camera_index],
                    result.depth_mm[camera_index],
                    camera,
                    source_frame,
                    options.png_compression,
                    result.normals_world[camera_index],
                )
                for camera_index, camera in enumerate(cameras)
            ]
            combined_future = writers.submit(
                _write_combined_ply, combined_path, camera_futures
            )
            pending.append(camera_futures + [combined_future])
            rendered += 1
        while pending:
            frame_points, frame_bytes = _drain_frame_writes(pending)
            points += frame_points
            bytes_written += frame_bytes
    return {
        "object": spec.name,
        "object_id": object_id,
        "rendered_frames": rendered,
        "skipped_frames": skipped,
        "camera_frames": rendered * len(cameras),
        "points": points,
        "bytes": bytes_written,
        "load_seconds": load_seconds,
        "render_seconds": render_seconds,
        "wall_seconds": time.monotonic() - started,
    }


def _convert_gpu_jobs(jobs) -> dict:
    """Run one deterministic partition and close its nested CPU pool cleanly."""
    totals = {
        "rendered_frames": 0,
        "skipped_frames": 0,
        "camera_frames": 0,
        "points": 0,
        "bytes": 0,
        "load_seconds": 0.0,
        "render_seconds": 0.0,
        "wall_seconds": 0.0,
    }
    try:
        for job in jobs:
            result = _convert_gpu_chunk(job)
            for key in totals:
                totals[key] += result[key]
        return totals
    finally:
        # This must happen while the outer worker is still executing Python.
        # Waiting until process teardown causes multiprocessing to join loader
        # children before ProcessPoolExecutor can send their sentinels.
        _shutdown_mesh_loader_pool()


def _parse_gpu_ids(value: str) -> list[int]:
    import torch

    count = torch.cuda.device_count()
    if value.strip().lower() == "all":
        ids = list(range(count))
    else:
        ids = [int(item) for item in value.split(",") if item.strip()]
    if not ids:
        raise RuntimeError("no CUDA devices selected or visible")
    if len(set(ids)) != len(ids) or any(device < 0 or device >= count for device in ids):
        raise ValueError(f"invalid CUDA device list {ids}; {count} device(s) visible")
    if not os.environ.get("TORCH_CUDA_ARCH_LIST"):
        os.environ["TORCH_CUDA_ARCH_LIST"] = ";".join(
            sorted({".".join(map(str, torch.cuda.get_device_capability(device)))
                    for device in ids})
        )
    return ids


def _prepare_sequences(output_dir: Path, specs, width: int, height: int,
                       fps: float, bounds_workers: int):
    sequences = []
    calibrated = []
    bounds_started = time.monotonic()
    all_bounds = _all_sequence_bounds(specs, bounds_workers)
    print(
        f"bounds: {sum(spec.n_frames for spec in specs)} mesh frames in "
        f"{time.monotonic() - bounds_started:.1f}s with {bounds_workers} workers",
        flush=True,
    )
    for object_id, (spec, (bounds_min, bounds_max)) in enumerate(zip(specs, all_bounds)):
        cameras = camera_ring(bounds_min, bounds_max, width, height)
        for camera in cameras:
            (output_dir / "frames" / spec.name / f"camera_{camera.camera_id}").mkdir(
                parents=True, exist_ok=True
            )
        (output_dir / "frames" / spec.name / "combined").mkdir(
            parents=True, exist_ok=True
        )
        sequences.append(
            ObjectSequence(
                object_id=object_id,
                name=spec.name,
                source_start_frame=spec.start_frame,
                source_frame_count=spec.n_frames,
                master_loop_frames=600,
                rgb_pattern=f"frames/{spec.name}/camera_{{camera}}/rgb_{{frame:06d}}.png",
                depth_pattern=f"frames/{spec.name}/camera_{{camera}}/depth_{{frame:06d}}.png",
                pointcloud_pattern=(
                    f"frames/{spec.name}/camera_{{camera}}/points_{{frame:06d}}.npz"
                ),
                visualization_ply_pattern=(
                    f"frames/{spec.name}/camera_{{camera}}/points_{{frame:06d}}.ply"
                ),
                combined_visualization_ply_pattern=(
                    f"frames/{spec.name}/combined/points_{{frame:06d}}.ply"
                ),
                bounds_min=tuple(float(v) for v in bounds_min),
                bounds_max=tuple(float(v) for v in bounds_max),
                cameras=cameras,
            )
        )
        calibrated.append((object_id, spec, cameras, tuple(bounds_min), tuple(bounds_max)))
    manifest = DatasetManifest(tuple(sequences), width, height, fps)
    manifest.save(output_dir / "manifest.json")
    return manifest, calibrated


def convert_dataset(
    output_dir: Path,
    specs: Iterable,
    *,
    width: int = 640,
    height: int = 480,
    fps: float = 30.0,
    validate: bool = True,
    backend: str = "cuda",
    gpus: str = "all",
    bounds_workers: int | None = None,
    chunk_frames: int = 8,
    mesh_loaders_per_gpu: int = 4,
    io_workers_per_gpu: int = 8,
    pending_frames: int = 4,
    png_compression: int = 1,
    texture_filter: str = "linear",
    supersample: int = 1,
    overwrite: bool = False,
) -> DatasetManifest:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = tuple(specs)
    if backend != "cuda":
        raise ValueError("the production converter currently requires --backend cuda")
    bounds_workers = max(1, int(bounds_workers or min(16, os.cpu_count() or 4)))
    if not 0 <= png_compression <= 9:
        raise ValueError("PNG compression must be between 0 and 9")
    if (chunk_frames <= 0 or mesh_loaders_per_gpu <= 0
            or io_workers_per_gpu <= 0 or pending_frames <= 0):
        raise ValueError("chunk/loader/I/O/pending worker settings must be positive")
    device_ids = _parse_gpu_ids(gpus)
    started = time.monotonic()
    manifest, calibrated = _prepare_sequences(
        output_dir, specs, width, height, fps, bounds_workers
    )
    options = ConversionOptions(
        str(output_dir.resolve()), width, height, texture_filter, supersample,
        png_compression, mesh_loaders_per_gpu, io_workers_per_gpu, pending_frames,
        overwrite, validate,
    )
    jobs = []
    for object_id, spec, cameras, bounds_min, bounds_max in calibrated:
        frames = list(range(spec.start_frame, spec.start_frame + spec.n_frames))
        jobs.extend(
            (spec, object_id, cameras, bounds_min, bounds_max,
             tuple(frames[offset:offset + chunk_frames]))
            for offset in range(0, len(frames), chunk_frames)
        )
    total_source_frames = sum(spec.n_frames for spec in specs)
    completed_source_frames = rendered_frames = skipped_frames = 0
    camera_frames = points = bytes_written = 0
    aggregate_load_seconds = aggregate_render_seconds = aggregate_worker_seconds = 0.0
    context = mp.get_context("spawn")
    device_queue = context.Queue()
    for device_id in device_ids:
        device_queue.put(device_id)
    print(
        f"CUDA conversion: GPUs={device_ids}, source_frames={total_source_frames}, "
        f"camera_frames={total_source_frames * 4}, chunks={len(jobs)}",
        flush=True,
    )
    try:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=len(device_ids),
            mp_context=context,
            initializer=_init_gpu_worker,
            initargs=(device_queue, options),
        ) as pool:
            partitions = [
                tuple(jobs[index::len(device_ids)])
                for index in range(len(device_ids))
                if jobs[index::len(device_ids)]
            ]
            futures = [pool.submit(_convert_gpu_jobs, partition) for partition in partitions]
            for future in concurrent.futures.as_completed(futures):
                try:
                    result = future.result()
                except Exception:
                    for pending in futures:
                        pending.cancel()
                    raise RuntimeError(
                        "GPU conversion worker failed:\n" + traceback.format_exc()
                    )
                rendered_frames += result["rendered_frames"]
                skipped_frames += result["skipped_frames"]
                completed_source_frames += (
                    result["rendered_frames"] + result["skipped_frames"]
                )
                camera_frames += result["camera_frames"]
                points += result["points"]
                bytes_written += result["bytes"]
                aggregate_load_seconds += result["load_seconds"]
                aggregate_render_seconds += result["render_seconds"]
                aggregate_worker_seconds += result["wall_seconds"]
                elapsed = time.monotonic() - started
                print(
                    f"[{completed_source_frames}/{total_source_frames}] "
                    f"{completed_source_frames / max(elapsed, 1e-9):.2f} source fps, "
                    f"rendered={rendered_frames}, resumed={skipped_frames}, "
                    f"output={bytes_written / 1e9:.2f} GB",
                    flush=True,
                )
    finally:
        device_queue.close()
    elapsed = time.monotonic() - started
    conversion = {
        "complete": completed_source_frames == total_source_frames,
        "backend": "nvdiffrast-cuda",
        "gpus": device_ids,
        "texture_filter": texture_filter,
        "supersample": supersample,
        "bounds_workers": bounds_workers,
        "mesh_loaders_per_gpu": mesh_loaders_per_gpu,
        "io_workers_per_gpu": io_workers_per_gpu,
        "pending_frames_per_gpu": pending_frames,
        "png_compression": png_compression,
        "width": width,
        "height": height,
        "source_frames": total_source_frames,
        "camera_frames_written": camera_frames,
        "source_frames_rendered": rendered_frames,
        "source_frames_resumed": skipped_frames,
        "reconstructed_points": points,
        "new_output_bytes": bytes_written,
        "aggregate_mesh_wait_seconds": aggregate_load_seconds,
        "aggregate_gpu_render_seconds": aggregate_render_seconds,
        "aggregate_worker_seconds": aggregate_worker_seconds,
        "elapsed_seconds": elapsed,
        "achieved_source_fps": total_source_frames / max(elapsed, 1e-9),
        "achieved_camera_fps": total_source_frames * 4 / max(elapsed, 1e-9),
        "lossless_outputs": True,
    }
    (output_dir / "conversion.json").write_text(
        json.dumps(conversion, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render the active ORBIT meshes as four stable RGB-D streams per object")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--objects", nargs="*", help="optional active object names")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--backend", choices=("cuda",), default="cuda")
    parser.add_argument("--gpus", default="all",
                        help="comma-separated CUDA ids, or all (default)")
    parser.add_argument("--bounds-workers", type=int,
                        help="CPU processes used by the sequence-bounds prepass")
    parser.add_argument("--chunk-frames", type=int, default=8)
    parser.add_argument("--mesh-loaders-per-gpu", type=int, default=4)
    parser.add_argument("--io-workers-per-gpu", type=int, default=8)
    parser.add_argument("--pending-frames", type=int, default=4,
                        help="maximum rendered frames awaiting disk writes per GPU")
    parser.add_argument("--png-compression", type=int, default=1,
                        help="lossless PNG compression level (0 fastest, 9 smallest)")
    parser.add_argument("--texture-filter", choices=("nearest", "linear"), default="linear")
    parser.add_argument("--supersample", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-validate", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from vstream import config

    requested = set(args.objects or [])
    specs = [spec for spec in config.OBJECTS if not requested or spec.name in requested]
    missing = requested - {spec.name for spec in specs}
    if missing:
        print(f"unknown or disabled objects: {', '.join(sorted(missing))}", file=sys.stderr)
        return 2
    manifest = convert_dataset(
        args.output_dir,
        specs,
        width=args.width,
        height=args.height,
        fps=args.fps,
        validate=not args.no_validate,
        backend=args.backend,
        gpus=args.gpus,
        bounds_workers=args.bounds_workers,
        chunk_frames=args.chunk_frames,
        mesh_loaders_per_gpu=args.mesh_loaders_per_gpu,
        io_workers_per_gpu=args.io_workers_per_gpu,
        pending_frames=args.pending_frames,
        png_compression=args.png_compression,
        texture_filter=args.texture_filter,
        supersample=args.supersample,
        overwrite=args.overwrite,
    )
    print(
        f"wrote {manifest.stream_count} streams for {len(manifest.objects)} objects; "
        f"calibration={manifest.calibration_hash}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
