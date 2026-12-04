"""Render RGB-only ORBIT training data from the first 30 mesh frames.

The output is organized so that every temporal mesh frame can be trained as an
independent Gaussian splat, while the object-level ``transforms.json`` can also
be consumed by a dynamic method that understands the added ``time`` field::

    OUTPUT/object_name/
      transforms.json
      frame_000001/
        transforms.json
        images/view_00.png ... view_07.png

Camera matrices in ``transform_matrix`` use the OpenGL/NeRF convention expected
by Nerfstudio and Instant-NGP (right, up, back). The source OpenCV camera-to-world
matrix (right, down, forward) is retained in ``camera_to_world_opencv``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .converter import (
    _atomic_bytes,
    _encode_png,
    _obj_bounds,
    _parse_gpu_ids,
    camera_ring,
    load_textured_mesh,
)
from .manifest import CameraCalibration


VIEW_COUNT = 8
FRAME_COUNT = 30


@dataclass(frozen=True)
class RenderOptions:
    output_dir: str
    width: int
    height: int
    supersample: int
    texture_filter: str
    png_compression: int
    view_batch_size: int
    overwrite: bool


_RENDERER = None
_OPTIONS: RenderOptions | None = None


def _init_worker(device_queue, options: RenderOptions) -> None:
    global _RENDERER, _OPTIONS
    from .gpu_renderer import CudaRgbdRenderer

    device_id = int(device_queue.get())
    _OPTIONS = options
    _RENDERER = CudaRgbdRenderer(
        device_id,
        options.width,
        options.height,
        texture_filter=options.texture_filter,
        supersample=options.supersample,
    )


def _image_path(
    output_dir: Path, object_name: str, source_frame: int, view_id: int
) -> Path:
    return (
        output_dir
        / object_name
        / f"frame_{source_frame:06d}"
        / "images"
        / f"view_{view_id:02d}.png"
    )


def _complete_image(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _write_rgb(path: Path, rgb: np.ndarray, compression: int) -> int:
    _atomic_bytes(path, _encode_png(rgb, compression, rgb=True))
    return path.stat().st_size


def _render_frame(job) -> dict[str, int | str]:
    spec, cameras, source_frame = job
    if _OPTIONS is None or _RENDERER is None:
        raise RuntimeError("RGB render worker was not initialized")
    output_dir = Path(_OPTIONS.output_dir)
    paths = tuple(
        _image_path(output_dir, spec.name, source_frame, camera.camera_id)
        for camera in cameras
    )
    if not _OPTIONS.overwrite and all(_complete_image(path) for path in paths):
        return {"object": spec.name, "rendered": 0, "skipped": 1, "bytes": 0}

    mesh = load_textured_mesh(Path(spec.obj_template % source_frame))
    bytes_written = 0
    for offset in range(0, len(cameras), _OPTIONS.view_batch_size):
        camera_batch = cameras[offset:offset + _OPTIONS.view_batch_size]
        images = _RENDERER.render_rgb(mesh, camera_batch)
        expected = (len(camera_batch), _OPTIONS.height, _OPTIONS.width, 3)
        if images.shape != expected:
            raise RuntimeError(f"unexpected RGB batch shape {images.shape}, expected {expected}")
        # Encode and release each small view batch before rasterizing the next
        # one. At the extreme preset this avoids retaining eight 4K images and
        # eight 8192x6144 raster buffers at the same time.
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(camera_batch)
        ) as writers:
            futures = [
                writers.submit(
                    _write_rgb,
                    paths[offset + index],
                    images[index],
                    _OPTIONS.png_compression,
                )
                for index in range(len(camera_batch))
            ]
            bytes_written += sum(future.result() for future in futures)
    return {
        "object": spec.name,
        "rendered": 1,
        "skipped": 0,
        "bytes": bytes_written,
    }


def _frame_paths(spec, frame_count: int = FRAME_COUNT) -> tuple[Path, ...]:
    count = min(frame_count, spec.n_frames)
    return tuple(
        Path(spec.obj_template % source_frame)
        for source_frame in range(spec.start_frame, spec.start_frame + count)
    )


def _training_bounds(specs, workers: int):
    """Find stable per-object bounds using only the frames being rendered."""
    groups = [_frame_paths(spec) for spec in specs]
    flat_paths = [str(path) for group in groups for path in group]
    if workers <= 1:
        values = list(map(_obj_bounds, flat_paths))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            values = list(
                pool.map(
                    _obj_bounds,
                    flat_paths,
                    chunksize=max(1, len(flat_paths) // (workers * 4)),
                )
            )
    bounds = []
    offset = 0
    for spec, group in zip(specs, groups):
        frame_bounds = values[offset:offset + len(group)]
        offset += len(group)
        lower = np.minimum.reduce([bound[0] for bound in frame_bounds])
        upper = np.maximum.reduce([bound[1] for bound in frame_bounds])
        if not np.isfinite(lower).all() or np.any(upper <= lower):
            raise ValueError(f"could not derive stable bounds for {spec.name}")
        bounds.append((lower, upper))
    return tuple(bounds)


def _opencv_to_opengl(camera: CameraCalibration) -> list[list[float]]:
    # OpenCV camera axes are +X right, +Y down, +Z forward. NeRF transforms use
    # +X right, +Y up, and look along -Z, so flip camera-local Y and Z.
    matrix = np.asarray(camera.camera_to_world, dtype=np.float64).copy()
    matrix[:3, 1:3] *= -1.0
    return [[float(value) for value in row] for row in matrix]


def _camera_json(camera: CameraCalibration) -> dict:
    return {
        "camera_model": "OPENCV",
        "fl_x": float(camera.fx),
        "fl_y": float(camera.fy),
        "cx": float(camera.cx),
        "cy": float(camera.cy),
        "w": camera.width,
        "h": camera.height,
        "camera_angle_x": 2.0 * math.atan(camera.width / (2.0 * camera.fx)),
        "camera_angle_y": 2.0 * math.atan(camera.height / (2.0 * camera.fy)),
        "k1": 0.0,
        "k2": 0.0,
        "p1": 0.0,
        "p2": 0.0,
    }


def _transform_entry(
    camera: CameraCalibration,
    file_path: str,
    source_frame: int,
    frame_index: int,
    frame_count: int,
) -> dict:
    return {
        "file_path": file_path,
        "transform_matrix": _opencv_to_opengl(camera),
        "camera_to_world_opencv": [list(row) for row in camera.camera_to_world],
        "view_id": camera.camera_id,
        "source_frame": source_frame,
        "frame_index": frame_index,
        "time": 0.0 if frame_count == 1 else frame_index / (frame_count - 1),
    }


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_bytes(path, (json.dumps(value, indent=2) + "\n").encode("utf-8"))


def _write_transforms(
    output_dir: Path,
    spec,
    cameras: tuple[CameraCalibration, ...],
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
) -> dict:
    count = min(FRAME_COUNT, spec.n_frames)
    base = {
        **_camera_json(cameras[0]),
        "coordinate_convention": "transform_matrix is OpenGL c2w; camera_to_world_opencv is OpenCV c2w",
        "view_count": VIEW_COUNT,
        "source_start_frame": spec.start_frame,
        "source_frame_count": count,
        "bounds_min": [float(value) for value in bounds_min],
        "bounds_max": [float(value) for value in bounds_max],
    }
    aggregate_frames = []
    for frame_index, source_frame in enumerate(
        range(spec.start_frame, spec.start_frame + count)
    ):
        frame_entries = []
        for camera in cameras:
            relative = f"./images/view_{camera.camera_id:02d}.png"
            frame_entries.append(
                _transform_entry(
                    camera, relative, source_frame, frame_index, count
                )
            )
            aggregate_frames.append(
                _transform_entry(
                    camera,
                    f"./frame_{source_frame:06d}/images/view_{camera.camera_id:02d}.png",
                    source_frame,
                    frame_index,
                    count,
                )
            )
        frame_document = {**base, "frames": frame_entries}
        _atomic_json(
            output_dir / spec.name / f"frame_{source_frame:06d}" / "transforms.json",
            frame_document,
        )
    _atomic_json(
        output_dir / spec.name / "transforms.json",
        {**base, "frames": aggregate_frames},
    )
    return {
        "name": spec.name,
        "path": f"{spec.name}/transforms.json",
        "source_start_frame": spec.start_frame,
        "source_frame_count": count,
        "views_per_frame": len(cameras),
    }


def render_dataset(
    output_dir: Path,
    specs: Iterable,
    *,
    width: int = 4096,
    height: int = 3072,
    horizontal_fov: float = 60.0,
    gpus: str = "all",
    bounds_workers: int | None = None,
    png_compression: int = 1,
    texture_filter: str = "linear",
    supersample: int = 2,
    view_batch_size: int = 1,
    overwrite: bool = False,
) -> None:
    specs = tuple(specs)
    if not specs:
        raise ValueError("at least one object is required")
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    if not 1.0 <= horizontal_fov < 179.0:
        raise ValueError("horizontal FOV must be in [1, 179) degrees")
    if not 0 <= png_compression <= 9:
        raise ValueError("PNG compression must be between 0 and 9")
    if supersample not in {1, 2, 4}:
        raise ValueError("supersample must be 1, 2, or 4")
    if view_batch_size <= 0 or view_batch_size > VIEW_COUNT:
        raise ValueError(f"view batch size must be between 1 and {VIEW_COUNT}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    bounds_workers = max(1, int(bounds_workers or min(16, os.cpu_count() or 4)))
    started = time.monotonic()
    print(
        f"bounds: scanning the first {FRAME_COUNT} frames of {len(specs)} object(s)",
        flush=True,
    )
    all_bounds = _training_bounds(specs, bounds_workers)
    calibrated = []
    jobs = []
    for spec, (bounds_min, bounds_max) in zip(specs, all_bounds):
        cameras = camera_ring(
            bounds_min,
            bounds_max,
            width,
            height,
            horizontal_fov,
            viewpoints=VIEW_COUNT,
        )
        count = min(FRAME_COUNT, spec.n_frames)
        for source_frame in range(spec.start_frame, spec.start_frame + count):
            image_dir = (
                output_dir / spec.name / f"frame_{source_frame:06d}" / "images"
            )
            image_dir.mkdir(parents=True, exist_ok=True)
            jobs.append((spec, cameras, source_frame))
        calibrated.append((spec, cameras, bounds_min, bounds_max))

    device_ids = _parse_gpu_ids(gpus)
    options = RenderOptions(
        str(output_dir.resolve()),
        width,
        height,
        supersample,
        texture_filter,
        png_compression,
        view_batch_size,
        overwrite,
    )
    context = mp.get_context("spawn")
    device_queue = context.Queue()
    for device_id in device_ids:
        device_queue.put(device_id)
    total = len(jobs)
    rendered = skipped = bytes_written = 0
    print(
        f"RGB render: GPUs={device_ids}, mesh_frames={total}, "
        f"images={total * VIEW_COUNT}, output={width}x{height}, "
        f"supersample={supersample}x, view_batch={view_batch_size}",
        flush=True,
    )
    try:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=len(device_ids),
            mp_context=context,
            initializer=_init_worker,
            initargs=(device_queue, options),
        ) as pool:
            futures = [pool.submit(_render_frame, job) for job in jobs]
            for completed, future in enumerate(
                concurrent.futures.as_completed(futures), start=1
            ):
                try:
                    result = future.result()
                except Exception:
                    for pending in futures:
                        pending.cancel()
                    raise RuntimeError(
                        "RGB render worker failed:\n" + traceback.format_exc()
                    )
                rendered += int(result["rendered"])
                skipped += int(result["skipped"])
                bytes_written += int(result["bytes"])
                print(
                    f"[{completed}/{total}] rendered={rendered}, resumed={skipped}, "
                    f"new_output={bytes_written / 1e9:.2f} GB",
                    flush=True,
                )
    finally:
        device_queue.close()

    objects = [
        _write_transforms(output_dir, spec, cameras, bounds_min, bounds_max)
        for spec, cameras, bounds_min, bounds_max in calibrated
    ]
    elapsed = time.monotonic() - started
    _atomic_json(
        output_dir / "dataset.json",
        {
            "format": "orbit-rgb-gaussian-training",
            "version": 1,
            "complete": rendered + skipped == total,
            "frame_limit": FRAME_COUNT,
            "views_per_frame": VIEW_COUNT,
            "width": width,
            "height": height,
            "horizontal_fov_degrees": horizontal_fov,
            "supersample": supersample,
            "view_batch_size": view_batch_size,
            "texture_filter": texture_filter,
            "background": "black",
            "contains_depth": False,
            "contains_pointclouds": False,
            "mesh_frames_rendered": rendered,
            "mesh_frames_resumed": skipped,
            "elapsed_seconds": elapsed,
            "objects": objects,
        },
    )
    print(
        f"complete: {total * VIEW_COUNT} RGB images represented in "
        f"{elapsed:.1f}s; camera metadata written to transforms.json",
        flush=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render eight high-resolution RGB training views for each of the "
            "first 30 ORBIT mesh frames; no depth maps or point clouds are written"
        )
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--objects", nargs="*", help="optional active object names")
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--height", type=int, default=3072)
    parser.add_argument("--horizontal-fov", type=float, default=60.0)
    parser.add_argument(
        "--gpus", default="all", help="comma-separated CUDA ids, or all (default)"
    )
    parser.add_argument(
        "--bounds-workers", type=int, help="CPU processes used by the bounds prepass"
    )
    parser.add_argument(
        "--png-compression",
        type=int,
        default=1,
        help="lossless PNG compression level (0 fastest, 9 smallest)",
    )
    parser.add_argument(
        "--texture-filter", choices=("nearest", "linear"), default="linear"
    )
    parser.add_argument("--supersample", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument(
        "--view-batch-size",
        type=int,
        default=1,
        help="views rasterized together per GPU (1 is safest for the 4K preset)",
    )
    parser.add_argument("--overwrite", action="store_true")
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
    render_dataset(
        args.output_dir,
        specs,
        width=args.width,
        height=args.height,
        horizontal_fov=args.horizontal_fov,
        gpus=args.gpus,
        bounds_workers=args.bounds_workers,
        png_compression=args.png_compression,
        texture_filter=args.texture_filter,
        supersample=args.supersample,
        view_batch_size=args.view_batch_size,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
