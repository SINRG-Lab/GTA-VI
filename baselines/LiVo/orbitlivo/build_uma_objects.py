"""Prepare one ten-view RGB-D sequence per UMA capture for all of its placed instances."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import re
import subprocess
import tempfile

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from baselines.DeltaStream.orbitstream.converter import _read_visualization_ply
from baselines.DeltaStream.orbitstream.manifest import CameraCalibration, DatasetManifest
from .pipeline import resize_camera

# Keep the portrait framing. The largest 4-column packed-depth video fits a 4K frame.
LEVELS = ((380, 720), (286, 540), (238, 450), (190, 360), (142, 270), (96, 180))


def capture_camera(view):
    extrinsic = np.eye(4)
    extrinsic[:3] = view["w2c_m"]
    k = np.asarray(view["K"])
    return CameraCalibration(
        view["camera"],
        view["width"],
        view["height"],
        k[0, 0],
        k[1, 1],
        k[0, 2],
        k[1, 2],
        np.linalg.inv(extrinsic),
    )


def select_cameras(views, points):
    """Choose ten distinct cameras at roughly equal azimuths with two elevation bands."""
    cameras = [capture_camera(v) for v in views if v["split"] == "train" and v["camera"] != 0]
    center = np.median(points, axis=0)
    costs = []
    azimuths = np.arange(10) * (2 * np.pi / 10)
    elevations = np.radians(np.tile([5, 25], 5))
    for camera in cameras:
        pose = np.asarray(camera.camera_to_world)
        offset = pose[:3, 3] - center
        azimuth = np.arctan2(offset[0], offset[2])
        elevation = np.arctan2(offset[1], np.hypot(offset[0], offset[2]))
        xyz = (points - pose[:3, 3]) @ pose[:3, :3]
        u = xyz[:, 0] * camera.fx / xyz[:, 2] + camera.cx
        v = xyz[:, 1] * camera.fy / xyz[:, 2] + camera.cy
        in_frame = (xyz[:, 2] > 0) & (u >= 0) & (v >= 0) & (u < camera.width) & (v < camera.height)
        bearing_error = np.angle(np.exp(1j * (azimuths - azimuth)))
        costs.append(
            bearing_error**2 + 0.4 * (elevations - elevation) ** 2 + 8 * (1 - in_frame.mean())
        )
    rows, cols = linear_sum_assignment(np.array(costs).T)
    return [cameras[i] for i in cols[np.argsort(rows)]]


def decode_clip(video, start, count, size, fmt, scratch):
    """Match display timestamps despite open GOPs and reordered UMA frames."""
    w, h = size
    channels = 3 if fmt == "bgr24" else 1
    path = scratch / (fmt + ".raw")
    for preroll in dict.fromkeys([12, 60, start]):
        vf = (
            f"settb=1/30,trim=start_pts={start}:end_pts={start+count},"
            f"scale={w}:{h}:flags=area,showinfo"
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-nostdin",
            "-hide_banner",
            "-nostats",
            "-loglevel",
            "info",
            "-copyts",
            "-ss",
            f"{max(0,start-preroll)/30:.9f}",
            "-threads",
            "2",
            "-noautorotate",
            "-i",
            str(video),
            "-filter_threads",
            "1",
            "-vf",
            vf,
            "-frames:v",
            str(count),
            "-fps_mode",
            "passthrough",
            "-threads",
            "1",
            "-pix_fmt",
            fmt,
            "-f",
            "rawvideo",
            str(path),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        pts = [int(n) for n in re.findall(rb"\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:", proc.stderr)]
        if (
            not proc.returncode
            and pts[:count] == list(range(start, start + count))
            and path.stat().st_size == w * h * count * channels
        ):
            shape = (count, h, w, 3) if channels == 3 else (count, h, w)
            return np.memmap(path, mode="r", dtype=np.uint8, shape=shape)
    raise RuntimeError(f"Could not decode the requested timestamps for {video}")


def render_depth(points, camera, foreground):
    pose = np.asarray(camera.camera_to_world, np.float32)
    xyz = points @ pose[:3, :3] - pose[:3, 3] @ pose[:3, :3]
    z = xyz[:, 2]
    u = np.rint(xyz[:, 0] * camera.fx / np.maximum(z, 1e-5) + camera.cx).astype(np.int32)
    v = np.rint(xyz[:, 1] * camera.fy / np.maximum(z, 1e-5) + camera.cy).astype(np.int32)
    valid = (z > 0) & (u >= 0) & (u < camera.width) & (v >= 0) & (v < camera.height)
    depth = np.full(camera.width * camera.height, np.inf, np.float32)
    np.minimum.at(depth, v[valid] * camera.width + u[valid], z[valid])
    depth = depth.reshape(camera.height, camera.width)
    # One-pixel splat only at empty samples; preserve direct front-surface hits.
    nearest = cv2.erode(depth, np.ones((3, 3), np.uint8))
    depth = np.where(np.isfinite(depth), depth, nearest)
    valid = foreground & np.isfinite(depth) & (depth < 6)
    return np.rint(np.where(valid, depth, 0) * 1000).astype(np.uint16)


def build(pcd, captures, layout_file, out, workers):
    cv2.setNumThreads(1)
    layout = json.loads(layout_file.read_text())
    placed = {o["name"]: o for o in layout["objects"]}
    src_root = pcd / "level_1"
    source = DatasetManifest.load(src_root / "manifest.json")
    assert {o.name for o in source.objects} == set(placed)
    by_name = {o.name: o for o in source.objects}
    subjects = sorted({o["subject"] for o in placed.values()})
    selected = {}
    jobs = []
    for subject in subjects:
        obj = by_name[subject]
        first = obj.source_start_frame
        capture = json.loads((captures / subject / f"{first:06d}" / "capture.json").read_text())
        transform = np.asarray(placed[subject]["source_to_world"])
        samples = []
        for offset in (0, 30, 59):
            xyz, _, _ = _read_visualization_ply(
                obj.combined_visualization_ply_path(src_root, offset)
            )
            samples.append((xyz[::150] - transform[:3, 3]) @ np.linalg.inv(transform[:3, :3]).T)
        cameras = select_cameras(capture["views"], np.concatenate(samples))
        selected[subject] = cameras
        print(subject, [cam.camera_id for cam in cameras], flush=True)
        for c in cameras:
            jobs.append((subject, c, obj, Path(capture["source"]), capture["local_frame"]))

    manifests = []
    for level, (w, h) in enumerate(LEVELS, 1):
        objects = []
        root = out / f"level_{level}"
        for obj in source.objects:
            instance = placed[obj.name]
            subject = instance["subject"]
            transform = np.asarray(instance["source_to_world"])
            cameras = tuple(
                replace(resize_camera(c, w, h), camera_to_world=transform @ c.camera_to_world)
                for c in selected[subject]
            )
            pattern = f"frames/{subject}/camera_{{camera}}/"
            objects.append(
                replace(
                    obj,
                    cameras=cameras,
                    rgb_pattern=pattern + "rgb_{frame:06d}.png",
                    depth_pattern=pattern + "depth_{frame:06d}.png",
                    combined_visualization_ply_pattern="",
                )
            )
            for c in cameras:
                (root / pattern.format(camera=c.camera_id)).mkdir(parents=True, exist_ok=True)
        manifests.append(
            DatasetManifest(
                tuple(objects),
                width=w,
                height=h,
                fps=30.0,
                block_size=2,
                master_loop_frames=60,
                cameras_per_object=10,
                pointcloud_format="",
                visualization_ply_format="",
            )
        )

    def build_camera(job):
        subject, camera, obj, raw, start = job
        stream = f"stream{camera.camera_id:03d}.mp4"
        count = obj.source_frame_count
        assert count == 60
        highest = next(o for o in manifests[0].objects if o.name == subject)
        scene_camera = next(c for c in highest.cameras if c.camera_id == camera.camera_id)
        covered = pixels = 0
        with tempfile.TemporaryDirectory() as tmp:
            colors = decode_clip(raw / stream, start, count, LEVELS[0], "bgr24", Path(tmp))
            masks = decode_clip(
                raw / "foregroundSegmentation" / stream, start, count, LEVELS[0], "gray", Path(tmp)
            )
            for offset in range(count):
                points, _, _ = _read_visualization_ply(
                    obj.combined_visualization_ply_path(src_root, offset)
                )
                fg = masks[offset] > 127
                depth = render_depth(points, scene_camera, fg)
                covered += np.count_nonzero(depth)
                pixels += np.count_nonzero(fg)
                if not depth.any():
                    raise ValueError(f"no valid depth for {subject} {stream} frame {offset}")
                # Area-resample only valid foreground colors to prevent background halos.
                valid = (depth != 0).astype(np.float32)
                color = colors[offset].copy()
                color[depth == 0] = 0
                for level, size in enumerate(LEVELS, 1):
                    rgb_path, depth_path = highest.image_paths(
                        out / f"level_{level}", offset, camera.camera_id
                    )
                    d = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST_EXACT)
                    if level == 1:
                        rgb = color
                    else:
                        weight = cv2.resize(valid, size, interpolation=cv2.INTER_AREA)
                        avg = cv2.resize(
                            color.astype(np.float32), size, interpolation=cv2.INTER_AREA
                        )
                        rgb = np.clip(
                            np.rint(avg / np.maximum(weight[:, :, None], 1e-8)), 0, 255
                        ).astype(np.uint8)
                        rgb[d == 0] = 0
                    for path, image in ((rgb_path, rgb), (depth_path, d)):
                        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                            raise OSError(path)
        return dict(
            subject=subject,
            camera=camera.camera_id,
            foreground_pixels=int(pixels),
            valid_depth_pixels=int(covered),
        )

    with ThreadPoolExecutor(workers) as pool:
        stats = []
        for result in pool.map(build_camera, jobs):
            stats.append(result)
            if len(stats) % 10 == 0:
                print("Completed camera sequences", len(stats), flush=True)
    for level, manifest in enumerate(manifests, 1):
        manifest.save(out / f"level_{level}/manifest.json")
    metadata = dict(
        capture_scope="object",
        frames=60,
        fps=30,
        levels=LEVELS,
        objects=layout["objects"],
        cameras={n: [c.camera_id for c in cams] for n, cams in selected.items()},
        held_out=0,
        source_pcd=str(pcd.resolve()),
        source_layout=str(layout_file.resolve()),
        depth="2 mm projected visual hull, camera-space Z in uint16 millimetres; zero is invalid",
        rgb="Recorded UMA RGB, masked by foreground and valid depth",
        coverage=stats,
        max_depth_mm=6000,
    )
    (out / "scene.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pointcloud-root", type=Path, required=True)
    p.add_argument(
        "--capture-root", type=Path, required=True, help="UMA per-frame capture metadata"
    )
    p.add_argument("--layout", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".uma-rgbd-") as tmp:
        staging = Path(tmp) / "dataset"
        build(args.pointcloud_root, args.capture_root, args.layout, staging, args.workers)
        staging.replace(args.output)
