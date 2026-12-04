"""Export a prepared Vega sequence to the compact Quest playback format.

The research bitstream stores PyTorch tensors and tiny-cuda neural colour
tables.  Neither representation is directly consumable by Unity.  This
exporter reconstructs each prepared frame, samples a view-independent colour
from the original calibrated ORBIT images, and quantizes the Gaussian
attributes into five uint32 words per splat.  The Quest still projects the
full anisotropic Gaussian from its live stereo viewpoint; only the neural
view-dependent colour lookup is approximated.

The default and maximum frame count are both 30.  This is intentionally an
offline-evaluation asset path, not a user-study media path.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch
from PIL import Image


QUEST_FORMAT_VERSION = 1
QUEST_FRAME_LIMIT = 30
SCALE_LOG_MIN = -12.0
SCALE_LOG_MAX = 2.0
HEADER = struct.Struct("<4sHHII6fQ")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sigmoid(value: np.ndarray) -> np.ndarray:
    value = np.clip(value, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-value))


def pack_splats(xyz: np.ndarray, scale_raw: np.ndarray, rotation: np.ndarray,
                opacity_raw: np.ndarray, colors: np.ndarray,
                bounds_min: np.ndarray, bounds_max: np.ndarray) -> np.ndarray:
    """Return the five-word little-endian Quest record for every Gaussian."""
    n = len(xyz)
    if any(len(value) != n for value in (scale_raw, rotation, opacity_raw, colors)):
        raise ValueError("Gaussian attribute lengths differ")
    extent = np.maximum(bounds_max - bounds_min, 1e-8)
    position = np.rint(np.clip((xyz - bounds_min) / extent, 0, 1) * 65535).astype(np.uint32)
    scale = np.rint(np.clip((scale_raw - SCALE_LOG_MIN)
                            / (SCALE_LOG_MAX - SCALE_LOG_MIN), 0, 1) * 255).astype(np.uint32)
    norm = np.linalg.norm(rotation, axis=1, keepdims=True)
    rotation = rotation / np.maximum(norm, 1e-8)
    quaternion = np.rint(np.clip(rotation, -1, 1) * 127).astype(np.int8).view(np.uint8)
    rgba = np.rint(np.clip(colors, 0, 1) * 255).astype(np.uint32)
    alpha = np.rint(_sigmoid(opacity_raw.reshape(-1)) * 255).astype(np.uint32)

    words = np.empty((n, 5), dtype="<u4")
    words[:, 0] = position[:, 0] | position[:, 1] << 16
    words[:, 1] = position[:, 2] | scale[:, 0] << 16 | scale[:, 1] << 24
    words[:, 2] = (scale[:, 2] | quaternion[:, 0].astype(np.uint32) << 8
                   | quaternion[:, 1].astype(np.uint32) << 16
                   | quaternion[:, 2].astype(np.uint32) << 24)
    words[:, 3] = (quaternion[:, 3].astype(np.uint32) | rgba[:, 0] << 8
                   | rgba[:, 1] << 16 | rgba[:, 2] << 24)
    words[:, 4] = alpha
    return words


def unpack_splats(words: np.ndarray, bounds_min: np.ndarray,
                  bounds_max: np.ndarray) -> tuple[np.ndarray, ...]:
    """Reference decoder used by tests and format-validation tools."""
    words = np.asarray(words, dtype="<u4").reshape(-1, 5)
    u16 = np.stack((words[:, 0] & 0xffff, words[:, 0] >> 16,
                    words[:, 1] & 0xffff), axis=1).astype(np.float32)
    xyz = bounds_min + u16 / 65535.0 * (bounds_max - bounds_min)
    scale_byte = np.stack((words[:, 1] >> 16 & 255, words[:, 1] >> 24,
                           words[:, 2] & 255), axis=1).astype(np.float32)
    scale_raw = SCALE_LOG_MIN + scale_byte / 255.0 * (SCALE_LOG_MAX - SCALE_LOG_MIN)
    qbytes = np.stack((words[:, 2] >> 8 & 255, words[:, 2] >> 16 & 255,
                       words[:, 2] >> 24, words[:, 3] & 255), axis=1).astype(np.uint8)
    rotation = qbytes.view(np.int8).astype(np.float32) / 127.0
    rotation /= np.maximum(np.linalg.norm(rotation, axis=1, keepdims=True), 1e-8)
    colors = np.stack((words[:, 3] >> 8 & 255, words[:, 3] >> 16 & 255,
                       words[:, 3] >> 24), axis=1).astype(np.float32) / 255.0
    opacity = (words[:, 4] & 255).astype(np.float32) / 255.0
    return xyz, scale_raw, rotation, opacity, colors


def _frame_entries(dataset_root: Path, name: str, frame_index: int) -> tuple[dict, Path, list[dict]]:
    dataset = _load_json(dataset_root / "dataset.json")
    entry = next((value for value in dataset["objects"] if value["name"] == name), None)
    if entry is None:
        raise KeyError(f"{name!r} is absent from {dataset_root / 'dataset.json'}")
    transforms_path = dataset_root / entry["path"]
    transforms = _load_json(transforms_path)
    frames = [value for value in transforms["frames"]
              if int(value["frame_index"]) == frame_index]
    frames.sort(key=lambda value: int(value["view_id"]))
    if not frames:
        raise IndexError(f"{name} has no frame_index {frame_index}")
    return transforms, transforms_path.parent, frames


def sample_source_colors(xyz: np.ndarray, dataset_root: Path, name: str,
                         frame_index: int, image_scale: float = 0.25) -> np.ndarray:
    """Visibility-aware RGB lookup from the eight calibrated source views."""
    transforms, base, entries = _frame_entries(dataset_root, name, frame_index)
    native_w, native_h = int(transforms["w"]), int(transforms["h"])
    width = max(1, int(round(native_w * image_scale)))
    height = max(1, int(round(native_h * image_scale)))
    sx, sy = width / native_w, height / native_h
    fx, fy = float(transforms["fl_x"]) * sx, float(transforms["fl_y"]) * sy
    cx, cy = float(transforms["cx"]) * sx, float(transforms["cy"]) * sy
    accumulated = np.zeros((len(xyz), 3), np.float64)
    samples = np.zeros(len(xyz), np.uint8)
    fallback_distance = np.full(len(xyz), np.inf, np.float32)
    fallback = np.full((len(xyz), 3), 0.5, np.float32)

    for entry in entries:
        image = Image.open(base / entry["file_path"].lstrip("./")).convert("RGB")
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        camera_to_world = np.asarray(entry["camera_to_world_opencv"], np.float32)
        rotation = camera_to_world[:3, :3]
        centre = camera_to_world[:3, 3]
        camera = (xyz - centre) @ rotation
        z = camera[:, 2]
        safe_z = np.maximum(z, 1e-7)
        u = np.rint(fx * camera[:, 0] / safe_z + cx).astype(np.int64)
        v = np.rint(fy * camera[:, 1] / safe_z + cy).astype(np.int64)
        inside = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        selected = np.flatnonzero(inside)
        if not len(selected):
            continue
        index = v[selected] * width + u[selected]
        depth = np.full(width * height, np.inf, np.float32)
        np.minimum.at(depth, index, z[selected])
        front = selected[z[selected] <= depth[index] + 0.012]
        rgb = pixels[v[front], u[front]]
        foreground = rgb.max(axis=1) > 12 / 255.0
        front, rgb = front[foreground], rgb[foreground]
        accumulated[front] += rgb
        samples[front] += 1
        nearer = inside & (z < fallback_distance)
        nearest = np.flatnonzero(nearer)
        fallback[nearest] = pixels[v[nearest], u[nearest]]
        fallback_distance[nearest] = z[nearest]
    return np.where(samples[:, None] > 0,
                    accumulated / np.maximum(samples[:, None], 1), fallback).astype(np.float32)


def _chunk_attributes(path: Path) -> tuple[np.ndarray, ...]:
    chunk = torch.load(path, map_location="cpu", weights_only=False)
    non_color = chunk["non_color"]
    return tuple(non_color[key].detach().cpu().numpy() for key in
                 ("xyz", "scale_raw", "rot_raw", "opacity_raw"))


def export(prepared_dir: Path, output_dir: Path, dataset_root: Path | None = None,
           objects: set[str] | None = None, frames: int = QUEST_FRAME_LIMIT,
           image_scale: float = 0.25) -> dict:
    prepared_dir, output_dir = Path(prepared_dir), Path(output_dir)
    if not 1 <= frames <= QUEST_FRAME_LIMIT:
        raise ValueError(f"frames must be between 1 and {QUEST_FRAME_LIMIT}")
    catalog = _load_json(prepared_dir / "catalog.json")
    if catalog.get("dataset_format") != "gaussian":
        raise ValueError("Quest source-colour export requires the Gaussian RGB corpus")
    dataset_root = Path(dataset_root or catalog["dataset_root"])
    selected = [value for value in catalog["objects"]
                if not objects or value["name"] in objects]
    missing = (objects or set()) - {value["name"] for value in selected}
    if missing:
        raise ValueError(f"unknown objects: {', '.join(sorted(missing))}")
    output_dir.mkdir(parents=True, exist_ok=True)
    exported_objects = []
    for object_number, entry in enumerate(selected, 1):
        name = str(entry["name"])
        if int(entry["frame_count"]) < frames:
            raise ValueError(f"{name} has only {entry['frame_count']} prepared frames")
        lower = np.asarray(entry["bounds_min"], np.float32)
        upper = np.asarray(entry["bounds_max"], np.float32)
        directory = output_dir / name
        directory.mkdir(parents=True, exist_ok=True)
        frame_entries = []
        print(f"[{object_number}/{len(selected)}] exporting {name}", flush=True)
        for frame in range(frames):
            xyz, scale_raw, rotation, opacity_raw = _chunk_attributes(
                prepared_dir / entry["dir"] / f"frame_{frame:04d}.pt")
            source_frame = int(entry.get("frame_ids", list(range(frames)))[frame])
            colors = sample_source_colors(xyz, dataset_root, name, source_frame,
                                          image_scale=image_scale)
            words = pack_splats(xyz, scale_raw, rotation, opacity_raw, colors, lower, upper)
            encoded_bytes = int(entry["frame_bytes"][frame])
            filename = f"frame_{frame:04d}.vgs"
            with (directory / filename).open("wb") as target:
                target.write(HEADER.pack(b"VGS1", QUEST_FORMAT_VERSION,
                                         int(entry["object_id"]), frame, len(words),
                                         *lower.tolist(), *upper.tolist(), encoded_bytes))
                target.write(words.tobytes(order="C"))
            frame_entries.append({"frame": frame, "file": f"{name}/{filename}",
                                  "points": len(words), "encodedBytes": encoded_bytes,
                                  "exportBytes": HEADER.size + words.nbytes})
        exported_objects.append({"objectId": int(entry["object_id"]), "name": name,
                                 "boundsMin": lower.tolist(), "boundsMax": upper.tolist(),
                                 "frames": frame_entries})
    output = {"format": "vs4d-vega-quest", "version": QUEST_FORMAT_VERSION,
              "baseline": "Vega", "offlineOnly": True, "fps": 30,
              "frameCount": frames, "evaluationFrameLimit": QUEST_FRAME_LIMIT,
              "recordWords": 5, "scaleLogMin": SCALE_LOG_MIN,
              "scaleLogMax": SCALE_LOG_MAX, "streamToOpen3dScale": 1.0,
              "colorApproximation":
              "view-independent visibility-weighted RGB from calibrated source views",
              "sourcePreparedDir": str(prepared_dir), "objects": exported_objects}
    (output_dir / "catalog.json").write_text(json.dumps(output, indent=2) + "\n",
                                               encoding="utf-8")
    return output


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export 30 Vega frames for Quest offline evaluation")
    parser.add_argument("--prepared-dir", type=Path,
                        default=Path("results/vega-gaussian/prepared-final"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--objects", nargs="+")
    parser.add_argument("--frames", type=int, default=QUEST_FRAME_LIMIT,
                        help="debug exports may be shorter; evaluation always uses the default 30")
    parser.add_argument("--image-scale", type=float, default=0.25)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    export(args.prepared_dir, args.output_dir, dataset_root=args.dataset_root,
           objects=set(args.objects) if args.objects else None,
           frames=args.frames, image_scale=args.image_scale)
    print(f"wrote {args.output_dir / 'catalog.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
