from __future__ import annotations

import argparse
import json
from itertools import zip_longest
from pathlib import Path

import numpy as np

from baselines.DeltaStream.orbitstream.manifest import DatasetManifest
from baselines.DeltaStream.orbitstream.reconstruction import unproject_rgbd

from .depth_silhouette import decoded_segment
from .pipeline import decoded_frames, split_views, unscale_depth, unpack_depth_bytes


def _world_positions(positions: np.ndarray, camera_to_world) -> np.ndarray:
    if not positions.size:
        return positions.astype(np.float32, copy=False)
    homogeneous = np.column_stack((positions, np.ones(positions.shape[0], np.float32)))
    return np.ascontiguousarray(
        (homogeneous @ np.asarray(camera_to_world, dtype=np.float64).T)[:, :3],
        dtype=np.float32,
    )


def replay(args: argparse.Namespace) -> dict:
    package_dir = Path(args.package_dir).expanduser().resolve()
    package = json.loads((package_dir / "manifest.json").read_text(encoding="utf-8"))
    if int(package.get("version", 0)) >= 3:
        raise ValueError(
            "current LiVo media is culled and encoded live by the server; "
            "the source index contains no offline segment files to replay"
        )
    silhouette = package.get("profile") == "lossy_depth_silhouette"
    source = DatasetManifest.load(package_dir / package["source_manifest"])
    source_objects = {value.object_id: value for value in source.objects}
    requested = set(args.objects)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    decoded_count = 0
    output_objects = []

    for packaged_object in package["objects"]:
        if requested and packaged_object["name"] not in requested:
            continue
        obj = source_objects[int(packaged_object["object_id"])]
        if silhouette and [c.camera_id for c in obj.cameras] != package["camera_ids"]:
            raise ValueError("Camera order differs from the encoded segment layout")
        object_dir = output_dir / obj.name
        object_dir.mkdir(parents=True, exist_ok=True)
        object_frames = 0
        for segment in packaged_object["segments"]:
            color_stream = decoded_frames(
                package_dir / segment["color"],
                width=int(package["tiled_width"]),
                height=int(package["tiled_height"]),
                depth=False,
                ffmpeg=args.ffmpeg,
            )
            if silhouette:
                depth_stream = decoded_segment(package_dir / segment["depth"], package_dir / segment["ranges"],
                                               len(obj.cameras), source.width, source.height,
                                               len(segment["frames"]), args.ffmpeg)
            else:
                depth_stream = decoded_frames(
                    package_dir / segment["depth"],
                    width=int(package["depth_video_width"]),
                    height=int(package["tiled_height"]),
                    depth=True,
                    ffmpeg=args.ffmpeg,
                )
            for offset, pair in enumerate(zip_longest(color_stream, depth_stream)):
                color_tiled, depth_tiled = pair
                if color_tiled is None or depth_tiled is None:
                    raise ValueError("color/depth streams contain different frame counts")
                master_frame = segment["frames"][offset] if silhouette else int(segment["master_start_frame"]) + offset
                if args.max_frames is not None and object_frames >= args.max_frames:
                    break
                colors = split_views(
                    color_tiled, len(obj.cameras), source.height, source.width
                )
                depth_mm = depth_tiled if silhouette else unscale_depth(
                    unpack_depth_bytes(depth_tiled), int(package["max_depth_mm"])
                )
                depth_mm[depth_mm < 100] = 0  # same reserved-zero guard as Quest
                depths = split_views(
                    depth_mm,
                    len(obj.cameras), source.height, source.width,
                )
                positions, attributes = [], []
                for camera, rgb, depth in zip(obj.cameras, colors, depths):
                    cloud = unproject_rgbd(
                        rgb, depth, camera.fx, camera.fy, camera.cx, camera.cy
                    )
                    positions.append(_world_positions(cloud.positions, camera.camera_to_world))
                    attributes.append(cloud.colors)
                frame_path = object_dir / f"points_{master_frame:06d}.npz"
                np.savez_compressed(
                    frame_path,
                    positions=np.concatenate(positions, axis=0),
                    colors=np.concatenate(attributes, axis=0),
                )
                decoded_count += 1
                object_frames += 1
            if args.max_frames is not None and object_frames >= args.max_frames:
                break
        output_objects.append({"name": obj.name, "frames": object_frames})

    if requested:
        missing = requested - {value["name"] for value in output_objects}
        if missing:
            raise ValueError(f"objects absent from package: {', '.join(sorted(missing))}")
    result = {
        "package": str(package_dir),
        "output": str(output_dir),
        "decoded_object_frames": decoded_count,
        "objects": output_objects,
    }
    (output_dir / "replay.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Decode LiVo color/depth segments and reconstruct ORBIT point clouds"
    )
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--objects", nargs="*", default=[])
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    print(json.dumps(replay(args), indent=2))


if __name__ == "__main__":
    main()
