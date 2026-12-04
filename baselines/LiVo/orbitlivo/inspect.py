from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from baselines.ViVo.orbitvivo.ladder import OrbitPointCloudLadder

from .pipeline import DEFAULT_DATASET_ROOT, require_ffmpeg


def inspect_dataset(dataset_root: Path, levels: list[str], ffmpeg: str = "ffmpeg") -> dict:
    ladder = OrbitPointCloudLadder(dataset_root)
    requested = set(levels)
    representations = tuple(
        value for value in ladder.representations
        if not requested or value.name in requested
    )
    missing_levels = requested - {value.name for value in representations}
    if missing_levels:
        raise ValueError(f"levels absent from dataset: {', '.join(sorted(missing_levels))}")
    missing: list[str] = []
    checked = 0
    summaries = []
    for representation in representations:
        manifest = representation.manifest
        for obj in manifest.objects:
            for camera in obj.cameras:
                rgb_path, depth_path = obj.image_paths(
                    representation.root, 0, camera.camera_id
                )
                for path in (rgb_path, depth_path):
                    checked += 1
                    if not path.is_file():
                        missing.append(str(path))
                if rgb_path.is_file() and depth_path.is_file():
                    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_UNCHANGED)
                    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
                    if rgb is None or tuple(rgb.shape[:2]) != (camera.height, camera.width):
                        raise ValueError(f"invalid RGB frame: {rgb_path}")
                    if depth is None or depth.dtype.name != "uint16" \
                            or depth.shape != (camera.height, camera.width):
                        raise ValueError(f"invalid depth frame: {depth_path}")
        summaries.append({
            "name": representation.name,
            "resolution": [manifest.width, manifest.height],
            "objects": len(manifest.objects),
            "streams": manifest.stream_count,
        })
    if missing:
        raise FileNotFoundError(
            f"missing {len(missing)} sampled RGB-D files; first: {missing[0]}"
        )
    executable = require_ffmpeg(ffmpeg)
    return {
        "dataset": str(Path(dataset_root).expanduser().resolve()),
        "levels": summaries,
        "sampled_files": checked,
        "ffmpeg": executable,
        "status": "ok",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the multi-level ORBIT input for LiVo"
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--levels", nargs="*", default=[])
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    print(json.dumps(inspect_dataset(args.dataset_root, args.levels, args.ffmpeg), indent=2))


if __name__ == "__main__":
    main()
