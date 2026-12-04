from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from baselines.DeltaStream.orbitstream.manifest import DatasetManifest, ObjectSequence
from baselines.ViVo.orbitvivo.ladder import OrbitPointCloudLadder

from .pipeline import DEFAULT_DATASET_ROOT, require_ffmpeg, tile_shape


def _select_objects(
    manifest: DatasetManifest, names: list[str]
) -> tuple[ObjectSequence, ...]:
    if not names:
        return manifest.objects
    requested = set(names)
    result = tuple(value for value in manifest.objects if value.name in requested)
    missing = sorted(requested - {value.name for value in result})
    if missing:
        raise ValueError(f"objects absent from manifest: {', '.join(missing)}")
    return result


def prepare(args: argparse.Namespace) -> dict:
    """Index a multi-resolution ORBIT ladder for live LiVo cull-and-encode."""
    ladder = OrbitPointCloudLadder(args.dataset_root)
    requested_levels = set(args.levels)
    source_representations = tuple(
        value for value in ladder.representations
        if not requested_levels or value.name in requested_levels
    )
    missing_levels = sorted(requested_levels - {value.name for value in source_representations})
    if missing_levels:
        raise ValueError(f"levels absent from dataset: {', '.join(missing_levels)}")
    if not source_representations:
        raise ValueError("at least one ORBIT level is required")
    reference = source_representations[0].manifest
    objects = _select_objects(reference, args.objects)
    if args.start_frame < 0 or args.frames <= 0 or args.segment_frames <= 0:
        raise ValueError("start-frame must be non-negative and frame counts must be positive")
    if not 0.5 <= args.depth_split <= 0.9:
        raise ValueError("depth-split must be in [0.5, 0.9]")
    if args.bandwidth_mbps <= 0 or not 0 < args.bandwidth_safety_factor <= 1:
        raise ValueError("bandwidth and its safety factor must be positive")
    if args.color_bitrate_multiplier < 1:
        raise ValueError("color bitrate multiplier must be positive")
    max_depth_mm = args.max_depth_mm
    if max_depth_mm is None:
        scene_info = ladder.root / "scene.json"
        max_depth_mm = (int(json.loads(scene_info.read_text())["max_depth_mm"])
                        if reference.capture_scope == "scene" and scene_info.is_file()
                        else 6000)
    if not 0 < max_depth_mm <= 65535 or args.feedback_timeout <= 0:
        raise ValueError("maximum depth must fit uint16 and feedback timeout must be positive")
    executable = require_ffmpeg(args.ffmpeg)

    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"output directory is not empty: {output_dir}")
        shutil.rmtree(output_dir)
    (output_dir / "manifests").mkdir(parents=True, exist_ok=True)

    rows, columns = tile_shape(len(objects[0].cameras))
    if any(level.manifest.capture_scope != reference.capture_scope for level in source_representations):
        raise ValueError("LiVo levels must use the same capture scope")
    highest_pixels = reference.width * reference.height
    representations = []
    for representation_id, source in enumerate(source_representations):
        manifest_name = f"manifests/{source.name}.json"
        source.manifest.save(output_dir / manifest_name)
        pixel_ratio = source.manifest.width * source.manifest.height / highest_pixels
        global_kbps = max(1, int(round(
            args.bandwidth_mbps * 1000 * args.bandwidth_safety_factor * pixel_ratio
        )))
        representations.append({
            "id": representation_id,
            "name": source.name,
            "source_dataset": str(source.root),
            "manifest": manifest_name,
            "width": source.manifest.width,
            "height": source.manifest.height,
            "pixel_ratio": pixel_ratio,
            "global_target_bitrate_kbps": global_kbps,
        })

    package = {
        "version": 4,
        "baseline": "LiVo",
        "capture_scope": reference.capture_scope,
        "serve_indexed_objects": args.serve_indexed_objects,
        "delivery": "on-demand",
        "transport": "V4DS TCP LiVo multi-level segments",
        "quest_compatible": True,
        "source_manifest": representations[0]["manifest"],
        "fps": reference.fps,
        "start_frame": args.start_frame,
        "frames": args.frames,
        "segment_frames": args.segment_frames,
        # The connection header advertises the highest indexed level. Each
        # media record carries a representation id and its MP4 dimensions.
        "view_width": reference.width,
        "view_height": reference.height,
        "view_count": len(objects[0].cameras),
        "tile_rows": rows,
        "tile_columns": columns,
        "color_codec": "HEVC Main 8-bit yuv420p",
        "depth_codec": "HEVC Main 8-bit yuv420p (luma byte planes)",
        "depth_source_format": "uint16 millimetres",
        "depth_pre_encode_format": (
            "uint16 scaled to 15-bit payload with validity guard; two base-220 "
            "digits side-by-side in exact video-range luma"
        ),
        "depth_valid_code_offset": 15632,
        "depth_lossless": args.full_precision_depth or args.split_mode == "fixed",
        "split_mode": args.split_mode,
        "color_bitrate_multiplier": args.color_bitrate_multiplier,
        "depth_rate_control": ("full_precision" if args.full_precision_depth else
                               "scene_bounded_precision" if args.split_mode == "adaptive" else "fixed"),
        "max_depth_mm": max_depth_mm,
        "culling": "server_live_per_pixel_headset_frustum",
        "object_level_culling": False,
        "encoding": "server_runtime_after_viewpoint_feedback",
        "adaptation": "one_common_rgbd_level_for_all_objects",
        "bandwidth_ceiling_mbps": args.bandwidth_mbps,
        "bandwidth_safety_factor": args.bandwidth_safety_factor,
        "depth_split": args.depth_split,
        "feedback_timeout_seconds": args.feedback_timeout,
        "ffmpeg": executable,
        "preset": args.preset,
        "representations": representations,
        "objects": [
            {"object_id": obj.object_id, "name": obj.name}
            for obj in objects
        ],
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key != "func"
        },
    }
    if args.lossy_depth_silhouette:
        package.update(depth_rate_control="lossy_depth_silhouette", depth_lossless=False,
                       depth_codec="HEVC 4:4:4 10-bit (LDS1)",
                       depth_pre_encode_format="per-camera ranged depth in Y, silhouette in Cb")
        package.pop("depth_valid_code_offset")
    (output_dir / "manifest.json").write_text(
        json.dumps(package, indent=2) + "\n", encoding="utf-8"
    )
    return package


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Index ORBIT RGB-D levels for viewpoint-driven LiVo streaming"
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument(
        "--levels", nargs="*", default=[],
        help="level names ordered automatically from highest to lowest; default: every level_*",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--objects", nargs="*", default=[])
    parser.add_argument("--serve-indexed-objects", action="store_true",
                        help="serve all indexed placements by default for this package")
    parser.add_argument("--start-frame", type=int, default=0, help="ORBIT master-loop frame")
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--segment-frames", type=int, default=30)
    parser.add_argument(
        "--bandwidth-mbps", type=float, default=100.0,
        help="target bitrate for all objects at the highest indexed level",
    )
    parser.add_argument("--bandwidth-safety-factor", type=float, default=0.9)
    parser.add_argument("--split-mode", choices=("adaptive", "fixed"), default="adaptive",
                        help="share one adaptive depth fraction across the scene or use a fixed split")
    parser.add_argument("--color-bitrate-multiplier", type=int, default=1,
                        help="multiply the color encoder target after the shared depth/color split")
    parser.add_argument("--depth-split", type=float, default=0.875,
                        help="initial scene depth fraction (also the constant fraction in fixed mode)")
    depth_modes = parser.add_mutually_exclusive_group()
    depth_modes.add_argument("--lossy-depth-silhouette", action="store_true",
                             help="encode per-camera ranged depth and silhouette for the Quest LDS1 decoder")
    depth_modes.add_argument("--full-precision-depth", action="store_true",
                        help="keep every packed depth code even if the scene exceeds its bitrate target")
    parser.add_argument("--max-depth-mm", type=int,
                        help="depth range in mm (default: scene metadata or 6000)")
    parser.add_argument("--feedback-timeout", type=float, default=30.0)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument(
        "--preset", default="superfast",
        help="x265 speed/quality preset (default: superfast for live encoding)",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    package = prepare(args)
    print(
        f"LiVo source index complete: {len(package['objects'])} objects, "
        f"{len(package['representations'])} levels; live ABR will select one common scene level",
        flush=True,
    )


if __name__ == "__main__":
    main()
