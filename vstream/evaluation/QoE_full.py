"""Full-frame QoE evaluation for an interactive client broadcast.

Unlike the legacy :mod:`vstream.evaluation.QoE` entry point, this evaluator
uses the renderer's per-presented-frame camera and object state.  The legacy
module remains unchanged for historical one-frame comparisons.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import imageio.v3 as iio
import numpy as np
import open3d as o3d

from vstream import config
from vstream.evaluation.QoE import (
    append_jsonl,
    build_paths_for_object,
    load_stall_from_selection,
    qoe_terms_for_frame,
    sum_object_bitrates,
)
from vstream.ladder.create_ladder import compute_object_weight, normalize_weights
from vstream.rendering import (
    compose_object_id_and_tri_id,
    masked_ssim,
    render_meshes,
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return records


def camera_from_record(
    data: dict[str, Any],
    width: int | None = None,
    height: int | None = None,
) -> o3d.camera.PinholeCameraParameters:
    intrinsic_data = data["intrinsic"]
    matrix = intrinsic_data["intrinsic_matrix"]
    source_width = int(intrinsic_data["width"])
    source_height = int(intrinsic_data["height"])
    target_width = int(width or source_width)
    target_height = int(height or source_height)
    scale_x = target_width / float(source_width)
    scale_y = target_height / float(source_height)
    intrinsic = o3d.camera.PinholeCameraIntrinsic()
    intrinsic.set_intrinsics(
        target_width,
        target_height,
        float(matrix[0]) * scale_x,
        float(matrix[4]) * scale_y,
        float(matrix[6]) * scale_x,
        float(matrix[7]) * scale_y,
    )
    camera = o3d.camera.PinholeCameraParameters()
    camera.intrinsic = intrinsic
    camera.extrinsic = np.asarray(data["extrinsic"], dtype=float).reshape(
        (4, 4), order="F"
    )
    return camera


@lru_cache(maxsize=128)
def _load_gt_mesh(object_name: str, source_frame: int) -> o3d.geometry.TriangleMesh:
    spec = config.OBJECT_SPECS[object_name]
    frame_number = spec.start_frame + source_frame
    mesh_path = spec.gt_dir / f"{spec.prefix}_fr{frame_number:04d}.obj"
    mesh = o3d.io.read_triangle_mesh(str(mesh_path), enable_post_processing=True)
    if mesh.is_empty():
        raise RuntimeError(f"failed to load ground-truth mesh: {mesh_path}")
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    return mesh


@lru_cache(maxsize=128)
def _load_recon_mesh(
    object_name: str, rep_id: str, source_frame: int
) -> o3d.geometry.TriangleMesh:
    paths = build_paths_for_object(object_name, rep_id, 0)
    mesh_path = Path(paths["geometry_paths"][source_frame])
    texture_path = Path(paths["texture_paths"][source_frame])
    mesh = o3d.io.read_triangle_mesh(str(mesh_path), enable_post_processing=True)
    if mesh.is_empty():
        raise RuntimeError(f"failed to load reconstructed mesh: {mesh_path}")
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    if texture_path.exists():
        mesh.textures = [o3d.io.read_image(str(texture_path))]
    return mesh


def load_selection(run_dir: Path, segment_id: int) -> dict[str, Any]:
    path = run_dir / "selections" / f"selection_{segment_id:04d}.json"
    if not path.exists():
        return {"objects": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def frame_dimensions(
    camera_record: dict[str, Any], width: int | None, height: int | None
) -> tuple[int, int]:
    intrinsic = camera_record["intrinsic"]
    return (
        int(width or intrinsic["width"]),
        int(height or intrinsic["height"]),
    )


def evaluate_frame(
    frame: dict[str, Any],
    *,
    width: int | None,
    height: int | None,
    save_dir: Path | None,
) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, Any]]]:
    camera_record = frame.get("camera")
    if not camera_record:
        raise ValueError(f"frame {frame.get('sequence')} has no camera")
    render_width, render_height = frame_dimensions(camera_record, width, height)
    camera = camera_from_record(camera_record, render_width, render_height)
    current_source_frame = int(frame["sourceFrame"]) % config.FRAMES_PER_SEG

    object_records = frame.get("objects") or {}
    object_names = [
        spec.name for spec in config.OBJECTS if spec.name in object_records
    ]
    gt_meshes = [
        copy.deepcopy(_load_gt_mesh(name, current_source_frame))
        for name in object_names
    ]
    recon_meshes: list[o3d.geometry.TriangleMesh] = []
    states: dict[str, dict[str, Any]] = {}
    for name in object_names:
        record = object_records[name]
        state = str(record.get("state", "missing")).lower()
        rep_id = record.get("repId")
        displayed_source = record.get("sourceFrame")
        states[name] = {"state": state, "rep_id": rep_id}
        if state == "missing" or not rep_id or displayed_source is None:
            continue
        recon_meshes.append(
            copy.deepcopy(
                _load_recon_mesh(
                    name,
                    str(rep_id),
                    int(displayed_source) % config.FRAMES_PER_SEG,
                )
            )
        )

    obj_id_map, _, _, _, _, mean_dists, portions = compose_object_id_and_tri_id(
        gt_meshes, camera, render_width, render_height
    )
    index_by_name = {name: index for index, name in enumerate(object_names)}
    raw_weights = {
        name: compute_object_weight(
            float(portions[index_by_name[name]]),
            float(mean_dists[index_by_name[name]]),
        )
        for name in object_names
    }
    normalized_weights = normalize_weights(raw_weights)

    recon_rgb, _, _ = render_meshes(
        recon_meshes, width=render_width, height=render_height, camera_params=camera
    )
    gt_rgb, _, _ = render_meshes(
        gt_meshes, width=render_width, height=render_height, camera_params=camera
    )
    quality_by_object = {
        name: float(
            masked_ssim(
                gt_rgb,
                recon_rgb,
                obj_id_map == index_by_name[name],
            )
        )
        for name in object_names
    }

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        sequence = int(frame.get("sequence", 0))
        iio.imwrite(save_dir / f"frame_{sequence:06d}_recon.png", recon_rgb)
        iio.imwrite(save_dir / f"frame_{sequence:06d}_gt.png", gt_rgb)

    return quality_by_object, normalized_weights, states


def evaluate_run(
    run_dir: Path,
    output_dir: Path,
    *,
    width: int | None = None,
    height: int | None = None,
    save_images: bool = False,
    max_frames: int | None = None,
) -> dict[str, Any]:
    trace_path = run_dir / "render_frames.jsonl"
    if not trace_path.exists():
        raise FileNotFoundError(f"render trace not found: {trace_path}")
    frames = load_jsonl(trace_path)
    if max_frames is not None:
        frames = frames[:max_frames]
    if not frames:
        raise ValueError(f"render trace is empty: {trace_path}")

    frames_by_segment: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for frame in frames:
        frames_by_segment[int(frame["logicalSegmentId"])].append(frame)

    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "qoe_by_seg_full.jsonl"
    summary_path = output_dir / "qoe_summary_full.json"
    jsonl_path.write_text("", encoding="utf-8")

    switch_beta = 0.5
    stall_lambda = 5.0
    stall_beta = 2.0
    stall_gamma = 1.3
    bitrate_lambda = 0.04
    bitrate_gamma = 1.0

    previous_quality: dict[str, float] | None = None
    qoe_by_segment: list[float | None] = []
    breakdown_by_segment: list[dict[str, Any]] = []
    segment_ids: list[int] = []

    for segment_id in sorted(frames_by_segment):
        segment_frames = sorted(
            frames_by_segment[segment_id], key=lambda item: int(item["sequence"])
        )
        selection = load_selection(run_dir, segment_id)
        object_names = [spec.name for spec in config.OBJECTS]
        stall_by_object = load_stall_from_selection(selection, object_names)
        total_bitrate = sum_object_bitrates(selection, only_downloaded=False)
        bitrate_penalty = bitrate_lambda * (total_bitrate**bitrate_gamma)

        quality_sum = 0.0
        stall_sum = 0.0
        object_quality_sum: dict[str, float] = defaultdict(float)
        object_quality_count: dict[str, int] = defaultdict(int)
        state_frame_counts: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        evaluated = 0

        for frame in segment_frames:
            frame_save_dir = (
                output_dir / "renders" / f"segment_{segment_id:04d}"
                if save_images
                else None
            )
            quality, weights, states = evaluate_frame(
                frame,
                width=width,
                height=height,
                save_dir=frame_save_dir,
            )
            for object_name, value in quality.items():
                if math.isfinite(value):
                    object_quality_sum[object_name] += value
                    object_quality_count[object_name] += 1
                state_frame_counts[object_name][states[object_name]["state"]] += 1

            quality_term, _, stall_term = qoe_terms_for_frame(
                q_frame_by_obj=quality,
                w_bar_frame=weights,
                prev_quality_by_obj=None,
                switch_penalty=0.0,
                stall_dur_by_obj=stall_by_object,
                state_by_obj=states,
                stall_lambda=stall_lambda,
                stall_beta=stall_beta,
                stall_gamma=stall_gamma,
            )
            quality_sum += quality_term
            stall_sum += stall_term
            evaluated += 1

        segment_quality = {
            name: (
                object_quality_sum[name] / object_quality_count[name]
                if object_quality_count[name]
                else float("nan")
            )
            for name in object_names
        }
        switch_term = 0.0
        if previous_quality is not None:
            for name, current in segment_quality.items():
                previous = previous_quality.get(name, float("nan"))
                if math.isfinite(previous) and math.isfinite(current) and previous > current:
                    switch_term += switch_beta * (previous - current)

        if evaluated:
            average_quality = quality_sum / evaluated * 55.0
            average_stall = stall_sum / evaluated
            qoe = average_quality - switch_term - average_stall - bitrate_penalty
        else:
            average_quality = float("nan")
            average_stall = float("nan")
            qoe = float("nan")

        breakdown = {
            "quality_term": average_quality,
            "switch_term": switch_term,
            "stall_term": average_stall,
            "bitrate_penalty": bitrate_penalty,
            "sum_bitrate_all_objects": total_bitrate,
            "frames_evaluated": evaluated,
            "expected_frames": config.FRAMES_PER_SEG,
            "dropped_or_unrecorded_frames": max(0, config.FRAMES_PER_SEG - evaluated),
            "renderer_reported_dropped_frames": sum(
                int(frame.get("droppedFramesBefore", 0) or 0)
                for frame in segment_frames
            ),
            "state_frame_counts": {
                name: dict(counts) for name, counts in state_frame_counts.items()
            },
        }
        append_jsonl(
            jsonl_path,
            {
                "seg_id": segment_id,
                "qoe": qoe if math.isfinite(qoe) else None,
                "breakdown": breakdown,
                "quality_by_obj": {
                    name: value if math.isfinite(value) else None
                    for name, value in segment_quality.items()
                },
            },
        )
        segment_ids.append(segment_id)
        qoe_by_segment.append(qoe if math.isfinite(qoe) else None)
        breakdown_by_segment.append(breakdown)
        previous_quality = segment_quality

    summary = {
        "mode": "full-render",
        "run_dir": str(run_dir),
        "segments": segment_ids,
        "qoe_by_seg": qoe_by_segment,
        "breakdown_by_seg": breakdown_by_segment,
        "frames_recorded": len(frames),
        "frames_evaluated": sum(
            item["frames_evaluated"] for item in breakdown_by_segment
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate all presented frames from an interactive broadcast"
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--save-images", action="store_true")
    parser.add_argument("--max-frames", type=int)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = evaluate_run(
        args.run_dir,
        args.output_dir,
        width=args.width,
        height=args.height,
        save_images=args.save_images,
        max_frames=args.max_frames,
    )
    print(
        f"Evaluated {summary['frames_evaluated']} frames across "
        f"{len(summary['segments'])} segments"
    )


if __name__ == "__main__":
    main()
