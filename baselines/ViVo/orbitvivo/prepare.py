from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from baselines.DeltaStream.orbitstream.converter import _read_visualization_ply
from baselines.DeltaStream.orbitstream.reconstruction import PointCloud
from baselines.DeltaStream.orbitstream.server import DEFAULT_DRACO_ENCODER, DracoCodec

from .ladder import DEFAULT_DATASET_ROOT, OrbitPointCloudLadder
from .selector import assign_tiles


@dataclass(frozen=True)
class PrepareJob:
    representation_id: int
    object_id: int
    object_name: str
    source_frame: int
    source_path: Path
    output_dir: Path
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]


def _prepare_frame(job: PrepareJob, grid: int, encoder: str, overwrite: bool) -> dict:
    metadata_path = job.output_dir / f"frame_{job.source_frame:06d}.json"
    if metadata_path.is_file() and not overwrite:
        cached = json.loads(metadata_path.read_text(encoding="utf-8"))
        # Representation IDs are compact ranks assigned from the current
        # numeric level-folder order. If a higher folder was removed, existing
        # metadata remains valid media but its old rank is stale. Normalize the
        # in-memory result used to rebuild catalog.json; no Draco rewrite is
        # necessary.
        cached["representation_id"] = job.representation_id
        cached["object_id"] = job.object_id
        cached["object"] = job.object_name
        return cached
    positions, colors, _ = _read_visualization_ply(job.source_path)
    tile_ids = assign_tiles(positions, job.bounds_min, job.bounds_max, grid)
    codec = DracoCodec(encoder)
    job.output_dir.mkdir(parents=True, exist_ok=True)
    tiles = []
    for tile_id in range(grid**3):
        selected = tile_ids == tile_id
        count = int(np.count_nonzero(selected))
        relative_path = f"tile_{tile_id:03d}_{job.source_frame:06d}.drc"
        output_path = job.output_dir / relative_path
        if count and (overwrite or not output_path.is_file()):
            output_path.write_bytes(codec.encode(PointCloud(positions[selected], colors[selected])))
        tiles.append(
            {
                "tile_id": tile_id,
                "point_count": count,
                "bytes": output_path.stat().st_size if count and output_path.is_file() else 0,
                "path": relative_path if count else None,
            }
        )
    result = {
        "representation_id": job.representation_id,
        "object_id": job.object_id,
        "object": job.object_name,
        "source_frame": job.source_frame,
        "source_ply": str(job.source_path),
        "point_count": int(len(positions)),
        "tiles": tiles,
    }
    temporary = metadata_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    temporary.replace(metadata_path)
    return result


def prepare(
    dataset_root: Path,
    output_dir: Path,
    *,
    objects: set[str] | None = None,
    frames: int | None = None,
    grid: int = 4,
    workers: int | None = None,
    encoder: str = DEFAULT_DRACO_ENCODER,
    overwrite: bool = False,
) -> dict:
    ladder = OrbitPointCloudLadder(dataset_root)
    selected_objects = tuple(obj for obj in ladder.objects if not objects or obj.name in objects)
    unknown = (objects or set()) - {obj.name for obj in ladder.objects}
    if unknown:
        raise ValueError(f"unknown objects: {', '.join(sorted(unknown))}")
    jobs = []
    for representation in ladder.representations:
        for reference_object in selected_objects:
            obj = ladder.object(representation.representation_id, reference_object.object_id)
            count = min(obj.source_frame_count, frames) if frames else obj.source_frame_count
            for offset in range(count):
                source_frame = obj.source_start_frame + offset
                jobs.append(
                    PrepareJob(
                        representation.representation_id,
                        obj.object_id,
                        obj.name,
                        source_frame,
                        obj.combined_visualization_ply_path(representation.root, offset),
                        output_dir / representation.name / obj.name,
                        obj.bounds_min,
                        obj.bounds_max,
                    )
                )
    missing = [str(job.source_path) for job in jobs if not job.source_path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing combined PLY input (first of {len(missing)}): {missing[0]}")

    output_dir.mkdir(parents=True, exist_ok=True)
    worker_count = max(1, workers or min(8, os.cpu_count() or 4))
    completed = 0
    # ViVo's spatial cells are stable for the whole animated sequence. A cell
    # that is empty in frame zero can become occupied later, so the connection
    # catalogue must describe sequence-wide occupancy rather than a snapshot.
    tile_statistics = {
        obj.object_id: [
            {
                "tile_id": tile_id,
                "max_point_count": 0,
                "representation_max_bytes": [0] * len(ladder.representations),
            }
            for tile_id in range(grid**3)
        ]
        for obj in selected_objects
    }
    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="vivo-prepare") as pool:
        futures = [pool.submit(_prepare_frame, job, grid, encoder, overwrite) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            representation = int(result["representation_id"])
            stats = tile_statistics[int(result["object_id"])]
            for tile in result["tiles"]:
                tile_id = int(tile["tile_id"])
                stats[tile_id]["representation_max_bytes"][representation] = max(
                    stats[tile_id]["representation_max_bytes"][representation],
                    int(tile["bytes"]),
                )
                if representation == 0:
                    stats[tile_id]["max_point_count"] = max(
                        stats[tile_id]["max_point_count"],
                        int(tile["point_count"]),
                    )
            completed += 1
            if completed == 1 or completed % 100 == 0 or completed == len(jobs):
                print(f"prepared {completed}/{len(jobs)} frames", flush=True)
    catalog = {
        "version": 2,
        "baseline": "ViVo-ORBIT",
        "dataset_root": str(ladder.root),
        "grid": grid,
        "tile_count_per_object": grid**3,
        "objects": [
            {
                "object_id": obj.object_id,
                "name": obj.name,
                "source_start_frame": obj.source_start_frame,
                "source_frame_count": min(obj.source_frame_count, frames) if frames else obj.source_frame_count,
                "master_loop_frames": obj.master_loop_frames,
                "bounds_min": list(obj.bounds_min),
                "bounds_max": list(obj.bounds_max),
                "sequence_tiles": tile_statistics[obj.object_id],
            }
            for obj in selected_objects
        ],
        "representations": ladder.describe()["representations"],
        "frame_metadata_pattern": "{level_name}/{object}/frame_{frame:06d}.json",
        "tile_pattern": "{level_name}/{object}/tile_{tile:03d}_{frame:06d}.drc",
        "draco": {"position_quantization": 11, "color_quantization": 8, "encode_speed": 7},
    }
    (output_dir / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    return catalog


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tile and Draco-encode the existing ORBIT point-cloud ladder for ViVo")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--objects", nargs="+", help="object names; default is all nine")
    parser.add_argument("--frames", type=int, help="source frames per object (smoke tests)")
    parser.add_argument("--grid", type=int, default=4)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--draco-encoder", default=DEFAULT_DRACO_ENCODER)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    prepare(
        args.dataset_root,
        args.output_dir,
        objects=set(args.objects) if args.objects else None,
        frames=args.frames,
        grid=args.grid,
        workers=args.workers,
        encoder=args.draco_encoder,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
