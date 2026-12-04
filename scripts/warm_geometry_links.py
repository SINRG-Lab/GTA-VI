#!/usr/bin/env python
"""Publish every geometry QP rung so the Quest can pre-warm its decoded cache.

The streaming ladder only materializes the handful of (resolution, CRF, QP)
representations it happens to select, so most QP rungs have no servable path.
The headset's decoded-geometry cache is keyed on the geometry *filename* alone
(MediaPaths.GeometryCacheKey deliberately ignores texture knobs), so one
directory per (object, QP) covers every representation that shares that QP.

Frames are symlinked, not copied: the corpus usually lives on a different
filesystem from files/, and 4200 frames x 12 QP is ~38 GB that does not need a
second copy. The emitted plan is what /api/geometry-warmup-plan serves.

Usage:
    python -m scripts.warm_geometry_links            # link + write the plan
    python -m scripts.warm_geometry_links --check    # report coverage only
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from vstream import config

# Matches vstream/compression/compress_geometry.py compression_levels.
QP_VALUES = list(range(4, 16))


def object_specs():
    """Enabled objects only - the same catalogue the ladder publishes."""
    return list(config.OBJECTS)


def segment_starts(spec, frames_per_segment: int):
    """Segment start frames for one loop of this object's sequence."""
    return [spec.start_frame + offset
            for offset in range(0, spec.n_frames, frames_per_segment)]


def link_dir(files_root: Path, name: str, qp: int) -> Path:
    return files_root / "media" / name / f"warmup_qp{qp}"


def publish(spec, qp: int, files_root: Path, dry_run: bool) -> tuple[int, int]:
    """Symlink every frame of one (object, QP) rung. Returns (linked, missing)."""
    target_dir = link_dir(files_root, spec.name, qp)
    if not dry_run:
        target_dir.mkdir(parents=True, exist_ok=True)
    linked = missing = 0
    for frame in range(spec.start_frame, spec.start_frame + spec.n_frames):
        source = spec.corpus_drc(frame, qp)
        if not source.is_file():
            missing += 1
            continue
        link = target_dir / f"{spec.name}_fr{frame:04d}_qp{qp}.drc"
        linked += 1
        if dry_run:
            continue
        if link.is_symlink() or link.exists():
            # Re-point stale links; the corpus can move between machines.
            if link.is_symlink() and os.readlink(link) == str(source):
                continue
            link.unlink()
        link.symlink_to(source)
    return linked, missing


def build(frames_per_segment: int, dry_run: bool) -> dict:
    files_root = Path(config.FILES_ROOT)
    entries = []
    incomplete = []
    for spec in object_specs():
        starts = segment_starts(spec, frames_per_segment)
        for qp in QP_VALUES:
            linked, missing = publish(spec, qp, files_root, dry_run)
            if missing:
                incomplete.append(f"{spec.name}/qp{qp}: {missing} frames absent")
                continue
            pattern = (f"/files/media/{spec.name}/warmup_qp{qp}"
                       f"/{spec.name}_fr%04d_qp{qp}.drc")
            for start in starts:
                entries.append({
                    "object": spec.name,
                    "qp": qp,
                    "startNumber": start,
                    "frameCount": frames_per_segment,
                    "geometryUrlPattern": pattern,
                })
        print(f"  {spec.name}: {len(starts)} segment starts x {len(QP_VALUES)} QP")
    return {"framesPerSegment": frames_per_segment, "entries": entries,
            "incomplete": incomplete}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-per-segment", type=int, default=60)
    parser.add_argument("--check", action="store_true",
                        help="report coverage without creating links")
    args = parser.parse_args()

    print(f"Corpus QP rungs: {QP_VALUES}")
    plan = build(args.frames_per_segment, dry_run=args.check)
    entries = plan["entries"]
    print(f"\nWarm-up plan: {len(entries)} cache entries "
          f"across {len({e['object'] for e in entries})} objects")
    for problem in plan["incomplete"]:
        print(f"  SKIPPED {problem}")

    if args.check:
        print("\n--check: no links written, no plan emitted")
        return

    destination = Path(config.FILES_ROOT) / "geometry-warmup-plan.json"
    destination.write_text(json.dumps(plan, indent=2))
    print(f"\nWrote {destination}")


if __name__ == "__main__":
    main()
