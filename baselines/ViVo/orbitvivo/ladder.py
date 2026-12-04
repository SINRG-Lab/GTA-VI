from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from baselines.DeltaStream.orbitstream.manifest import DatasetManifest, ObjectSequence


DEFAULT_DATASET_ROOT = Path("datasets/ORBIT_datasets_rgbd")


@dataclass(frozen=True)
class Representation:
    """One density representation, ordered from highest to lowest quality."""

    representation_id: int
    name: str
    root: Path
    manifest_path: Path
    manifest: DatasetManifest
    point_ratio: float


class OrbitPointCloudLadder:
    """Validated view of the point-cloud levels produced by the converter.

    The ladder references existing RGB-D/NPZ/PLY data in place. It never copies
    the source dataset. Representation 0 is the highest-quality level.
    """

    def __init__(self, root: Path | str = DEFAULT_DATASET_ROOT):
        self.root = Path(root).expanduser().resolve()
        level_paths = sorted(
            (path for path in self.root.glob("level_*") if path.is_dir()),
            key=lambda path: int(path.name.split("_")[-1]),
        )
        if not level_paths:
            raise ValueError(f"expected at least one level_* folder under {self.root}")
        if len(level_paths) > 255:
            raise ValueError("the portable protocol supports at most 255 representations")

        representations: list[Representation] = []
        raw_counts: list[float | None] = []
        for representation_id, level_root in enumerate(level_paths):
            manifest_path = level_root / "manifest.json"
            if not manifest_path.is_file():
                raise FileNotFoundError(manifest_path)
            manifest = DatasetManifest.load(manifest_path)
            conversion_path = level_root / "conversion.json"
            conversion = json.loads(conversion_path.read_text(encoding="utf-8")) if conversion_path.is_file() else {}
            count = conversion.get("reconstructed_points")
            raw_counts.append(float(count) if count else None)
            representations.append(
                Representation(
                    representation_id,
                    level_root.name,
                    level_root,
                    manifest_path,
                    manifest,
                    0.0,
                )
            )

        self._validate(representations)
        highest = raw_counts[0]
        if highest:
            ratios = [count / highest if count else 2.0 ** -index for index, count in enumerate(raw_counts)]
        else:
            ratios = [2.0 ** -index for index in range(len(representations))]
        self.representations = tuple(
            Representation(
                value.representation_id,
                value.name,
                value.root,
                value.manifest_path,
                value.manifest,
                float(ratios[value.representation_id]),
            )
            for value in representations
        )

    @staticmethod
    def _validate(representations: list[Representation]) -> None:
        reference = representations[0].manifest
        reference_objects = tuple(
            (obj.object_id, obj.name, obj.source_start_frame, obj.source_frame_count, obj.master_loop_frames)
            for obj in reference.objects
        )
        for value in representations[1:]:
            manifest = value.manifest
            objects = tuple(
                (obj.object_id, obj.name, obj.source_start_frame, obj.source_frame_count, obj.master_loop_frames)
                for obj in manifest.objects
            )
            if objects != reference_objects:
                raise ValueError(f"object/frame catalogue differs in {value.manifest_path}")
            if manifest.fps != reference.fps or manifest.master_loop_frames != reference.master_loop_frames:
                raise ValueError(f"timing differs in {value.manifest_path}")
            for reference_object, candidate in zip(reference.objects, manifest.objects):
                if not np.allclose(reference_object.bounds_min, candidate.bounds_min, atol=1e-6) or not np.allclose(
                    reference_object.bounds_max, candidate.bounds_max, atol=1e-6
                ):
                    raise ValueError(f"sequence bounds differ for {candidate.name} in {value.manifest_path}")
                if len(candidate.cameras) != len(reference_object.cameras):
                    raise ValueError(f"camera count differs for {candidate.name} in {value.manifest_path}")
                for first, other in zip(reference_object.cameras, candidate.cameras):
                    first_matrix = np.asarray(first.camera_to_world)
                    other_matrix = np.asarray(other.camera_to_world)
                    # level_0 uses a 1808:1360 aspect ratio while the other
                    # levels are 4:3. The converter consequently moved the
                    # ring outward by 7.8 mm, but retained its rotations and
                    # the sequence-wide object bounds. Accept that sub-centimetre
                    # placement difference; larger or rotated rigs are unsafe.
                    if not np.allclose(first_matrix[:3, :3], other_matrix[:3, :3], atol=1e-6) or not np.allclose(
                        first_matrix[:3, 3], other_matrix[:3, 3], atol=0.011
                    ):
                        raise ValueError(f"camera extrinsics differ for {candidate.name} in {value.manifest_path}")

    @property
    def highest(self) -> Representation:
        return self.representations[0]

    @property
    def objects(self) -> tuple[ObjectSequence, ...]:
        return self.highest.manifest.objects

    def representation(self, representation_id: int) -> Representation:
        if not 0 <= int(representation_id) < len(self.representations):
            raise IndexError(f"invalid representation {representation_id}")
        return self.representations[int(representation_id)]

    def object(self, representation_id: int, object_id: int) -> ObjectSequence:
        for obj in self.representation(representation_id).manifest.objects:
            if obj.object_id == object_id:
                return obj
        raise KeyError(object_id)

    def describe(self) -> dict:
        return {
            "root": str(self.root),
            "representations": [
                {
                    "id": value.representation_id,
                    "name": value.name,
                    "manifest": str(value.manifest_path),
                    "width": value.manifest.width,
                    "height": value.manifest.height,
                    "point_ratio": value.point_ratio,
                }
                for value in self.representations
            ],
        }
