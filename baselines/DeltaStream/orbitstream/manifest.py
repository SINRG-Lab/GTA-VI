from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np


MANIFEST_VERSION = 1


def _matrix4(value: Iterable[Iterable[float]]) -> tuple[tuple[float, ...], ...]:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (4, 4) or not np.isfinite(array).all():
        raise ValueError("camera_to_world must be a finite 4x4 matrix")
    return tuple(tuple(float(v) for v in row) for row in array)


@dataclass(frozen=True)
class CameraCalibration:
    camera_id: int
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    camera_to_world: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "camera_to_world", _matrix4(self.camera_to_world))
        if self.camera_id < 0:
            raise ValueError("camera_id must be non-negative")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("camera dimensions must be positive")
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("camera focal lengths must be positive")

    @property
    def intrinsic_matrix(self) -> np.ndarray:
        return np.asarray(
            ((self.fx, 0.0, self.cx), (0.0, self.fy, self.cy), (0.0, 0.0, 1.0)),
            dtype=np.float64,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "width": self.width,
            "height": self.height,
            "intrinsics": {
                "fx": self.fx,
                "fy": self.fy,
                "cx": self.cx,
                "cy": self.cy,
            },
            "camera_to_world": [list(row) for row in self.camera_to_world],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "CameraCalibration":
        intrinsics = value["intrinsics"]
        return cls(
            camera_id=int(value["camera_id"]),
            width=int(value["width"]),
            height=int(value["height"]),
            fx=float(intrinsics["fx"]),
            fy=float(intrinsics["fy"]),
            cx=float(intrinsics["cx"]),
            cy=float(intrinsics["cy"]),
            camera_to_world=value["camera_to_world"],
        )


@dataclass(frozen=True)
class ObjectSequence:
    object_id: int
    name: str
    source_start_frame: int
    source_frame_count: int
    master_loop_frames: int
    rgb_pattern: str
    depth_pattern: str
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    cameras: tuple[CameraCalibration, ...] = field(default_factory=tuple)
    pointcloud_pattern: str = ""
    visualization_ply_pattern: str = ""
    combined_visualization_ply_pattern: str = ""

    def __post_init__(self) -> None:
        if self.object_id < 0 or not self.name:
            raise ValueError("object id and name are required")
        if self.source_frame_count <= 0 or self.master_loop_frames <= 0:
            raise ValueError("loop lengths must be positive")
        if self.master_loop_frames % self.source_frame_count:
            raise ValueError("master loop must contain whole source loops")
        if len({camera.camera_id for camera in self.cameras}) != len(self.cameras):
            raise ValueError(f"duplicate camera id for {self.name}")
        lower = np.asarray(self.bounds_min, dtype=np.float64)
        upper = np.asarray(self.bounds_max, dtype=np.float64)
        if lower.shape != (3,) or upper.shape != (3,) or np.any(upper <= lower):
            raise ValueError(f"invalid sequence bounds for {self.name}")

    def source_frame(self, master_frame: int) -> int:
        return self.source_start_frame + (int(master_frame) % self.source_frame_count)

    def image_paths(self, root: Path, master_frame: int, camera_id: int) -> tuple[Path, Path]:
        values = {
            "object": self.name,
            "camera": int(camera_id),
            "frame": self.source_frame(master_frame),
            "master_frame": int(master_frame) % self.master_loop_frames,
        }
        return root / self.rgb_pattern.format(**values), root / self.depth_pattern.format(**values)

    def pointcloud_path(self, root: Path, master_frame: int, camera_id: int) -> Path:
        if not self.pointcloud_pattern:
            raise ValueError(f"manifest has no point-cloud pattern for {self.name}")
        values = {
            "object": self.name,
            "camera": int(camera_id),
            "frame": self.source_frame(master_frame),
            "master_frame": int(master_frame) % self.master_loop_frames,
        }
        return root / self.pointcloud_pattern.format(**values)

    def visualization_ply_path(
        self, root: Path, master_frame: int, camera_id: int
    ) -> Path:
        if not self.visualization_ply_pattern:
            raise ValueError(f"manifest has no visualization PLY pattern for {self.name}")
        values = {
            "object": self.name,
            "camera": int(camera_id),
            "frame": self.source_frame(master_frame),
            "master_frame": int(master_frame) % self.master_loop_frames,
        }
        return root / self.visualization_ply_pattern.format(**values)

    def combined_visualization_ply_path(self, root: Path, master_frame: int) -> Path:
        if not self.combined_visualization_ply_pattern:
            raise ValueError(f"manifest has no combined PLY pattern for {self.name}")
        values = {
            "object": self.name,
            "frame": self.source_frame(master_frame),
            "master_frame": int(master_frame) % self.master_loop_frames,
        }
        return root / self.combined_visualization_ply_pattern.format(**values)

    def as_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "name": self.name,
            "source_start_frame": self.source_start_frame,
            "source_frame_count": self.source_frame_count,
            "master_loop_frames": self.master_loop_frames,
            "rgb_pattern": self.rgb_pattern,
            "depth_pattern": self.depth_pattern,
            "pointcloud_pattern": self.pointcloud_pattern,
            "visualization_ply_pattern": self.visualization_ply_pattern,
            "combined_visualization_ply_pattern": self.combined_visualization_ply_pattern,
            "bounds_min": list(self.bounds_min),
            "bounds_max": list(self.bounds_max),
            "cameras": [camera.as_dict() for camera in self.cameras],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ObjectSequence":
        return cls(
            object_id=int(value["object_id"]),
            name=str(value["name"]),
            source_start_frame=int(value["source_start_frame"]),
            source_frame_count=int(value["source_frame_count"]),
            master_loop_frames=int(value["master_loop_frames"]),
            rgb_pattern=str(value["rgb_pattern"]),
            depth_pattern=str(value["depth_pattern"]),
            pointcloud_pattern=str(value.get("pointcloud_pattern", "")),
            visualization_ply_pattern=str(value.get("visualization_ply_pattern", "")),
            combined_visualization_ply_pattern=str(
                value.get("combined_visualization_ply_pattern", "")
            ),
            bounds_min=tuple(float(v) for v in value["bounds_min"]),
            bounds_max=tuple(float(v) for v in value["bounds_max"]),
            cameras=tuple(CameraCalibration.from_dict(v) for v in value["cameras"]),
        )


@dataclass(frozen=True)
class DatasetManifest:
    objects: tuple[ObjectSequence, ...]
    width: int = 640
    height: int = 480
    fps: float = 30.0
    block_size: int = 16
    master_loop_frames: int = 600
    depth_unit: str = "millimetres"
    pointcloud_format: str = "npz-f32-xyz-u8-rgb-u32-pixel"
    pointcloud_space: str = "camera"
    visualization_ply_format: str = "binary-little-endian-ply-f32-xyz-normal-u8-rgb"
    visualization_ply_space: str = "world"
    version: int = MANIFEST_VERSION
    calibration_hash: str = ""
    capture_scope: str = "object"
    cameras_per_object: int = 4

    def __post_init__(self) -> None:
        if self.version != MANIFEST_VERSION:
            raise ValueError(f"unsupported manifest version {self.version}")
        if self.width <= 0 or self.height <= 0 or self.fps <= 0:
            raise ValueError("invalid stream dimensions or rate")
        if self.width % self.block_size or self.height % self.block_size:
            raise ValueError("dimensions must be divisible by the block size")
        if len({obj.object_id for obj in self.objects}) != len(self.objects):
            raise ValueError("duplicate object id")
        if len({obj.name for obj in self.objects}) != len(self.objects):
            raise ValueError("duplicate object name")
        if self.capture_scope not in ("object", "scene"):
            raise ValueError("unknown camera capture scope")
        if self.capture_scope == "scene" and (
            len(self.objects) != 1 or not self.objects[0].cameras
        ):
            raise ValueError("scene capture requires one sequence with a shared camera rig")
        for obj in self.objects:
            if self.capture_scope == "object" and (
                self.cameras_per_object < 1 or len(obj.cameras) != self.cameras_per_object
            ):
                raise ValueError(f"{obj.name} must have {self.cameras_per_object} cameras")
            for camera in obj.cameras:
                if (camera.width, camera.height) != (self.width, self.height):
                    raise ValueError(f"camera dimensions differ for {obj.name}")
        calculated = self.compute_calibration_hash()
        if self.calibration_hash and self.calibration_hash != calculated:
            raise ValueError("calibration hash does not match manifest")
        object.__setattr__(self, "calibration_hash", calculated)

    @property
    def stream_count(self) -> int:
        return sum(len(obj.cameras) for obj in self.objects)

    def compute_calibration_hash(self) -> str:
        calibration = [
            {
                "object_id": obj.object_id,
                "bounds_min": list(obj.bounds_min),
                "bounds_max": list(obj.bounds_max),
                "cameras": [camera.as_dict() for camera in obj.cameras],
            }
            for obj in self.objects
        ]
        encoded = json.dumps(calibration, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "capture_scope": self.capture_scope,
            **({"cameras_per_object": self.cameras_per_object} if self.capture_scope == "object" else {}),
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "block_size": self.block_size,
            "master_loop_frames": self.master_loop_frames,
            "depth_unit": self.depth_unit,
            "pointcloud_format": self.pointcloud_format,
            "pointcloud_space": self.pointcloud_space,
            "visualization_ply_format": self.visualization_ply_format,
            "visualization_ply_space": self.visualization_ply_space,
            "calibration_hash": self.calibration_hash,
            "objects": [obj.as_dict() for obj in self.objects],
        }

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "DatasetManifest":
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            version=int(value["version"]),
            capture_scope=value.get("capture_scope", "object"),
            cameras_per_object=int(value.get("cameras_per_object", 4)),
            width=int(value["width"]),
            height=int(value["height"]),
            fps=float(value["fps"]),
            block_size=int(value["block_size"]),
            master_loop_frames=int(value["master_loop_frames"]),
            depth_unit=str(value["depth_unit"]),
            pointcloud_format=str(value.get(
                "pointcloud_format", "npz-f32-xyz-u8-rgb-u32-pixel")),
            pointcloud_space=str(value.get("pointcloud_space", "camera")),
            visualization_ply_format=str(value.get(
                "visualization_ply_format",
                "binary-little-endian-ply-f32-xyz-normal-u8-rgb",
            )),
            visualization_ply_space=str(value.get("visualization_ply_space", "world")),
            calibration_hash=str(value.get("calibration_hash", "")),
            objects=tuple(ObjectSequence.from_dict(v) for v in value["objects"]),
        )
