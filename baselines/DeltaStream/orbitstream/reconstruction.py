from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .protocol import ConnectionHeader, Frame, FrameRecord, FrameType


@dataclass(frozen=True)
class PointCloud:
    """Packed camera- or world-space point cloud.

    Positions are float32 metres and colors are uint8 RGB.  Keeping both as
    packed arrays mirrors the native/Unity boundary and avoids one managed
    object allocation per point.
    """

    positions: np.ndarray
    colors: np.ndarray

    def __post_init__(self) -> None:
        positions = np.ascontiguousarray(self.positions, dtype=np.float32)
        colors = np.ascontiguousarray(self.colors, dtype=np.uint8)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("positions must have shape (N, 3)")
        if colors.shape != positions.shape:
            raise ValueError("colors must have shape (N, 3)")
        if not np.isfinite(positions).all():
            raise ValueError("positions contain non-finite values")
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "colors", colors)

    @classmethod
    def empty(cls) -> "PointCloud":
        return cls(np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8))

    @property
    def point_count(self) -> int:
        return int(self.positions.shape[0])

    def append(self, other: "PointCloud") -> "PointCloud":
        if self.point_count == 0:
            return other
        if other.point_count == 0:
            return self
        return PointCloud(
            np.concatenate((self.positions, other.positions), axis=0),
            np.concatenate((self.colors, other.colors), axis=0),
        )


def unproject_rgbd(
    rgb: np.ndarray,
    depth_mm: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> PointCloud:
    rgb = np.asarray(rgb, dtype=np.uint8)
    depth = np.asarray(depth_mm)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or depth.shape != rgb.shape[:2]:
        raise ValueError("RGB and depth dimensions differ")
    rows, cols = np.nonzero(depth)
    if rows.size == 0:
        return PointCloud.empty()
    z = depth[rows, cols].astype(np.float32) * np.float32(0.001)
    x = (cols.astype(np.float32) - np.float32(cx)) * z / np.float32(fx)
    y = (rows.astype(np.float32) - np.float32(cy)) * z / np.float32(fy)
    return PointCloud(np.column_stack((x, y, z)), rgb[rows, cols])


def load_reconstructed_pointcloud(path: Path) -> tuple[PointCloud, np.ndarray]:
    """Load the converter's lossless camera-space cloud and pixel mapping."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as value:
        positions = np.ascontiguousarray(value["positions"], dtype=np.float32)
        colors = np.ascontiguousarray(value["colors"], dtype=np.uint8)
        pixels = np.ascontiguousarray(value["pixels"], dtype=np.uint32)
    cloud = PointCloud(positions, colors)
    if pixels.shape != (cloud.point_count,):
        raise ValueError(f"invalid point/pixel mapping: {path}")
    if pixels.size and np.any(pixels[1:] <= pixels[:-1]):
        raise ValueError(f"point/pixel mapping must be strictly increasing: {path}")
    return cloud, pixels


class ReconstructionState:
    """Ordered per-(object,camera) MetaStream/DeltaStream reconstruction."""

    def __init__(self, header: ConnectionHeader):
        self.header = header
        self._calibrations = {
            (obj.object_id, camera.camera_id): camera
            for obj in header.objects
            for camera in obj.cameras
        }
        self._camera_clouds: dict[tuple[int, int], PointCloud] = {}
        self.last_frame_id = -1

    def reset(self) -> None:
        self._camera_clouds.clear()
        self.last_frame_id = -1

    def apply(
        self,
        frame: Frame,
        decode_draco: Callable[[bytes], PointCloud],
    ) -> dict[int, PointCloud]:
        if frame.frame_id != self.last_frame_id + 1:
            raise ValueError(
                f"dependency frame out of order: expected {self.last_frame_id + 1}, "
                f"received {frame.frame_id}"
            )
        if frame.frame_id == 0 and frame.frame_type is not FrameType.KEYFRAME:
            raise ValueError("a run must begin with a keyframe")
        seen: set[tuple[int, int]] = set()
        for record in frame.records:
            key = (record.object_id, record.camera_id)
            if key in seen:
                raise ValueError(f"duplicate record for stream {key}")
            if key not in self._calibrations:
                raise ValueError(f"unknown stream {key}")
            seen.add(key)
            residual = decode_draco(record.draco) if record.draco else PointCloud.empty()
            if residual.point_count != record.point_count:
                raise ValueError(
                    f"decoded point count differs for {key}: "
                    f"{residual.point_count} != {record.point_count}"
                )
            if frame.frame_type is FrameType.KEYFRAME:
                if record.removal_blocks or record.motions:
                    raise ValueError("keyframes cannot contain delta operations")
                self._camera_clouds[key] = residual
            else:
                if key not in self._camera_clouds:
                    raise ValueError(f"delta precedes keyframe for stream {key}")
                self._camera_clouds[key] = self._apply_delta(
                    self._camera_clouds[key], residual, record
                )
        expected = set(self._calibrations)
        if seen != expected:
            missing = sorted(expected - seen)
            raise ValueError(f"frame omits streams: {missing[:4]}")
        self.last_frame_id = frame.frame_id
        return self.world_clouds()

    def _apply_delta(
        self, previous: PointCloud, residual: PointCloud, record: FrameRecord
    ) -> PointCloud:
        calibration = self._calibrations[(record.object_id, record.camera_id)]
        points = previous.positions
        z = points[:, 2]
        valid = z > 0
        u = np.full(points.shape[0], -1.0, np.float32)
        v = np.full(points.shape[0], -1.0, np.float32)
        u[valid] = points[valid, 0] / z[valid] * calibration.fx + calibration.cx
        v[valid] = points[valid, 1] / z[valid] * calibration.fy + calibration.cy
        blocks_per_row = self.header.width // self.header.block_size
        in_image = (
            valid
            & (u >= 0)
            & (v >= 0)
            & (u < self.header.width)
            & (v < self.header.height)
        )
        block_indices = np.full(points.shape[0], -1, np.int64)
        block_indices[in_image] = (
            np.floor(v[in_image] / self.header.block_size).astype(np.int64)
            * blocks_per_row
            + np.floor(u[in_image] / self.header.block_size).astype(np.int64)
        )

        # DeltaStream translates points selected by each source block, then
        # removes every point in the published changed blocks and appends the
        # residual. A motion source can overlap a removal block; the translated
        # copy remains, matching the reference desktop client.
        moved_positions: list[np.ndarray] = []
        moved_colors: list[np.ndarray] = []
        for motion in record.motions:
            x0 = motion.source_x - self.header.block_size / 2
            y0 = motion.source_y - self.header.block_size / 2
            selected = (
                in_image
                & (u >= x0)
                & (u < x0 + self.header.block_size)
                & (v >= y0)
                & (v < y0 + self.header.block_size)
            )
            if selected.any():
                translated = points[selected].copy()
                translated += np.asarray(
                    (motion.delta_x, motion.delta_y, motion.delta_z), np.float32
                )
                moved_positions.append(translated)
                moved_colors.append(previous.colors[selected])

        if record.removal_blocks:
            keep = ~np.isin(block_indices, np.asarray(record.removal_blocks, np.int64))
        else:
            keep = np.ones(points.shape[0], dtype=bool)
        clouds = []
        colors = []
        if moved_positions:
            clouds.extend(moved_positions)
            colors.extend(moved_colors)
        if residual.point_count:
            clouds.append(residual.positions)
            colors.append(residual.colors)
        if keep.any():
            clouds.append(previous.positions[keep])
            colors.append(previous.colors[keep])
        if not clouds:
            return PointCloud.empty()
        return PointCloud(np.concatenate(clouds), np.concatenate(colors))

    def world_clouds(self) -> dict[int, PointCloud]:
        merged: dict[int, PointCloud] = {}
        for (object_id, camera_id), cloud in self._camera_clouds.items():
            calibration = self._calibrations[(object_id, camera_id)]
            matrix = np.asarray(calibration.camera_to_world, dtype=np.float32)
            world = cloud.positions @ matrix[:3, :3].T + matrix[:3, 3]
            transformed = PointCloud(world, cloud.colors)
            merged[object_id] = merged.get(object_id, PointCloud.empty()).append(transformed)
        return merged
