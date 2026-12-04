from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np

from baselines.DeltaStream.orbitstream.manifest import ObjectSequence


@dataclass(frozen=True)
class Tile:
    object_id: int
    tile_id: int
    index: tuple[int, int, int]
    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]
    point_count: int = 0

    @property
    def center(self) -> np.ndarray:
        return (np.asarray(self.minimum) + np.asarray(self.maximum)) * 0.5

    @property
    def extent(self) -> np.ndarray:
        return np.asarray(self.maximum) - np.asarray(self.minimum)


@dataclass(frozen=True)
class ViewState:
    position: tuple[float, float, float]
    forward: tuple[float, float, float]

    def normalized_forward(self) -> np.ndarray:
        result = np.asarray(self.forward, dtype=np.float64)
        length = float(np.linalg.norm(result))
        if length <= 1e-9:
            raise ValueError("view forward vector is zero")
        return result / length


@dataclass(frozen=True)
class SelectionResult:
    # quality maps tile_id to representation 0..4. Absent tiles are not sent.
    quality: Mapping[int, int]
    estimated_bytes: int
    budget_bytes: int
    budget_satisfied: bool
    visible_tiles: int


def object_tiles(obj: ObjectSequence, grid: int = 4) -> tuple[Tile, ...]:
    if grid <= 0 or grid > 16:
        raise ValueError("tile grid must be in [1, 16]")
    lower = np.asarray(obj.bounds_min, dtype=np.float64)
    upper = np.asarray(obj.bounds_max, dtype=np.float64)
    size = (upper - lower) / grid
    result = []
    for x in range(grid):
        for y in range(grid):
            for z in range(grid):
                tile_id = x * grid * grid + y * grid + z
                minimum = lower + np.asarray((x, y, z)) * size
                maximum = minimum + size
                result.append(Tile(obj.object_id, tile_id, (x, y, z), tuple(minimum), tuple(maximum)))
    return tuple(result)


def assign_tiles(positions: np.ndarray, minimum: Iterable[float], maximum: Iterable[float], grid: int = 4) -> np.ndarray:
    """Assign world-space points to stable tile IDs, including upper faces."""
    points = np.asarray(positions, dtype=np.float64)
    lower = np.asarray(tuple(minimum), dtype=np.float64)
    upper = np.asarray(tuple(maximum), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or np.any(upper <= lower):
        raise ValueError("invalid points or bounds")
    normalized = (points - lower) / (upper - lower)
    indices = np.floor(normalized * grid).astype(np.int32)
    np.clip(indices, 0, grid - 1, out=indices)
    return indices[:, 0] * grid * grid + indices[:, 1] * grid + indices[:, 2]


def _ray_box_distance(origin: np.ndarray, target: np.ndarray, tile: Tile) -> float | None:
    direction = target - origin
    distance = float(np.linalg.norm(direction))
    if distance <= 1e-9:
        return 0.0
    direction /= distance
    lower, upper = np.asarray(tile.minimum), np.asarray(tile.maximum)
    near, far = -math.inf, math.inf
    for axis in range(3):
        if abs(direction[axis]) <= 1e-12:
            if origin[axis] < lower[axis] or origin[axis] > upper[axis]:
                return None
            continue
        first = (lower[axis] - origin[axis]) / direction[axis]
        second = (upper[axis] - origin[axis]) / direction[axis]
        near = max(near, min(first, second))
        far = min(far, max(first, second))
    if far < max(near, 0.0) or near > distance:
        return None
    return max(near, 0.0)


class ViVoSelector:
    """ViVo's DV -> VV -> OV policy plus global throughput degradation.

    Representation IDs are ordered from 0 (best) to the last published level
    (lowest). The original ViVo paper used five 100/80/60/40/20-percent PDLs.
    ORBIT may publish extra lower fallback levels; the original DV/VV/OV rules
    still choose among the first five ranks and throughput adaptation can
    continue degrading through all published levels.
    """

    def __init__(
        self,
        grid: int = 4,
        *,
        distance_thresholds: tuple[float, float, float, float] = (1.6, 2.1, 2.6, 3.1),
        view_half_angles: tuple[float, float, float] = (30.0, 45.0, 60.0),
        occlusion_alpha: tuple[float, float, float] = (0.6, 1.0, 3.0),
        occlusion_beta: float = 0.8,
    ):
        if grid <= 0:
            raise ValueError("grid must be positive")
        self.grid = grid
        self.distance_thresholds = distance_thresholds
        self.view_half_angles = view_half_angles
        self.occlusion_alpha = occlusion_alpha
        self.occlusion_beta = occlusion_beta

    def select(
        self,
        obj: ObjectSequence,
        view: ViewState,
        point_counts: Mapping[int, int],
        representation_ratios: Iterable[float],
        budget_bytes: int,
        *,
        bytes_per_point: float = 8.0,
    ) -> SelectionResult:
        tiles = tuple(
            Tile(tile.object_id, tile.tile_id, tile.index, tile.minimum, tile.maximum, int(point_counts.get(tile.tile_id, 0)))
            for tile in object_tiles(obj, self.grid)
        )
        position = np.asarray(view.position, dtype=np.float64)
        forward = view.normalized_forward()
        object_scale = float(np.max(np.asarray(obj.bounds_max) - np.asarray(obj.bounds_min)))
        ratios = tuple(float(value) for value in representation_ratios)
        if not ratios or len(ratios) > 255 or any(value <= 0 for value in ratios):
            raise ValueError("ViVo requires 1 through 255 positive representation ratios")
        max_level = len(ratios) - 1

        quality: dict[int, int] = {}
        # DV: choose the initial PDL from normalized viewer distance.
        for tile in tiles:
            if tile.point_count <= 0:
                continue
            distance = float(np.linalg.norm(tile.center - position)) / max(object_scale, 1e-9)
            level = sum(distance >= threshold for threshold in self.distance_thresholds)

            # VV: three nested virtual frusta (60/90/120 degrees full angle).
            direction = tile.center - position
            length = float(np.linalg.norm(direction))
            cosine = float(np.dot(direction / max(length, 1e-9), forward))
            angle = math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))
            if angle > self.view_half_angles[2]:
                continue
            if angle > self.view_half_angles[1]:
                level += 2
            elif angle > self.view_half_angles[0]:
                level += 1

            # OV: potential occluders are the 26 neighboring cells intersected
            # by the camera-to-cell ray before the target cell.
            occluders = []
            target_distance = float(np.linalg.norm(tile.center - position))
            for other in tiles:
                if other.tile_id == tile.tile_id or other.point_count <= 0:
                    continue
                if max(abs(a - b) for a, b in zip(tile.index, other.index)) > 1:
                    continue
                hit = _ray_box_distance(position, tile.center, other)
                if hit is not None and hit < target_distance:
                    occluders.append(other)
            if occluders:
                ratio = max(other.point_count for other in occluders) / max(tile.point_count, 1)
                scaled = self.occlusion_beta ** (len(occluders) - 1)
                reduction = 0
                for threshold in self.occlusion_alpha:
                    if ratio >= threshold * scaled:
                        reduction += 1
                level += reduction
            quality[tile.tile_id] = min(max_level, level)

        def estimated_bytes() -> int:
            return int(math.ceil(sum(point_counts.get(tile_id, 0) * ratios[level] * bytes_per_point for tile_id, level in quality.items())))

        estimate = estimated_bytes()
        # ViVo's throughput adaptation globally reduces PDLs until the chosen
        # cells fit. At the lowest PDL, backpressure is retained instead of
        # dropping visible dependency data.
        while estimate > budget_bytes and any(level < max_level for level in quality.values()):
            quality = {
                tile_id: min(max_level, level + 1)
                for tile_id, level in quality.items()
            }
            estimate = estimated_bytes()
        return SelectionResult(quality, estimate, max(0, int(budget_bytes)), estimate <= budget_bytes, len(quality))
