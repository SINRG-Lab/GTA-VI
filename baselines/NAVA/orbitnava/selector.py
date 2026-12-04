from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class ViewState:
    position: tuple[float, float, float]
    forward: tuple[float, float, float]

    def normalized_forward(self) -> np.ndarray:
        value = np.asarray(self.forward, dtype=np.float64)
        length = float(np.linalg.norm(value))
        if length <= 1e-9:
            raise ValueError("view forward vector is zero")
        return value / length


@dataclass(frozen=True)
class NavaSelection:
    """One representation ID per complete volumetric object."""

    representations: Mapping[int, int]
    screen_areas: Mapping[int, float]
    weights: Mapping[int, float]
    selected_bytes: int
    budget_bytes: int
    objective: float
    budget_satisfied: bool
    algorithm: str


def quality_values_from_ratios(ratios: Sequence[float]) -> tuple[float, ...]:
    """Build a monotonic quality proxy when geometry PSNR is unavailable.

    NAVA's DP formulation uses geometry PSNR. The reused ORBIT/ViVo assets do
    not carry reconstruction RMS metadata, so their point-density ratios are
    mapped to a logarithmic quality scale. A run can provide measured values to
    :class:`NavaSelector` instead.
    """

    values = tuple(float(value) for value in ratios)
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("representation ratios must be finite and positive")
    floor = min(values)
    return tuple(1.0 + 10.0 * math.log10(value / floor) for value in values)


def _clip_near(polygon: list[np.ndarray], near: float) -> list[np.ndarray]:
    if not polygon:
        return []
    result: list[np.ndarray] = []
    previous = polygon[-1]
    previous_inside = previous[2] >= near
    for current in polygon:
        current_inside = current[2] >= near
        if current_inside != previous_inside:
            amount = (near - previous[2]) / (current[2] - previous[2])
            result.append(previous + amount * (current - previous))
        if current_inside:
            result.append(current)
        previous, previous_inside = current, current_inside
    return result


def _clip_axis(
    polygon: list[tuple[float, float]], axis: int, boundary: float, keep_greater: bool
) -> list[tuple[float, float]]:
    if not polygon:
        return []
    result: list[tuple[float, float]] = []
    previous = polygon[-1]
    previous_inside = previous[axis] >= boundary if keep_greater else previous[axis] <= boundary
    for current in polygon:
        current_inside = current[axis] >= boundary if keep_greater else current[axis] <= boundary
        if current_inside != previous_inside:
            denominator = current[axis] - previous[axis]
            amount = 0.0 if abs(denominator) <= 1e-12 else (boundary - previous[axis]) / denominator
            point = (
                previous[0] + amount * (current[0] - previous[0]),
                previous[1] + amount * (current[1] - previous[1]),
            )
            result.append(point)
        if current_inside:
            result.append(current)
        previous, previous_inside = current, current_inside
    return result


def _polygon_area(polygon: list[tuple[float, float]]) -> float:
    return abs(sum(
        first[0] * second[1] - second[0] * first[1]
        for first, second in zip(polygon, polygon[1:] + polygon[:1])
    )) * 0.5


def projected_screen_area(
    bounds_min: Sequence[float],
    bounds_max: Sequence[float],
    view: ViewState,
    *,
    width: int = 1440,
    height: int = 1440,
    vertical_fov_degrees: float = 90.0,
    near: float = 1e-3,
) -> float:
    """Estimate NAVA's visible screen area from a sequence-wide AABB.

    The box is triangulated, back faces are rejected, and the remaining
    projected triangles are clipped to the viewport. This is the object-level
    visibility term used to normalize NAVA's per-sequence weights.
    """

    if width <= 0 or height <= 0 or not 0.0 < vertical_fov_degrees < 180.0:
        raise ValueError("invalid viewport dimensions or field of view")
    lower = np.asarray(bounds_min, dtype=np.float64)
    upper = np.asarray(bounds_max, dtype=np.float64)
    if lower.shape != (3,) or upper.shape != (3,) or np.any(upper <= lower):
        raise ValueError("invalid object bounds")
    position = np.asarray(view.position, dtype=np.float64)
    forward = view.normalized_forward()
    world_up = np.asarray((0.0, 1.0, 0.0))
    if abs(float(np.dot(forward, world_up))) > 0.98:
        world_up = np.asarray((0.0, 0.0, 1.0))
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)

    corners = np.asarray([
        (lower[0], lower[1], lower[2]), (upper[0], lower[1], lower[2]),
        (upper[0], upper[1], lower[2]), (lower[0], upper[1], lower[2]),
        (lower[0], lower[1], upper[2]), (upper[0], lower[1], upper[2]),
        (upper[0], upper[1], upper[2]), (lower[0], upper[1], upper[2]),
    ])
    # Counter-clockwise when viewed from outside the box.
    triangles = (
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (3, 7, 6), (3, 6, 2),
        (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5),
    )
    relative = corners - position
    camera = np.column_stack((relative @ right, relative @ up, relative @ forward))
    tangent_y = math.tan(math.radians(vertical_fov_degrees) * 0.5)
    tangent_x = tangent_y * width / height
    area = 0.0
    for indices in triangles:
        world = corners[list(indices)]
        normal = np.cross(world[1] - world[0], world[2] - world[0])
        if float(np.dot(normal, position - world.mean(axis=0))) <= 0.0:
            continue
        clipped_3d = _clip_near([camera[index].copy() for index in indices], near)
        if len(clipped_3d) < 3:
            continue
        polygon = [
            (
                (point[0] / (point[2] * tangent_x) + 1.0) * width * 0.5,
                (point[1] / (point[2] * tangent_y) + 1.0) * height * 0.5,
            )
            for point in clipped_3d
        ]
        polygon = _clip_axis(polygon, 0, 0.0, True)
        polygon = _clip_axis(polygon, 0, float(width), False)
        polygon = _clip_axis(polygon, 1, 0.0, True)
        polygon = _clip_axis(polygon, 1, float(height), False)
        if len(polygon) >= 3:
            area += _polygon_area(polygon)
    return min(float(width * height), max(0.0, area))


class ViewportPredictor:
    """Constant linear/angular velocity viewport predictor from NAVA Sec. III-D."""

    def __init__(self) -> None:
        self._samples: list[tuple[float, ViewState]] = []

    def observe(self, timestamp: float, view: ViewState) -> None:
        view.normalized_forward()
        if self._samples and timestamp <= self._samples[-1][0]:
            return
        self._samples.append((float(timestamp), view))
        self._samples = self._samples[-2:]

    def predict(self, timestamp: float) -> ViewState | None:
        if not self._samples:
            return None
        current_time, current = self._samples[-1]
        horizon = max(0.0, float(timestamp) - current_time)
        if len(self._samples) == 1 or horizon <= 0.0:
            return current
        previous_time, previous = self._samples[0]
        elapsed = current_time - previous_time
        if elapsed <= 1e-6:
            return current
        previous_position = np.asarray(previous.position, dtype=np.float64)
        current_position = np.asarray(current.position, dtype=np.float64)
        predicted_position = current_position + (current_position - previous_position) * (horizon / elapsed)

        first = previous.normalized_forward()
        second = current.normalized_forward()
        cross = np.cross(first, second)
        cross_length = float(np.linalg.norm(cross))
        dot = float(np.clip(np.dot(first, second), -1.0, 1.0))
        if cross_length <= 1e-9:
            predicted_forward = second
        else:
            axis = cross / cross_length
            angle = math.atan2(cross_length, dot) * horizon / elapsed
            predicted_forward = (
                second * math.cos(angle)
                + np.cross(axis, second) * math.sin(angle)
                + axis * np.dot(axis, second) * (1.0 - math.cos(angle))
            )
            predicted_forward /= np.linalg.norm(predicted_forward)
        return ViewState(tuple(predicted_position), tuple(predicted_forward))


class NavaSelector:
    """NAVA object-level multiple-choice rate allocation.

    Representation IDs follow the ORBIT convention: zero is highest quality.
    ``dp`` computes the exact Pareto-frontier solution; ``lm`` uses a discrete
    Lagrangian relaxation and a feasibility-preserving marginal upgrade pass.
    """

    def __init__(self, algorithm: str = "dp") -> None:
        normalized = algorithm.strip().lower()
        if normalized not in {"dp", "lm"}:
            raise ValueError("NAVA algorithm must be 'dp' or 'lm'")
        self.algorithm = normalized

    @staticmethod
    def _validate(
        costs: Mapping[int, Sequence[int]], values: Mapping[int, Sequence[float]]
    ) -> tuple[int, ...]:
        object_ids = tuple(sorted(costs))
        if not object_ids or set(object_ids) != set(values):
            raise ValueError("cost and quality metadata must describe the same objects")
        for object_id in object_ids:
            object_costs = tuple(int(value) for value in costs[object_id])
            object_values = tuple(float(value) for value in values[object_id])
            if not object_costs or len(object_costs) != len(object_values):
                raise ValueError(f"invalid representation metadata for object {object_id}")
            if any(value < 0 for value in object_costs) or any(not math.isfinite(value) for value in object_values):
                raise ValueError(f"invalid cost or quality value for object {object_id}")
        return object_ids

    def select(
        self,
        costs: Mapping[int, Sequence[int]],
        values: Mapping[int, Sequence[float]],
        screen_areas: Mapping[int, float],
        budget_bytes: int,
        minimum_representation_id: int = 0,
    ) -> NavaSelection:
        object_ids = self._validate(costs, values)
        minimum_level = int(minimum_representation_id)
        if minimum_level < 0 or any(
            minimum_level >= len(costs[object_id]) for object_id in object_ids
        ):
            raise ValueError("NAVA minimum representation id is outside the ladder")
        areas = {object_id: max(0.0, float(screen_areas.get(object_id, 0.0))) for object_id in object_ids}
        total_area = sum(areas.values())
        weights = {
            object_id: areas[object_id] / total_area if total_area > 0.0 else 0.0
            for object_id in object_ids
        }
        budget = max(0, int(budget_bytes))
        lowest = {object_id: len(costs[object_id]) - 1 for object_id in object_ids}
        minimum_cost = sum(int(costs[object_id][level]) for object_id, level in lowest.items())
        if minimum_cost > budget:
            selected = lowest
        elif self.algorithm == "dp":
            selected = self._select_dp(
                object_ids, costs, values, weights, budget, minimum_level
            )
        else:
            selected = self._select_lm(
                object_ids, costs, values, weights, budget, minimum_level
            )
        selected_bytes = sum(int(costs[object_id][level]) for object_id, level in selected.items())
        objective = sum(weights[object_id] * float(values[object_id][level]) for object_id, level in selected.items())
        return NavaSelection(
            selected, areas, weights, selected_bytes, budget, objective,
            selected_bytes <= budget, self.algorithm,
        )

    @staticmethod
    def _select_dp(
        object_ids, costs, values, weights, budget, minimum_level=0
    ) -> dict[int, int]:
        # (cost, utility, representation tuple). At each layer, discard states
        # dominated by a cheaper state of equal or greater utility.
        states: list[tuple[int, float, tuple[int, ...]]] = [(0, 0.0, ())]
        for object_id in object_ids:
            candidates = []
            for used, utility, selection in states:
                for level in range(minimum_level, len(costs[object_id])):
                    cost = costs[object_id][level]
                    total = used + int(cost)
                    if total <= budget:
                        candidates.append((
                            total,
                            utility + weights[object_id] * float(values[object_id][level]),
                            selection + (level,),
                        ))
            candidates.sort(key=lambda value: (value[0], -value[1], value[2]))
            states = []
            best_utility = -math.inf
            for candidate in candidates:
                if candidate[1] > best_utility + 1e-12:
                    states.append(candidate)
                    best_utility = candidate[1]
            if not states:
                raise ValueError("no feasible NAVA object-level selection")
        best = max(states, key=lambda value: (value[1], -value[0], tuple(-x for x in value[2])))
        return dict(zip(object_ids, best[2]))

    @staticmethod
    def _select_lm(
        object_ids, costs, values, weights, budget, minimum_level=0
    ) -> dict[int, int]:
        def choice(lagrange: float) -> dict[int, int]:
            return {
                object_id: max(
                    range(minimum_level, len(costs[object_id])),
                    key=lambda level: (
                        weights[object_id] * float(values[object_id][level])
                        - lagrange * int(costs[object_id][level]),
                        -int(costs[object_id][level]),
                    ),
                )
                for object_id in object_ids
            }

        lower, upper = 0.0, 1.0
        while sum(int(costs[obj][level]) for obj, level in choice(upper).items()) > budget:
            upper *= 2.0
        feasible = choice(upper)
        for _ in range(64):
            middle = (lower + upper) * 0.5
            candidate = choice(middle)
            used = sum(int(costs[obj][level]) for obj, level in candidate.items())
            if used <= budget:
                feasible, upper = candidate, middle
            else:
                lower = middle

        # Spend any remaining resource on the best discrete marginal utility.
        selected = dict(feasible)
        used = sum(int(costs[obj][level]) for obj, level in selected.items())
        while True:
            upgrades = []
            for object_id, current in selected.items():
                for level in range(minimum_level, current):
                    extra = int(costs[object_id][level]) - int(costs[object_id][current])
                    gain = weights[object_id] * (
                        float(values[object_id][level]) - float(values[object_id][current])
                    )
                    if extra > 0 and gain > 0 and used + extra <= budget:
                        upgrades.append((gain / extra, gain, -extra, object_id, level, extra))
            if not upgrades:
                break
            _, _, _, object_id, level, extra = max(upgrades)
            selected[object_id] = level
            used += extra
        return selected
