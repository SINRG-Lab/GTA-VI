from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class LivoAbrSelection:
    representation_id: int
    selected_kbps: int
    budget_kbps: int
    budget_satisfied: bool


class LivoAbrSelector:
    """Choose one common RGB-D level for the complete LiVo scene.

    Representation zero is highest quality. LiVo has no object-level quality
    allocation: all objects use the same selected representation.
    """

    def select(
        self, level_costs_kbps: Sequence[int], budget_kbps: int,
        minimum_representation_id: int = 0,
    ) -> LivoAbrSelection:
        costs = tuple(int(value) for value in level_costs_kbps)
        if not costs or any(value <= 0 for value in costs):
            raise ValueError("LiVo ABR requires positive level costs")
        minimum = int(minimum_representation_id)
        if minimum < 0 or minimum >= len(costs):
            raise ValueError("LiVo minimum representation is outside the ladder")

        budget = max(0, int(budget_kbps))
        for representation_id in range(minimum, len(costs)):
            cost = costs[representation_id]
            if cost <= budget:
                return LivoAbrSelection(representation_id, cost, budget, True)

        # Measured short clips can have overlapping rates across quality levels.
        lowest = min(range(minimum, len(costs)), key=costs.__getitem__)
        return LivoAbrSelection(lowest, costs[lowest], budget, False)
