"""Viewpoint-aware reward for NeVo's visibility-selected feature blocks.

NeVo chooses blocks using the *predicted* viewport, but quality is experienced
at the *actual* viewport.  Both viewports can be scored with
:class:`~baselines.NeVo.nevo.importance.ImportanceScorer`; this module turns the
two score vectors into a bounded reward:

    sum(actual importance of transmitted blocks) / sum(actual importance)

The result is one for a selection that preserves all content contributing to
the actual image and approaches zero when prediction selects the wrong side of
the volume.  It is deliberately based on neural visibility rather than camera
angle: an equal angular error can expose very different content on different
objects.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np


def _scores(values: Sequence[float], *, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1:
        raise ValueError(f"{name} scores must be one-dimensional")
    if not np.all(np.isfinite(result)) or np.any(result < 0):
        raise ValueError(f"{name} scores must be finite and non-negative")
    return result


@dataclass(frozen=True)
class ViewpointReward:
    """Reward and diagnostics for one predicted/actual viewport pair."""

    reward: float
    selected_blocks: int
    total_blocks: int
    selected_fraction: float
    actual_importance: float
    retained_importance: float
    missed_importance: float
    oracle_important_blocks: int
    oracle_block_recall: float

    def as_dict(self) -> dict:
        return asdict(self)


def viewpoint_reward(
    predicted_scores: Sequence[float],
    actual_scores: Sequence[float],
    *,
    threshold: float = 0.025,
) -> ViewpointReward:
    """Score blocks selected at one viewport against another viewport.

    ``predicted_scores >= threshold`` is the set NeVo would transmit.  The
    returned reward weights misses by their contribution to the actual render,
    so dropping an occluded block is free while dropping a foreground block is
    expensive.  Empty actual viewports receive reward one: there is no visible
    neural content to lose.
    """
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and non-negative")
    predicted = _scores(predicted_scores, name="predicted")
    actual = _scores(actual_scores, name="actual")
    if predicted.shape != actual.shape:
        raise ValueError("predicted and actual score vectors must have the same shape")

    selected = predicted >= threshold
    oracle = actual >= threshold
    actual_importance = float(actual.sum())
    retained = float(actual[selected].sum())
    reward = retained / actual_importance if actual_importance > 0 else 1.0
    oracle_count = int(oracle.sum())
    oracle_recall = (float((selected & oracle).sum()) / oracle_count
                     if oracle_count else 1.0)
    total = int(actual.size)
    return ViewpointReward(
        reward=float(np.clip(reward, 0.0, 1.0)),
        selected_blocks=int(selected.sum()),
        total_blocks=total,
        selected_fraction=float(selected.mean()) if total else 0.0,
        actual_importance=actual_importance,
        retained_importance=retained,
        missed_importance=max(0.0, actual_importance - retained),
        oracle_important_blocks=oracle_count,
        oracle_block_recall=oracle_recall,
    )


def reward_matrix(scores: np.ndarray, *, threshold: float = 0.025) -> np.ndarray:
    """Return ``[actual, predicted]`` rewards for every viewport pair.

    ``scores`` is the ``[viewports, blocks]`` array written by
    ``orbitnevo.importance_cdf``.  The matrix makes prediction-error policies
    testable without marching the model again.
    """
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("scores must have shape [viewports, blocks]")
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("scores must be finite and non-negative")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and non-negative")

    selected = (values >= threshold).astype(np.float64)
    retained = values @ selected.T
    totals = values.sum(axis=1, keepdims=True)
    rewards = np.divide(retained, totals, out=np.ones_like(retained), where=totals > 0)
    return np.clip(rewards, 0.0, 1.0)


def summarize_reward_matrix(scores: np.ndarray, *, threshold: float = 0.025) -> dict:
    """Compact oracle and cross-viewport summary for one frame."""
    values = np.asarray(scores, dtype=np.float64)
    rewards = reward_matrix(values, threshold=threshold)
    diagonal = np.diag(rewards)
    if rewards.shape[0] > 1:
        cross = rewards[~np.eye(rewards.shape[0], dtype=bool)]
    else:
        cross = diagonal
    selected_fraction = (values >= threshold).mean(axis=1)
    return {
        "threshold": float(threshold),
        "viewports": int(values.shape[0]),
        "blocks": int(values.shape[1]),
        "mean_selected_fraction": float(selected_fraction.mean()),
        "oracle_mean_reward": float(diagonal.mean()),
        "cross_view_mean_reward": float(cross.mean()),
        "cross_view_p05_reward": float(np.quantile(cross, 0.05)),
        "cross_view_worst_reward": float(cross.min()),
    }
