"""Cross-segment ladder state persistence and segment-level QoE.

Split out of the original util.py; vstream.util re-exports everything.
"""
import json
import os
import random
import re
import shutil
import time
from pathlib import Path
import subprocess
import cv2
import joblib
import numpy as np
from matplotlib import pyplot as plt
import open3d as o3d
import pulp
from skimage.metrics import structural_similarity as ssim
from typing import List, Literal, Optional, Dict, Tuple, Any, Set
import math


def load_state(state_path: Path, objects: list[str]) -> dict:
    if not state_path.exists():
        return {"prev_kept_ids": {o: [] for o in objects}}
    s = json.loads(state_path.read_text())
    # normalize missing keys
    pk = s.get("prev_kept_ids", {})
    for o in objects:
        pk.setdefault(o, [])
    s["prev_kept_ids"] = pk
    return s

def save_state_atomic(state_path: Path, state: dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(state_path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(state_path)

def stall_cost_from_state(state: str) -> float:
    """Severity of an object's playback state.

    Must agree with STALL_LEVEL_WEIGHT in vstream/evaluation/QoE.py: a missing
    object (nothing on screen) hurts more than a frozen one (stale content still
    visible). This used to return the two the other way round.
    """
    s = (state or "OK").strip().upper()
    if s == "OK":
        return 0.0
    if s == "FROZEN":
        return 0.6
    return 1.0

def qoe_for_segment(
    quality_by_obj: Dict[str, float],                 # obj -> q_o,n  (PSNR-like)
    prev_quality_by_obj: Optional[Dict[str, float]],  # obj -> q_o,n-1
    *,
    switch_penalty: float = 0.0,                      # β (your switch beta)
    # ---- stall inputs ----
    stall_state_by_obj: Optional[Dict[str, str]] = None,   # obj -> bufferState
    stall_dur_by_obj: Optional[Dict[str, float]] = None,   # obj -> segmentStallDurationSec (seconds)

    stall_lambda: float = 20.0,                              # λ
    stall_beta: float = 2.0,                                # exponent on duration
    stall_gamma: float = 1.3,                               # outer exponent
) -> Tuple[float, Dict[str, float]]:
    # ----------------
    # quality term
    # ----------------
    quality_term = 0.0
    for o, q in quality_by_obj.items():
        q = float(q)
        if not math.isfinite(q):
            continue
        quality_term += q

    # ----------------
    # switch term (only penalize drops)
    # ----------------
    switch_term = 0.0
    if prev_quality_by_obj is not None and switch_penalty > 0.0:
        for o, q_new in quality_by_obj.items():
            if o not in prev_quality_by_obj:
                continue
            q_prev = float(prev_quality_by_obj[o])
            q_new = float(q_new)
            if not (math.isfinite(q_prev) and math.isfinite(q_new)):
                continue
            if q_prev > q_new:
                switch_term += float(switch_penalty) * (q_prev - q_new)

    # ----------------
    # stall term
    # ----------------
    stall_term = 0.0
    if stall_lambda > 0.0 and (stall_state_by_obj or stall_dur_by_obj):
        # fallback weights: uniform over objects that exist in quality_by_obj

        agg = 0.0
        for o in quality_by_obj.keys():
            state = (stall_state_by_obj or {}).get(o, "OK")
            L = float((stall_dur_by_obj or {}).get(o, 0.0) or 0.0)

            c = stall_cost_from_state(state)
            if c <= 0.0 or L <= 0.0:
                continue

            # nonlinear mapping on stall duration
            agg += c * (L ** float(stall_beta))

        if agg > 0.0:
            stall_term = float(stall_lambda) * (agg ** float(stall_gamma))

    qoe_t = quality_term - switch_term - stall_term
    return qoe_t, {
        "quality_term": float(quality_term),
        "switch_term": float(switch_term),
        "stall_term": float(stall_term),
    }
