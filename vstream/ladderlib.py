"""Ladder building blocks: rep ids, MCKP solver, MPD writing, encode helpers.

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


def compute_bitrate(total_bits, num_frames, fps):
    duration_sec = num_frames / fps
    return total_bits / duration_sec / 1000  # kbps

def run(cmd):
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)

def get_size_bytes(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0

def run_draco(cmd):
    print(" ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr)
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")
    return res

def parse_mtl_textures(mtl_path: str):
    """
    Return a set of texture paths referenced in an MTL file.
    Only copies the file basename; assumes textures live next to the original MTL.
    Handles common map_* entries and ignores options like -s, -o, -bm, etc.
    """
    tex_files = set()
    if not os.path.isfile(mtl_path):
        return tex_files

    map_keys = {
        "map_kd", "map_ka", "map_ks", "map_ke", "map_bump", "bump",
        "map_d", "map_ns", "map_pr", "map_pm", "map_ps", "map_norm", "norm"
    }

    with open(mtl_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            if not parts:
                continue

            key = parts[0].lower()
            if key not in map_keys:
                continue

            tex_path = parts[-1]
            # Remove quotes if present
            tex_path = tex_path.strip("\"'")
            tex_files.add(tex_path)

    return tex_files

def ensure_mtllib(obj_path: str, mtl_file_name: str):
    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    new_lines = []
    for ln in lines:
        if ln.strip().lower().startswith("mtllib "):
            continue
        new_lines.append(ln)

    # Insert mtllib near the top (after initial comments if any)
    insert_idx = 0
    while insert_idx < len(new_lines) and new_lines[insert_idx].lstrip().startswith("#"):
        insert_idx += 1

    new_lines.insert(insert_idx, f"mtllib {mtl_file_name}\n")

    with open(obj_path, "w", encoding="utf-8") as f:
        f.writelines(new_lines)

def make_rep_id(p: dict) -> str:
    return f"r_res{p['resolution']}_crf{p['crf']}_qp{p['qp']}"

def solve_mckp_dp(
    kept_reps_by_obj: Dict[str, List[Any]],  # List[Rep]
    prev_rep_by_obj: Optional[Dict[str, Any]],  # Dict[obj -> Rep]
    w_bar: Dict[str, float],
    B_mbps: float,
    delta: float = 0.1,
    prev_choice_id: Dict[str, str] | None = None,
    switch_penalty: float = 0.0,

    # ---- Stall inputs (provided by caller) ----
    stall_state_by_obj: Dict[str, str] | None = None,   # obj -> {"OK","FROZEN","MISSING"}
    stall_dur_by_obj: Dict[str, int] | None = None,     # obj -> consecutive stall time (1s segments)
    stall_lambda: float = 0.0,                          # λ
    stall_gamma: float = 2.0,                           # γ (importance amplification)
    stall_beta: float = 1.3,                            # β (duration amplification)
) -> Tuple[float, float, Dict[str, Any], float]:
    """
    DP for Multiple-Choice Knapsack:
      - Choose exactly 1 rep per object
      - total bitrate <= B_mbps
      - maximize sum w_bar[o] * quality - switch_penalty - stall_penalty

    Switch penalty (downswitch-only, safe):
      v -= w_o * switch_penalty * max(0, Q_prev - Q)

    Stall penalty (per-object):
      cost(OK)=0.0, cost(FROZEN)=0.6, cost(MISSING)=1.0
      L_o = stall_dur_by_obj[o] (seconds, 1s segments)

      stall_penalty(t) = stall_lambda * sum_o (w_o * cost(state_o))^stall_gamma * (L_o^stall_beta)

    Returns:
      total_bitrate, total_value, chosen_rep_by_obj, stall_penalty_t
    """

    def stall_cost(state: str | None) -> float:
        if state == "FROZEN":
            return 0.6
        if state == "MISSING":
            return 1.0
        return 0.0

    objs = list(kept_reps_by_obj.keys())
    O = len(objs)
    W = int(math.floor(B_mbps / delta + 1e-9))
    NEG = -1e18

    # --------------------------
    # Compute stall penalty for this 1-second segment (caller provides states + durations)
    # --------------------------
    stall_penalty_t = 0.0
    if (
        stall_lambda > 0.0
        and stall_state_by_obj is not None
        and stall_dur_by_obj is not None
    ):
        lam = float(stall_lambda)
        gam = float(stall_gamma)
        bet = float(stall_beta)

        acc = 0.0
        for o in objs:
            w = float(w_bar.get(o, 0.0))
            c = float(stall_cost(stall_state_by_obj.get(o)))
            L = float(stall_dur_by_obj.get(o, 0))

            if c <= 0.0 or L <= 0.0:
                continue

            # per-object separable nonlinear form: (w*c)^γ * L^β
            acc += (w * c) ** gam * (L ** bet)

        stall_penalty_t = lam * acc

    # --------------------------
    # DP init
    # --------------------------
    dp = [[NEG] * (W + 1) for _ in range(O + 1)]
    parent: List[List[Tuple[int, int] | None]] = [[None] * (W + 1) for _ in range(O + 1)]
    dp[0][0] = 0.0

    # --------------------------
    # DP transitions
    # --------------------------
    for oi in range(1, O + 1):
        o = objs[oi - 1]
        reps = kept_reps_by_obj[o]
        w_obj = float(w_bar.get(o, 0.0))
        prev_id = prev_choice_id.get(o) if prev_choice_id else None
        prev_rep = prev_rep_by_obj.get(o) if prev_rep_by_obj else None

        for k in range(W + 1):
            if dp[oi - 1][k] <= NEG / 2:
                continue

            for i, rep in enumerate(reps):
                b = float(rep.bitrate_mbps)
                wt = int(math.floor(b / delta + 1e-9))
                nk = k + wt
                if nk > W:
                    continue

                # value: weighted quality - switching penalty
                v = w_obj * float(rep.quality)

                # switch penalty (downswitch-only), safe if prev_rep missing
                if prev_id is not None and rep.rep_id != prev_id and prev_rep is not None:
                    dq = max(0.0, float(prev_rep.quality) - float(rep.quality))
                    v -= w_obj * float(switch_penalty) * dq

                nv = dp[oi - 1][k] + v
                if nv > dp[oi][nk]:
                    dp[oi][nk] = nv
                    parent[oi][nk] = (k, i)

    # pick best feasible k
    best_k = max(range(W + 1), key=lambda k: dp[O][k])
    best_v = dp[O][best_k]

    # subtract stall penalty (QoE)
    best_v -= float(stall_penalty_t)
    print(f"MCKP: total value={best_v:.3f}, stall_penalty={stall_penalty_t:.3f}")
    # reconstruct
    chosen: Dict[str, Any] = {}
    k = best_k
    for oi in range(O, 0, -1):
        o = objs[oi - 1]
        pk_i = parent[oi][k]
        if pk_i is None:
            raise RuntimeError(f"MCKP infeasible at oi={oi}, k={k}. Increase B or ensure reps exist.")
        pk, idx = pk_i
        chosen[o] = kept_reps_by_obj[o][idx]
        k = pk

    total_b = sum(float(chosen[o].bitrate_mbps) for o in objs)
    return total_b, float(best_v), chosen

def write_ladder(
    *,
    out: dict,
    weight: Dict[str, float],
    t: int,
    files_root: Path,
    start_idxs: Dict[str, int],
    n_frames: int,
    fps: int,
    mpd_path: Path | None = None,
    object_sources: Dict[str, str] | None = None,
    quality_estimator: str | None = None,
    bitrate_source: str | None = None,
):
    """
    Writes an MPD-like JSON manifest for object-level streaming.
    Client can use it to pick reps per object and request the corresponding assets.

    Media is shared across logical segments:
      files_root / media / <obj> / <rep_id> / ...
    Only the small menu.json is versioned under t_N.
    """
    t_dir = files_root / f"t_{t:02d}"
    seg_dur_s = n_frames / float(fps)

    mpd: Dict[str, Any] = {
        "type": "object-dash-like",
        "version": 1,
        "segment": {
            "t": int(t),
            "fps": int(fps),
            "n_frames": int(n_frames),
            "duration_s": seg_dur_s,
            # Objects advance through their own sequences and wrap at their own
            # periods, so start_number below is per object and per segment; a
            # single scene-wide source_segment no longer describes it.
            "source_segment": int(t),
            "loop": True,
        },
        "objects": {},
    }

    if bitrate_source is not None:
        mpd["bitrateSource"] = bitrate_source
    if quality_estimator is not None:
        mpd["qualityEstimator"] = quality_estimator

    for o, reps in out["chosen_reps"].items():
        source = (object_sources or {}).get(o, o)
        obj_entry: Dict[str, Any] = {
            "start_number": int(start_idxs[o]),
            "weight": weight[o],
            "representations": [],
        }
        if source != o:
            obj_entry["source_object"] = source

        for rep in reps:
            meta = rep.meta or {}
            rep_id = getattr(rep, "rep_id", None) or rep_tag(rep)

            rep_dir = files_root / "media" / source / rep_id

            # ---- texture ----
            # You link/copy the MP4 into rep_dir in your packager (optional). If not, you can point to cache.
            w = int(meta.get("resolution"))
            crf = int(meta.get("crf"))
            # Must match create_ladder.texture_media_name: the rep directory is
            # shared across segments, so the clip for THIS segment is identified
            # by its first frame. A bare glob would pick another segment's clip.
            start_frame = int(start_idxs[o])
            tex_stem = f"{source}_fr{start_frame:04d}_w{w}_crf{crf}"
            # Normal corpus path: independently encoded groups are published in
            # playback order. Fallback encoding still produces one legacy MP4.
            tex_paths = [
                path for path in sorted(rep_dir.glob(f"{tex_stem}_part*.mp4"))
                if path.exists()
            ]
            if not tex_paths:
                legacy_tex_path = rep_dir / f"{tex_stem}.mp4"
                tex_paths = [legacy_tex_path] if legacy_tex_path.exists() else []
            media_url = f"/files/media/{source}/{rep_id}"
            tex_urls = [f"{media_url}/{path.name}" for path in tex_paths]
            single_tex_path = tex_paths[0] if len(tex_paths) == 1 else None

            # ---- geometry ----
            # We store geometry per-frame drc: <o>_frXXXX_qp..drc
            # Provide a pattern so client can request frames/segments.
            qp = int(meta.get("qp", 0))

            geom_pattern = f"{source}_fr%04d_qp{qp}.drc"
            mtl_pattern = f"{source}_fr%04d.obj.mtl"
            # start_number (above) tells the client which frames this segment
            # covers, so the %04d patterns resolve against the right files.
            obj_entry["representations"].append({
                "id": rep_id,
                "predicted": {
                    "bitrate_mbps": float(rep.bitrate_mbps),
                    "quality": float(rep.quality),
                },
                "knobs": {
                    "resolution": w,
                    "crf": crf,
                    "qp": qp,
                },
                "paths": {
                    "base_dir": str(rep_dir.as_posix()),
                    "texture_mp4s": [str(path.as_posix()) for path in tex_paths],
                    "texture_urls": tex_urls,
                    # Backward compatibility for a genuinely single-file
                    # texture (the fallback encoder or a one-group segment).
                    "texture_mp4": (
                        str(single_tex_path.as_posix()) if single_tex_path else None
                    ),
                    "texture_url": tex_urls[0] if len(tex_urls) == 1 else None,
                    "geometry_drc_pattern": geom_pattern,
                    "geometry_url_pattern": f"{media_url}/{geom_pattern}",
                    "mtl_pattern": mtl_pattern,
                }
            })

        mpd["objects"][o] = obj_entry

    if mpd_path is None:
        mpd_path = t_dir / "menu.json"

    mpd_path.parent.mkdir(parents=True, exist_ok=True)
    # atomic publish: never expose a half-written manifest to the server/client
    tmp_path = mpd_path.with_suffix(mpd_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(mpd, indent=2))
    os.replace(tmp_path, mpd_path)
    print(f"[MPD] Wrote {mpd_path}")

    return mpd_path
