from __future__ import annotations
from concurrent.futures import as_completed, ThreadPoolExecutor
import argparse
import os
import random
import re
import shutil
import subprocess
import time

import joblib
import numpy as np
import open3d as o3d
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Callable
import pulp
import pandas as pd

from vstream import config
from vstream.features.prepare_data import load_json, build_gcs_map, load_vca_csv
from vstream.util import simulate_requests, select_viewpoint, compose_object_id_and_tri_id, make_rep_id, \
    simulate_bandwidth_trace, solve_mckp_dp, run, ensure_mtllib, write_ladder, simulate_requests_mixture, \
    load_request_record_for_seg, build_stats_r_from_record, build_sig_to_bitrate_from_df_pred, client_rid_to_bitrate, \
    expand_counts_to_bitrate_samples, project_bitrate_samples_floor, make_bitrate_bins, load_state, save_state_atomic

import faulthandler, signal
faulthandler.register(signal.SIGUSR1, all_threads=True)


# -------------------------
# Packaging cache globals
# -------------------------
# Read by package_one_rep / package_all_reps_for_t. Initialized at import via
# set_roots(); callers (e.g. ladder_service) may retarget with set_roots(path).
USE_SYMLINKS = True  # for PNG linking into rep folder (fast, no disk copy)
DO_GEOM = True
DO_TEX = True


def set_roots(files_root: Path = config.FILES_ROOT) -> None:
    global FILES_ROOT, CACHE_ROOT, CACHE_DRACO, CACHE_TEX
    dirs = config.cache_dirs(Path(files_root))
    dirs.ensure()
    FILES_ROOT = dirs.files_root
    CACHE_ROOT = dirs.cache_root
    CACHE_DRACO = dirs.draco
    CACHE_TEX = dirs.tex


set_roots()


# -------------------------
# Data structures
# -------------------------
@dataclass(frozen=True)
class Rep:
    rep_id: str
    bitrate_mbps: float
    quality: float
    meta: Dict[str, Any]


@dataclass(frozen=True)
class ObjectManifest:
    obj_name: str
    reps: List[Rep]
    mean_dist: float
    portion: float
    view_resolution: Tuple[int, int]


@dataclass
class IntervalStats:
    r: Dict[str, List[float]]        # aligned with manifests[o].reps (active only)
    w_bar: Dict[str, float]
    prev_kept_ids: Dict[str, Set[str]]  # rep_ids kept in previous interval


@dataclass
class PerObjectParams:
    min_o: int = 4
    l_o: int = 8
    beta_o: int = 4


@dataclass
class SolveParams:
    alpha: float = 0.5
    Q_bound: float = 1.0
    S_bound: float = 1.0
    C_cap: Optional[float] = None
    # Total rungs published across all objects. DP-only (solve_otl_dp); the
    # MILP ignores it and warns, so an A/B with this set is not apples-to-apples.
    # rung_budget is an ABSOLUTE total (an encoding-cost cap, so it means
    # different things at different object counts); rung_budget_frac is a
    # position in [0,1] within [sum min_o, sum l_o] and scales with the scene.
    # See solver_dp._resolve_rung_budget. The absolute value wins if both set.
    rung_budget: Optional[int] = None
    rung_budget_frac: Optional[float] = None
    time_limit_s: Optional[int] = 30
    msg: bool = True


# -------------------------
# JSON loader
# -------------------------
def load_object_manifest_from_json(data_json_path: str) -> ObjectManifest:
    with open(data_json_path, "r") as f:
        data = json.load(f)

    view_file = data.get("view_file", "")
    view_resolution = tuple(data.get("view_resolution", [0, 0]))

    mean_dist = float(data["mean_dist"][0]) if isinstance(data.get("mean_dist"), list) else float(data.get("mean_dist", 0.0))
    portion = float(data["portion"][0]) if isinstance(data.get("portion"), list) else float(data.get("portion", 0.0))

    reps: List[Rep] = []
    for p in data["reps"]:
        if int(p.get("avail", 1)) == 0:
            continue
        reps.append(
            Rep(
                rep_id=str(p["rep_id"]),
                bitrate_mbps=float(p["bitrate_mbps"]),
                quality=float(p["quality"]),
                meta=dict(p),
            )
        )

    # important: sort by bitrate increasing so j<i implies lower bitrate
    reps.sort(key=lambda r: r.bitrate_mbps)

    return ObjectManifest(
        reps=reps,
        mean_dist=mean_dist,
        portion=portion,
        view_file=view_file,
        view_resolution=(int(view_resolution[0]), int(view_resolution[1])),
    )


# -------------------------
# w_bar
# -------------------------

def compute_object_weight(
    portion: float,
    mean_dist: float,
    *,
    max_w: float = 1e6,
) -> float:
    """Return projected screen area for every object with at least one hit.

    ``portion`` is already projected screen area, so it already contains the
    useful effect of camera distance.  Multiplying it by a second distance
    sigmoid made a nearby performer dominate twice: once by appearing larger
    and again merely for being close.  That routinely spent quality surplus on
    one high representation while other visible performers were frozen.

    Any positive portion remains visible.  A previous 0.1% hard cutoff grouped
    small-but-visible performers with zero-hit objects: at 192x192, dancer and
    UMA2 each occupied 18 pixels in a measured segment but both received the
    same off-screen weight as basketball, which had no hit at all.

    ``mean_dist`` remains in the signature because callers and the quality model
    still consume it; object importance deliberately does not.
    """
    del mean_dist
    if not math.isfinite(portion) or portion <= 0.0:
        return 0.0

    w = float(portion)
    if not math.isfinite(w):
        w = 0.0
    return min(w, max_w)


def normalize_weights(
    raw: Dict[str, float],
    *,
    visible_equal_mix: float = 0.7,
    visibility_reference: float = 1e-3,
    offscreen_weight_per_object: float = 0.005,
    max_offscreen_mix: float = 0.02,
) -> Dict[str, float]:
    """Normalize importance without treating small visible objects as absent.

    The old 20% uniform floor was spread across *every* scene object.  A fully
    off-screen object therefore received 0.2/N even though its raycast portion
    was zero, while tiny visible fragments received nearly the same weight.

    Every positive-hit object now receives a soft visibility confidence that
    ramps from zero to one over the first 0.1% of screen area.  Most visible
    weight follows that confidence and the remainder follows square-root area.
    Exactly zero-hit objects alone share a small recovery reserve, capped at 2%
    of total scene weight.
    """
    objects = list(raw.keys())
    if not objects:
        return {}

    clean = {
        o: max(0.0, float(raw[o])) if math.isfinite(float(raw[o])) else 0.0
        for o in objects
    }
    visible = [o for o in objects if clean[o] > 0.0]
    offscreen = [o for o in objects if clean[o] <= 0.0]
    if not visible:
        uniform = 1.0 / len(objects)
        return {o: uniform for o in objects}

    equal_mix = min(1.0, max(0.0, float(visible_equal_mix)))
    reference = max(1e-12, float(visibility_reference))
    offscreen_each = max(0.0, float(offscreen_weight_per_object))
    offscreen_cap = min(1.0, max(0.0, float(max_offscreen_mix)))
    reserved = min(offscreen_cap, offscreen_each * len(offscreen))
    visible_mass = 1.0 - reserved
    confidence = {o: min(1.0, clean[o] / reference) for o in visible}
    area = {o: math.sqrt(clean[o]) for o in visible}
    confidence_sum = sum(confidence.values())
    area_sum = sum(area.values())
    weights = {
        o: visible_mass * (
            equal_mix * confidence[o] / confidence_sum
            + (1.0 - equal_mix) * area[o] / area_sum
        )
        for o in visible
    }
    if offscreen:
        offscreen_weight = reserved / len(offscreen)
        weights.update({o: offscreen_weight for o in offscreen})
    return {o: weights[o] for o in objects}


# -------------------------
# MILP
# -------------------------
def solve_otl(
    manifests: Dict[str, ObjectManifest],
    stats: IntervalStats,
    obj_params: Dict[str, PerObjectParams],
    solve_params: SolveParams,
    *,
    L_map: int = 8,                 # local window size
    single_ladder: bool = False,
    anchor_indices: Tuple[int, ...] = (0,),  # ALWAYS allow mapping to these rungs
) -> Dict[str, Any]:
    O = list(manifests.keys())
    assert set(O) == set(stats.r.keys()) == set(stats.w_bar.keys()) == set(stats.prev_kept_ids.keys()) == set(obj_params.keys())

    for o in O:
        m = len(manifests[o].reps)
        if m == 0:
            raise ValueError(f"{o} has 0 available reps in this interval.")
        assert len(stats.r[o]) == m, f"r size mismatch for {o}: len(r)={len(stats.r[o])} m={m}"

    alpha = float(solve_params.alpha)
    Qb = max(1e-9, float(solve_params.Q_bound))
    Sb = max(1e-9, float(solve_params.S_bound))

    if getattr(solve_params, "rung_budget", None) is not None:
        print("[MILP] WARNING: rung_budget is not implemented here; the MILP solves "
              "each object against its own l_o. A DP/MILP comparison with a rung "
              "budget set is not apples-to-apples.")

    prob = pulp.LpProblem("Volumetric_OTL_Sparse_Anchors", pulp.LpMaximize)

    x: Dict[Tuple[str, int], pulp.LpVariable] = {}
    d: Dict[Tuple[str, int], pulp.LpVariable] = {}
    y: Dict[Tuple[str, int, int], pulp.LpVariable] = {}

    # helper to get mapping set J(i)
    def mapping_js(m: int, i: int) -> List[int]:
        js: Set[int] = set()
        # local window
        j0 = max(0, i - int(L_map))
        for j in range(j0, i):
            js.add(j)
        # anchors (must be < i)
        for a in anchor_indices:
            if 0 <= a < i and a < m:
                js.add(a)
        return sorted(js)

    # variables
    for o in O:
        m = len(manifests[o].reps)
        for i in range(m):
            x[(o, i)] = pulp.LpVariable(f"x_{o}_{i}", 0, 1, cat=pulp.LpBinary)
            d[(o, i)] = pulp.LpVariable(f"d_{o}_{i}", 0, 1, cat=pulp.LpContinuous)

        for i in range(m):
            for j in mapping_js(m, i):
                y[(o, j, i)] = pulp.LpVariable(f"y_{o}_{j}_{i}", 0, 1, cat=pulp.LpBinary)

    q = pulp.LpVariable("q", lowBound=None, upBound=0, cat=pulp.LpContinuous)
    s = pulp.LpVariable("s", lowBound=0, upBound=None, cat=pulp.LpContinuous)

    # constraints
    for o in O:
        reps = manifests[o].reps
        m = len(reps)
        p = obj_params[o]
        prev_set = stats.prev_kept_ids[o]

        # C1: each request i either kept or mapped down to one j in J(i)
        for i in range(m):
            Js = mapping_js(m, i)
            prob += pulp.lpSum(y[(o, j, i)] for j in Js) + x[(o, i)] == 1

        # C2: if j serves anything, j must be kept
        # Sum only over i where (j,i) exists.
        #for j in range(m):
        #    prob += pulp.lpSum(y[(o, j, i)] for i in range(j + 1, m) if (o, j, i) in y) <= x[(o, j)] * m

        for j in range(m):
            for i in range(j + 1, m):
                if (o, j, i) in y:
                    prob += y[(o, j, i)] <= x[(o, j)]

        # C3: ladder size
        prob += pulp.lpSum(x[(o, i)] for i in range(m)) <= int(p.l_o)

        prob += pulp.lpSum(x[(o, i)] for i in range(m)) >= int(p.min_o)

        '''
        prob += pulp.lpSum(x[(o, i)] for i in range(m)) >= int(p.min_o)

        K_bins = 4  # "evenly spaced" targets; can be = min ladder size
        bins = make_bitrate_bins(reps, K_bins)

        # Make sure bins aren't empty; if empty bins happen, you have two options:
        # (a) skip empty bins (recommended to avoid infeasible MILP)
        # (b) merge empties with nearest non-empty bin
        for k, idxs in enumerate(bins):
            if not idxs:
                continue  # skip empty bin to stay feasible
            prob += pulp.lpSum(x[(o, i)] for i in idxs) >= 1
        '''
        # C4: switching vs previous set (sparse)
        for i in range(m):
            #print(prev_set)
            rep_id = reps[i].rep_id
            xprev = 1 if rep_id in prev_set else 0
            prob += d[(o, i)] >= x[(o, i)] - xprev
            prob += d[(o, i)] >= xprev - x[(o, i)]
        prob += pulp.lpSum(d[(o, i)] for i in range(m)) <= int(p.beta_o)

    total_requests = sum(sum(stats.r[o]) for o in O)
    if total_requests <= 0:
        total_requests = 1.0

    # C5: quality constraint
    quality_terms = []
    for o in O:
        wbar = float(stats.w_bar[o])
        print(f"{o}: {wbar}")
        quality_terms.append(wbar)
        reps = manifests[o].reps
        rlist = stats.r[o]
        m = len(reps)

        for i in range(m):
            ri = float(rlist[i])
            if ri == 0:
                continue
            Qi = float(reps[i].quality)
            for j in mapping_js(m, i):
                Qj = float(reps[j].quality)
                delta = Qj - Qi
                if abs(delta) < 1e-12:
                    continue
                quality_terms.append(wbar * ri * y[(o, j, i)] * delta)

    prob += q * total_requests <= (pulp.lpSum(quality_terms) if quality_terms else 0)

    # C6: traffic constraint
    traffic_terms = []
    for o in O:
        reps = manifests[o].reps
        rlist = stats.r[o]
        m = len(reps)

        for i in range(m):
            ri = float(rlist[i])
            if ri == 0:
                continue
            bi = float(reps[i].bitrate_mbps)
            for j in mapping_js(m, i):
                bj = float(reps[j].bitrate_mbps)
                delta = bi - bj
                if delta <= 0:
                    continue
                traffic_terms.append(ri * y[(o, j, i)] * delta)

    prob += s * total_requests <= (pulp.lpSum(traffic_terms) if traffic_terms else 0)

    # optional global cap on expected served bitrate
    expected_served_expr = None
    if solve_params.C_cap is not None:
        C = float(solve_params.C_cap)
        served_terms = []
        for o in O:
            reps = manifests[o].reps
            rlist = stats.r[o]
            m = len(reps)
            # Normalize by THIS object's request count, not the global total, so
            # the sum below is the expected SCENE bitrate sum_o E_o[b_served] in
            # Mbps — directly comparable to C_cap and to the client's bandwidth,
            # and identical to what solver_dp constrains. Dividing by the global
            # total made this an average per-object bitrate instead, leaving the
            # cap ~|O|x looser than the DP's and the A/B not apples-to-apples.
            n_o = sum(float(v) for v in rlist)
            if n_o <= 0:
                continue
            for i in range(m):
                ri = float(rlist[i])
                if ri == 0:
                    continue
                pi = ri / n_o

                served_terms.append(pi * float(reps[i].bitrate_mbps) * x[(o, i)])
                for j in mapping_js(m, i):
                    served_terms.append(pi * float(reps[j].bitrate_mbps) * y[(o, j, i)])

        expected_served_expr = pulp.lpSum(served_terms) if served_terms else 0
        prob += expected_served_expr <= C
    prob += alpha * (q / Qb) + (1.0 - alpha) * (s / Sb)

    solver = pulp.PULP_CBC_CMD(msg=solve_params.msg, timeLimit=solve_params.time_limit_s)
    prob.solve(solver)

    '''
    print("\n--- Switch diagnostics ---")

    total_switches = 0

    for o, man in manifests.items():
        reps = man.reps
        prev_set = stats.prev_kept_ids.get(o, set())

        # Per-object switch count
        switches_o = 0
        switched_ids = []

        for i, rep in enumerate(reps):
            rep_id = rep.rep_id
            xprev = 1 if rep_id in prev_set else 0
            xnow = int(pulp.value(x[(o, i)]))
            dval = int(pulp.value(d[(o, i)]))

            if dval == 1:
                switches_o += 1
                if xprev != xnow:
                    switched_ids.append(rep_id)

        total_switches += switches_o
        
        
        if switched_ids:
            print(f"      switched_ids={switched_ids}")
        else:
            print(f"      switched_ids=[]")
        

    print(f"\nTOTAL switches across objects = {total_switches}")
    '''
    status_str = pulp.LpStatus.get(prob.status, str(prob.status))

    # extract
    x_sol: Dict[str, List[int]] = {}
    chosen: Dict[str, List[Rep]] = {}
    chosen_ids: Dict[str, Set[str]] = {}
    kept_idx_by_o: Dict[str, List[int]] = {}

    for o in O:
        reps = manifests[o].reps
        m = len(reps)
        xs = [int(round(pulp.value(x[(o, i)]) or 0.0)) for i in range(m)]
        kept_idx_by_o[o] = [i for i, v in enumerate(xs) if v == 1]

    # ---- if single ladder, override all objects to share the same rung indices ----
    if single_ladder:
        ref_o = O[0]
        ref_reps = manifests[ref_o].reps

        # The reference ladder, in order (rep_id list)
        ref_kept_idx = kept_idx_by_o[ref_o]
        ref_kept_rep_ids = [ref_reps[i].rep_id for i in ref_kept_idx]  # ORDER matters

        for o in O:
            reps = manifests[o].reps
            m = len(reps)

            # Build a fast lookup: rep_id -> (index, rep)
            id2idx = {rep.rep_id: i for i, rep in enumerate(reps)}

            # Keep the same rep_id ladder (in the same order), but only those that exist for this object
            kept_idx = [id2idx[rid] for rid in ref_kept_rep_ids if rid in id2idx]

            # The reference rep_ids are not all present in every object's Pareto
            # front, so the intersection can fall below min_o and can omit the
            # object's cheapest rep, publishing a menu with no floor rung. Repair
            # both from this object's own candidates, in bitrate order.
            by_bitrate = sorted(range(m), key=lambda i: (
                float(reps[i].bitrate_mbps), -float(reps[i].quality)))
            kept_set = set(kept_idx)
            kept_set.add(by_bitrate[0])
            min_needed = min(int(obj_params[o].min_o), m)
            for i in by_bitrate:
                if len(kept_set) >= min_needed:
                    break
                kept_set.add(i)
            kept_idx = [i for i in by_bitrate if i in kept_set]

            xs = [0] * m
            for i in kept_idx:
                xs[i] = 1

            x_sol[o] = xs
            chosen[o] = [reps[i] for i in kept_idx]  # <-- object-specific reps
            chosen_ids[o] = {reps[i].rep_id for i in kept_idx}
    else:
        for o in O:
            reps = manifests[o].reps
            m = len(reps)
            kept_idx = kept_idx_by_o[o]

            xs = [0] * m
            for i in kept_idx:
                xs[i] = 1

            x_sol[o] = xs
            chosen[o] = [reps[i] for i in kept_idx]
            chosen_ids[o] = {reps[i].rep_id for i in kept_idx}

    expected_served_val = None
    if expected_served_expr is not None:
        val = pulp.value(expected_served_expr)
        expected_served_val = float(val) if val is not None else float("nan")

    print(pulp.value(q),pulp.value(s))
    return {
        "status": status_str,
        "objective": float(pulp.value(prob.objective)) if pulp.value(prob.objective) is not None else float("nan"),
        "q": float(pulp.value(q)) if pulp.value(q) is not None else float("nan"),
        "s": float(pulp.value(s)) if pulp.value(s) is not None else float("nan"),
        "expected_served_bitrate": expected_served_val,
        "x": x_sol,
        "chosen_reps": chosen,
        "chosen_ids": chosen_ids,
    }


def load_model(joblib_path: Path):
    obj = joblib.load(joblib_path)
    # supports {"pipeline":..., "features":[...]} or {"model":..., "features":[...]}
    if isinstance(obj, dict) and "pipeline" in obj:
        return obj["pipeline"], obj["features"]
    if isinstance(obj, dict) and "model" in obj:
        return obj["model"], obj["features"]
    raise ValueError(f"Unrecognized model format in {joblib_path}")



def infer_tex_cols_from_vca(vca_df: pd.DataFrame) -> List[str]:
    tex_cols = []
    for c in vca_df.columns:
        if c == "POC":
            continue
        if pd.api.types.is_numeric_dtype(vca_df[c]):
            tex_cols.append(c)
    if "POC" not in vca_df.columns:
        raise ValueError("VCA CSV must include 'POC' column.")
    return tex_cols

def load_obj_gcs(features_dir: Path, frame_id: int) -> Any:
    """
    Returns gcs for this frame_id, or None if missing.
    """
    gcs_path = features_dir / "gcs_results.json"
    if not gcs_path.exists():
        return None
    gcs_maps = build_gcs_map(load_json(gcs_path))
    return gcs_maps.get(frame_id, None)

def load_obj_tex_feats(features_dir: Path, frame_id: int, poc_offset: int) -> Tuple[Dict[str, float], List[str]]:
    """
    Returns:
      tex_feat_dict: {"tex_<col>": float, ...}
      tex_cols: list of raw VCA numeric columns used (without 'tex_' prefix)
    """
    vca_path = features_dir / "group_00.csv"
    if not vca_path.exists():
        # no VCA for this object
        return {}, []

    vca_df = load_vca_csv(vca_path)  # your existing function
    tex_cols = infer_tex_cols_from_vca(vca_df)

    vca_by_poc = vca_df.set_index("POC")
    poc = frame_id + poc_offset
    if poc not in vca_by_poc.index:
        raise KeyError(f"POC={poc} not found in {vca_path}. Available POC range: "
                       f"{int(vca_by_poc.index.min())}..{int(vca_by_poc.index.max())}")

    tex_feat = vca_by_poc.loc[poc, tex_cols]
    tex_feat_dict = {f"tex_{k}": float(tex_feat[k]) for k in tex_cols}
    return tex_feat_dict, tex_cols

def load_per_object_static_feats(
    object_templates: Dict[str, str],
    frame_id: int,
    poc_offset: int,
) -> Dict[str, Dict[str, float]]:
    """
    Returns per-object dict with:
      - "gcs": float/int (if available)
      - "tex_*": floats (if available)
    """
    per_obj = {}
    for obj_name, base in object_templates.items():
        features_dir = Path(base)  # you already point to ".../features"
        gcs = load_obj_gcs(features_dir, frame_id)
        tex_feat_dict, _ = load_obj_tex_feats(features_dir, frame_id, poc_offset)

        feats = {}
        if gcs is not None:
            feats["gcs"] = float(gcs)  # keep numeric
        feats.update(tex_feat_dict)

        per_obj[obj_name] = feats

    return per_obj


@dataclass
class LadderContext:
    """Heavy per-process inputs shared by the offline main() and ladder_service.

    Everything below the first block is precomputed once per process because it
    is viewpoint-independent: the candidate knob grid, rep ids, the bitrate
    predictions (the bitrate model uses no viewpoint features), and per-object
    quality-model input frames where only mean_dist/portion change per request.
    """
    mega_df: pd.DataFrame
    q_model: Any
    q_feats: List[str]
    b_model: Any
    b_feats: List[str]
    meshes: List[Any]
    object_templates: Dict[str, str]
    static_feats: Dict[str, Dict[str, float]]
    # Precomputed (viewpoint-independent):
    scenes: List[Any] = None                      # persistent RaycastingScenes
    rep_ids: List[str] = None                     # make_rep_id per mega_df row
    rid_to_row: Dict[str, int] = None
    sig_to_row: Dict[Tuple[int, int, int], int] = None
    knobs: Dict[str, np.ndarray] = None           # resolution/crf/qp
    b_pred_by_obj: Dict[str, np.ndarray] = None   # bitrate predictions, cached
    sig2b_by_obj: Dict[str, Dict[Tuple[int, int, int], float]] = None
    Xq_by_obj: Dict[str, pd.DataFrame] = None     # quality-model inputs; only
                                                  # mean_dist/portion rewritten


def load_context(*, frame_id: int = 1, poc_offset: int = -1,
                 quality_estimator: str = config.QUALITY_ESTIMATOR) -> LadderContext:
    from vstream.rendering import build_raycast_scenes

    object_templates = config.OBJECT_FEATURES

    mega_df = pd.DataFrame(json.loads(Path(config.MEGAMANIFEST_JSON).read_text()))
    for c in ["resolution", "crf", "qp"]:
        if c not in mega_df.columns:
            raise KeyError(f"megamanifest missing column: {c}")

    if quality_estimator == "foreground-ssim":
        from vstream.ladder.gtavi_quality import GtaviForegroundQuality
        q_model = GtaviForegroundQuality(config.GTAVI_QUALITY_TABLE)
        q_feats = q_model.features
    else:
        q_model, q_feats = load_model(config.QUALITY_MODEL)
    b_model, b_feats = (None, []) if config.USE_ENCODED_RATES else load_model(config.BITRATE_MODEL)

    meshes = []
    for mesh_path in config.GT_FIRST_FRAME_MESHES:
        m = o3d.io.read_triangle_mesh(mesh_path, enable_post_processing=True)
        m.compute_vertex_normals()
        meshes.append(m)

    static_feats = load_per_object_static_feats(
        object_templates=object_templates, frame_id=frame_id, poc_offset=poc_offset
    )

    # Quest/Desktop viewpoints retain the original Open3D millimetre
    # convention, but the current baked meshes are in metres. Scale only the
    # persistent raycast copies: packaging and Quest geometry stay untouched,
    # and hit distances remain in the millimetres expected by the model.
    raycast_meshes = []
    for mesh in meshes:
        raycast_mesh = o3d.geometry.TriangleMesh(mesh)
        raycast_mesh.scale(config.VIEW_RAYCAST_UNITS_PER_METER, center=(0, 0, 0))
        raycast_meshes.append(raycast_mesh)
    scenes = build_raycast_scenes(raycast_meshes)

    knobs = {
        "resolution": mega_df["resolution"].to_numpy().astype(np.int64),
        "crf": mega_df["crf"].to_numpy().astype(np.int64),
        "qp": mega_df["qp"].to_numpy().astype(np.int64),
    }
    rep_ids = [
        make_rep_id({"resolution": int(r), "crf": int(c), "qp": int(q)})
        for r, c, q in zip(knobs["resolution"], knobs["crf"], knobs["qp"])
    ]
    rid_to_row = {rid: i for i, rid in enumerate(rep_ids)}
    sig_to_row = {
        (int(r), int(c), int(q)): i
        for i, (r, c, q) in enumerate(
            zip(knobs["resolution"], knobs["crf"], knobs["qp"])
        )
    }

    b_pred_by_obj: Dict[str, np.ndarray] = {}
    sig2b_by_obj: Dict[str, Dict[Tuple[int, int, int], float]] = {}
    Xq_by_obj: Dict[str, pd.DataFrame] = {}
    for o in object_templates.keys():
        Xq, Xb = build_model_input_for_object(
            mega_df=mega_df,
            mean_dist=0.0,
            portion=0.0,
            obj_static_feats=static_feats.get(o, {}),
            q_feats=q_feats,
            b_feats=b_feats,
        )
        if b_model is not None:
            b_pred = np.expm1(b_model.predict(Xb).astype(np.float32))
            b_pred_by_obj[o] = np.clip(b_pred, 0.0, None)
            sig2b_by_obj[o] = {sig: float(b_pred_by_obj[o][i]) for sig, i in sig_to_row.items()}
        Xq_by_obj[o] = Xq

    return LadderContext(
        mega_df=mega_df,
        q_model=q_model,
        q_feats=q_feats,
        b_model=b_model,
        b_feats=b_feats,
        meshes=meshes,
        object_templates=object_templates,
        static_feats=static_feats,
        scenes=scenes,
        rep_ids=rep_ids,
        rid_to_row=rid_to_row,
        sig_to_row=sig_to_row,
        knobs=knobs,
        b_pred_by_obj=b_pred_by_obj,
        sig2b_by_obj=sig2b_by_obj,
        Xq_by_obj=Xq_by_obj,
    )


def build_model_input_for_object(
    mega_df: pd.DataFrame,
    mean_dist: float,
    portion: float,
    obj_static_feats: Dict[str, float],  # contains gcs + tex_*
    q_feats: List[str],
    b_feats: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      Xq: df with q_feats columns
      Xb: df with b_feats columns
    """
    df = mega_df.copy()

    # view features
    df["mean_dist"] = float(mean_dist)
    df["portion"] = float(portion)

    # inject per-object static feats (gcs + tex_*)
    for k, v in obj_static_feats.items():
        df[k] = float(v)

    needed = set(q_feats) | set(b_feats)

    # Decimation was removed as a knob. A model still asking for it predates the
    # change and would otherwise be silently fed 0.0 by the fill below.
    if "decimation" in needed:
        raise ValueError(
            "Model expects a 'decimation' feature, which is no longer a knob. "
            "Retrain the quality/bitrate models against the current megamanifest."
        )

    # if gcs/tex_* missing for some reason, default to 0
    for c in needed:
        if c not in df.columns:
            df[c] = 0.0

    # final: take only model features
    Xq = df[q_feats].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    Xb = df[b_feats].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return Xq, Xb

def pareto_prefilter(points, bitrate_round=6, must_keep_ids=None):
    """
    Keep Pareto front under objective:
      lower bitrate is better, higher quality is better.

    must_keep_ids: iterable of rep_id strings that MUST survive filtering
                   (e.g., previous kept reps for switch accounting).
    """
    must_keep_ids = set(must_keep_ids or [])

    # Ensure each point has rep_id
    for p in points:
        p["rep_id"] = make_rep_id(p)

    # Map to recover original points by rep_id (before filtering)
    by_id = {p["rep_id"]: p for p in points}

    # sort by increasing bitrate, then decreasing quality
    points_sorted = sorted(points, key=lambda d: (float(d["bitrate_mbps"]), -float(d["quality"])))

    # ---- collapse identical bitrate (within rounding) by taking best quality ----
    collapsed = []
    i = 0
    while i < len(points_sorted):
        b_key = round(float(points_sorted[i]["bitrate_mbps"]), bitrate_round)
        best = points_sorted[i]
        i += 1
        while i < len(points_sorted) and round(float(points_sorted[i]["bitrate_mbps"]), bitrate_round) == b_key:
            if float(points_sorted[i]["quality"]) > float(best["quality"]):
                best = points_sorted[i]
            i += 1
        collapsed.append(best)

    # ---- build Pareto front: keep strictly improving quality as bitrate increases ----
    front = []
    best_q = -1e30
    for p in collapsed:
        if float(p["quality"]) > best_q:
            front.append(p)
            best_q = float(p["quality"])

    # ---- re-inject must-keep reps (so switches are counted correctly) ----
    if must_keep_ids:
        front_ids = {p["rep_id"] for p in front}
        for rid in must_keep_ids:
            p = by_id.get(rid)
            if p is not None and rid not in front_ids:
                front.append(p)
                front_ids.add(rid)

        # keep deterministic order: sort again by bitrate, then quality
        front.sort(key=lambda d: (float(d["bitrate_mbps"]), -float(d["quality"])))

    print(f"[Pre-filter] before={len(points)} after={len(front)} (protected={len(must_keep_ids)})")
    return front


# ---------------------------------------------------------
def safe(s: str) -> str:
    import re
    s = str(s)
    s = re.sub(r"[^a-zA-Z0-9_.-]+", "_", s)
    return s.strip("_")

def rep_tag(rep) -> str:
    # Prefer rep_id; otherwise fallback to knob tag
    rid = getattr(rep, "rep_id", None)
    if rid:
        return safe(rid)
    meta = rep.meta or {}
    return safe(
        f"res{meta.get('resolution')}_crf{meta.get('crf')}_qp{meta.get('qp')}"
    )

def run_cmd(cmd, check=True, silent=False):
    if silent:
        p = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            check=check
        )
    else:
        p = subprocess.run(cmd, text=True, check=check)
    return p


def ensure_parent(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)

def maybe_symlink_or_copy(src: Path, dst: Path):
    src = Path(src).resolve()
    dst = Path(dst)

    dst.parent.mkdir(parents=True, exist_ok=True)

    if os.path.lexists(dst):   # True even if dst is broken symlink
        return

    os.symlink(str(src), str(dst))


def texture_media_name(o: str, start_frame: int, w: int, crf: int) -> str:
    """Published texture filename. Carries the segment's first frame because the
    rep directory is shared across segments and each segment holds different
    frames; write_ladder builds the same name so the manifest stays exact."""
    return f"{safe(o)}_fr{int(start_frame):04d}_w{int(w)}_crf{int(crf)}.mp4"


def texture_media_group_name(
        o: str, start_frame: int, w: int, crf: int, group_index: int) -> str:
    """Published name for one independently encoded corpus texture group."""
    return (
        f"{safe(o)}_fr{int(start_frame):04d}_w{int(w)}_crf{int(crf)}"
        f"_part{int(group_index):02d}.mp4"
    )


def find_mtl_in_dir(d: Path) -> Path | None:
    """The corpus frame dir carries the source .mtl copied in by compress_geometry."""
    hits = sorted(d.glob("*.mtl"))
    return hits[0] if hits else None


def find_mtl_for_obj(obj_path: Path) -> Path | None:
    # Some writers produce xxx.obj.mtl; others produce xxx.mtl
    cand1 = Path(str(obj_path) + ".mtl")       # xxx.obj.mtl
    cand2 = obj_path.with_suffix(".mtl")       # xxx.mtl
    if cand1.is_file():
        return cand1
    if cand2.is_file():
        return cand2
    return None

def acquire_lock(lock_path: Path, poll_s: float = 0.2, timeout_s: float = 600.0):
    """Atomic lock using O_EXCL create. Works across processes."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            return
        except FileExistsError:
            if time.time() - t0 > timeout_s:
                raise TimeoutError(f"Timeout waiting for lock: {lock_path}")
            time.sleep(poll_s)

def release_lock(lock_path: Path):
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass

def frame_pattern_ok(pattern: str) -> bool:
    """Does this printf pattern carry an integer frame field?

    Sequences do not agree on width: the captures are <prefix>_fr%04d while the
    UMA sets are a bare <prefix>_%06d, so requiring "%04d" literally rejects
    half the catalogue. Any %d conversion is fine - ffmpeg and Python both
    accept the width the pattern declares.
    """
    return re.search(r"%0?\d*d", pattern) is not None


def package_one_rep(
        *,
        t: int,
        o: str,
        rep,
        obj_mesh_pattern_by_obj: Dict[str, str],
        obj_tex_pattern_by_obj: Dict[str, str],
        DRACO_ENCODER: str,
        DRACO_DECODER: str,
        cl: int,
        DO_DECODE: bool,
        FFMPEG: str,
        FPS: int,
        PRESET: str,
        PIX_FMT: str,
        start_idx: int,
        N_FRAMES: int,
        ensure_mtllib,  # your existing helper
):
    meta: Dict[str, Any] = rep.meta or {}
    spec = config.OBJECT_SPECS.get(o)

    # ---- output folders for this rep ----
    repname = rep_tag(rep)
    # Media content is independent of the logical ladder interval: every
    # interval loops the same N_FRAMES source clip. Publish each representation
    # once and let every t_N/menu.json point at this shared directory.
    out_dir = FILES_ROOT / "media" / safe(o) / repname
    out_dir.mkdir(parents=True, exist_ok=True)

    # A source interval repeats after 5 segments for captures and 10 for UMA.
    # Once this immutable rep/start-frame tuple has been published there is no
    # reason to rescan 60 corpus frames on every loop (the old no-op scan was
    # the bulk of package_ms). Migrate pre-marker directories using only cheap
    # lexists checks against the already-published local symlinks.
    marker = out_dir / f".packaged_v3_fr{start_idx:04d}_n{N_FRAMES}"
    if marker.is_file():
        return
    marker_qp = int(meta.get("qp", 10))
    marker_w = int(meta.get("resolution"))
    marker_crf = int(meta.get("crf"))
    geometry_ready = not DO_GEOM or all(
        os.path.lexists(out_dir / f"{safe(o)}_fr{start_idx + k:04d}_qp{marker_qp}.drc")
        for k in range(N_FRAMES)
    )
    marker_groups = (spec.corpus_texture_groups(
        start_idx, N_FRAMES, marker_w, marker_crf, FPS
    ) if spec is not None else [])
    if marker_groups:
        texture_ready = not DO_TEX or all(
            os.path.lexists(out_dir / texture_media_group_name(
                o, start_idx, marker_w, marker_crf, group_index
            ))
            for group_index in range(len(marker_groups))
        )
    else:
        texture_ready = not DO_TEX or os.path.lexists(
            out_dir / texture_media_name(o, start_idx, marker_w, marker_crf)
        )
    if geometry_ready and texture_ready:
        marker.touch()
        return

    # =========================
    # Geometry: draco (per qp) for 30 meshes
    # =========================
    if DO_GEOM:
        mesh_pattern = obj_mesh_pattern_by_obj[o]
        assert frame_pattern_ok(mesh_pattern), f"Bad mesh pattern for {o}: {mesh_pattern}"

        QP = int(meta.get("qp", 10))
        # Does the corpus already cover every frame of this segment at this qp?
        # If so nothing is encoded, so do not create the encode cache directory
        # and do not take its lock - that lock serialises packaging across
        # processes for work that is not going to happen.
        frames = [start_idx + k for k in range(N_FRAMES)]
        corpus_covers_all = spec is not None and all(
            (d := spec.corpus_drc(fr, QP)).is_file() and d.stat().st_size > 0
            for fr in frames
        )

        draco_cache_root = CACHE_DRACO / safe(o) / f"qp{QP}_cl{cl}"
        draco_lock = None
        if not corpus_covers_all:
            draco_cache_root.mkdir(parents=True, exist_ok=True)
            # lock per (o, qp, cl) so two processes don't encode the same frame
            draco_lock = draco_cache_root / ".lock"
            acquire_lock(draco_lock)
        try:
            for k in range(N_FRAMES):
                fr = start_idx + k
                mesh_path = Path(mesh_pattern % fr)
                if not mesh_path.is_file():
                    print(f"[Geom] Missing mesh: {mesh_path} (skip)")
                    continue

                geom_tag = f"{safe(o)}_fr{fr:04d}_qp{QP}"
                cache_drc = draco_cache_root / f"{geom_tag}.drc"
                cache_decoded = draco_cache_root / f"{geom_tag}_decoded.obj"

                # The offline corpus already holds a .drc for every frame at every
                # qp, encoded with the same draco settings. Point at it instead of
                # re-encoding: the bytes are identical and this is the difference
                # between a ladder update costing seconds and costing minutes.
                corpus_drc = spec.corpus_drc(fr, QP) if spec is not None else None
                if corpus_drc is not None and corpus_drc.is_file() and corpus_drc.stat().st_size > 0:
                    cache_drc = corpus_drc
                    cache_decoded = corpus_drc.with_name(f"{safe(o)}_qp_{QP}_decoded.obj")
                    mtl_path = find_mtl_in_dir(corpus_drc.parent)
                elif not (cache_drc.exists() and cache_drc.stat().st_size > 0):
                    mtl_path = find_mtl_for_obj(mesh_path)
                    encode_cmd = [
                        DRACO_ENCODER,
                        "-i", str(mesh_path),
                        "-o", str(cache_drc),
                        "-qp", str(QP),
                        "-cl", str(cl),
                    ]
                    run_cmd(encode_cmd, silent=True)
                else:
                    mtl_path = find_mtl_for_obj(mesh_path)

                if DO_DECODE:
                    if not (cache_decoded.exists() and cache_decoded.stat().st_size > 0):
                        decode_cmd = [
                            DRACO_DECODER,
                            "-i", str(cache_drc),
                            "-o", str(cache_decoded),
                        ]
                        run_cmd(decode_cmd, silent=True)

                        # ensure decoded OBJ references mtl inside *rep folder*
                        # (we will copy/link the mtl below in rep folder, so just write the mtllib there after copy)
                        # We'll do ensure_mtllib() after we copy it to out_dir.

                # -------------------------
                # 3) material in rep folder (mtl is per object; safe to copy/link once)
                # -------------------------
                # Publish under the name menu.json advertises (mtl_pattern), which
                # is keyed on the object name rather than the source mesh's own.
                mtl_name = f"{safe(o)}_fr{fr:04d}.obj.mtl"
                if mtl_path is not None and mtl_path.is_file():
                    dst_mtl = out_dir / mtl_name
                    if not dst_mtl.exists():
                        try:
                            maybe_symlink_or_copy(mtl_path, dst_mtl)
                        except FileExistsError:
                            pass

                # -------------------------
                # 4) publish into rep folder by linking/copying cached results
                # -------------------------
                out_drc = out_dir / f"{geom_tag}.drc"
                if not out_drc.exists():
                    try:
                        maybe_symlink_or_copy(cache_drc, out_drc)
                    except FileExistsError:
                        pass

                if DO_DECODE:
                    out_decoded = out_dir / f"{geom_tag}_decoded.obj"
                    if not out_decoded.exists():
                        try:
                            maybe_symlink_or_copy(cache_decoded, out_decoded)
                        except FileExistsError:
                            pass

                    # ensure decoded obj references mtl in *rep folder*
                    if mtl_path is not None and mtl_path.is_file():
                        ensure_mtllib(out_decoded, mtl_name)
        finally:
            if draco_lock is not None:
                release_lock(draco_lock)

    # =========================
    # Texture: publish corpus MP4 groups directly; encode/cache only as fallback.
    # =========================
    if DO_TEX:
        tex_pattern = obj_tex_pattern_by_obj[o]
        assert frame_pattern_ok(tex_pattern), f"Bad tex pattern for {o}: {tex_pattern}"

        w = int(meta.get("resolution"))
        crf = int(meta.get("crf"))

        vf = f"scale={w}:-2:flags=lanczos"
        tex_key = f"w{w}_crf{crf}"
        # The corpus holds this content at these settings already, as 1 s groups.
        # Publish each group independently. The desktop client downloads and
        # decodes the ordered list directly, avoiding a per-representation
        # server-side concat and its texture-join cache.
        groups = (spec.corpus_texture_groups(start_idx, N_FRAMES, w, crf, FPS)
                  if spec is not None else [])
        if groups and all(g.is_file() and g.stat().st_size > 0 for g in groups):
            for group_index, group in enumerate(groups):
                tex_dst = out_dir / texture_media_group_name(
                    o, start_idx, w, crf, group_index
                )
                if not os.path.lexists(tex_dst):
                    try:
                        maybe_symlink_or_copy(group, tex_dst)
                    except FileExistsError:
                        pass
            marker.touch()
            return

        # No compatible corpus groups: retain the encode cache for this fallback
        # only. This is not the normal texture-join path removed above.
        seg_key = f"{tex_key}_fr{start_idx:04d}"
        tex_cache_root = CACHE_TEX / safe(o) / seg_key
        out_mp4 = tex_cache_root / texture_media_name(o, start_idx, w, crf)
        decoded_dir = tex_cache_root / f"decoded_{seg_key}"
        decoded_dir.mkdir(parents=True, exist_ok=True)
        decoded_pattern = str(decoded_dir / f"{safe(o)}_fr%04d.png")

        # ---- IMPORTANT: lock per (o,w,crf,frames) so only one process builds it ----
        tex_cache_root.mkdir(parents=True, exist_ok=True)
        lock_path = tex_cache_root / ".lock"
        acquire_lock(lock_path)
        try:
            # Encode once (guarded)
            if not out_mp4.exists() or out_mp4.stat().st_size == 0:
                encode_cmd = [
                    FFMPEG, "-y",
                    "-framerate", str(FPS),
                    "-start_number", str(start_idx),
                    "-i", tex_pattern,
                    "-vf", vf,
                    "-frames:v", str(N_FRAMES),
                    "-c:v", "libx265",
                    "-preset", PRESET,
                    "-pix_fmt", PIX_FMT,
                    "-crf", str(crf),
                    # hvc1 (not hev1) + faststart so Quest's MediaCodec and
                    # Unity VideoPlayer can open the served file directly.
                    "-tag:v", "hvc1",
                    "-movflags", "+faststart",
                    str(out_mp4),
                ]
                #print(f"\n=== [o={o}] Encoding texture cache {safe(o)}_{tex_key} ===")
                run_cmd(encode_cmd, silent=True)

            # Decode once (guarded)
            last_png = decoded_dir / f"{safe(o)}_fr{(start_idx + N_FRAMES - 1):04d}.png"
            if not last_png.is_file():
                # remove partial decode from a previous failure (important)
                for p in decoded_dir.glob(f"{safe(o)}_fr*.png"):
                    try:
                        p.unlink()
                    except OSError:
                        pass
                if DO_DECODE:
                    decode_cmd = [
                        FFMPEG, "-y",
                        "-i", str(out_mp4),
                        "-start_number", str(start_idx),
                        "-frames:v", str(N_FRAMES),
                        decoded_pattern,
                    ]
                    #print(f"=== [o={o}] Decoding texture cache {safe(o)}_{tex_key} ===")
                    run_cmd(decode_cmd, silent=True)
        finally:
            release_lock(lock_path)

        # Link/copy all 30 PNGs into rep folder (fast, no contention)
        '''
        for k in range(N_FRAMES):
            fr = start_idx + k
            src = decoded_dir / f"{safe(o)}_fr{fr:04d}.png"
            dst = out_dir / src.name
            if src.is_file():
                try:
                    maybe_symlink_or_copy(src, dst)
                except FileExistsError:
                    pass
            #else:
                #print(f"[Tex] Missing PNG: {src}")
        '''

        # Link/copy the MP4 into rep folder (optional)
        tex_dst = out_dir / out_mp4.name
        if not tex_dst.exists():
            try:
                maybe_symlink_or_copy(out_mp4, tex_dst)
            except FileExistsError:
                pass
        marker.touch()


def rep_to_payload(rep):
    # make it picklable across processes
    return {"rep_id": getattr(rep, "rep_id", None), "meta": dict(rep.meta or {})}


class RepLite:
    def __init__(self, rep_id, meta):
        self.rep_id = rep_id
        self.meta = meta


def package_one_rep_worker(kwargs):
    # reconstruct rep object inside worker
    rep = RepLite(kwargs.pop("rep_id"), kwargs.pop("meta"))
    package_one_rep(rep=rep, **kwargs)

def package_object_worker(kwargs):
    o = kwargs["o"]
    reps_payload = kwargs["reps_payload"]
    for payload in reps_payload:
        rep = RepLite(payload["rep_id"], payload["meta"])
        package_one_rep(rep=rep, **{k:v for k,v in kwargs.items() if k not in ["reps_payload"]})


# ---------------------------------------------------------
def package_all_reps_for_t(
        *,
        t: int,
        out: dict,
        obj_mesh_pattern_by_obj: Dict[str, str],
        obj_tex_pattern_by_obj: Dict[str, str],
        start_idxs: Dict[str, int],
        DRACO_ENCODER: str,
        DRACO_DECODER: str,
        cl: int,
        DO_DECODE: bool,
        FFMPEG: str,
        FPS: int,
        PRESET: str,
        PIX_FMT: str,
        N_FRAMES: int,
        ensure_mtllib,
        parallel: bool = True,
        max_workers: int | None = None,
):
    # NOTE: no rmtree here. Packaging is idempotent symlinking against
    # immutable caches, and wiping t_dir raced with clients fetching from it
    # (404s mid-rebuild). Stale rep dirs are harmless: clients only request
    # what menu.json lists.
    t_dir = FILES_ROOT / f"t_{t:02d}"
    t_dir.mkdir(parents=True, exist_ok=True)

    if not parallel:
        print("not parallel")
        for o, reps in out["chosen_reps"].items():
            for rep in reps:
                package_one_rep(
                    t=t,
                    o=o,
                    rep=rep,
                    obj_mesh_pattern_by_obj=obj_mesh_pattern_by_obj,
                    obj_tex_pattern_by_obj=obj_tex_pattern_by_obj,
                    DRACO_ENCODER=DRACO_ENCODER,
                    DRACO_DECODER=DRACO_DECODER,
                    cl=cl,
                    DO_DECODE=DO_DECODE,
                    FFMPEG=FFMPEG,
                    FPS=FPS,
                    PRESET=PRESET,
                    PIX_FMT=PIX_FMT,
                    start_idx=start_idxs[o],
                    N_FRAMES=N_FRAMES,
                    ensure_mtllib=ensure_mtllib,
                )
        return

    # parallel: pass only picklable payloads
    jobs = []
    workers = max_workers or min(8, os.cpu_count() or 1)
    # Packaging is dominated by lstat/symlink operations and occasional
    # subprocesses, all of which release the GIL. Threads avoid forking eight
    # heavyweight workers (numpy/open3d/pandas state included) every 2 seconds.
    with ThreadPoolExecutor(max_workers=min(len(out["chosen_reps"]), workers)) as ex:
        futs = []
        for o, reps in out["chosen_reps"].items():
            reps_payload = [rep_to_payload(r) for r in reps]
            futs.append(ex.submit(package_object_worker, dict(
                t=t, o=o, reps_payload=reps_payload,
                obj_mesh_pattern_by_obj=obj_mesh_pattern_by_obj,
                obj_tex_pattern_by_obj=obj_tex_pattern_by_obj,
                DRACO_ENCODER=DRACO_ENCODER,
                DRACO_DECODER=DRACO_DECODER,
                cl=cl, DO_DECODE=DO_DECODE,
                FFMPEG=FFMPEG, FPS=FPS, PRESET=PRESET, PIX_FMT=PIX_FMT,
                start_idx=start_idxs[o], N_FRAMES=N_FRAMES,
                ensure_mtllib=ensure_mtllib,
            )))
        for f in as_completed(futs):
            try:
                f.result()  # raises worker exception here
            except Exception as e:
                print("Worker exception:", repr(e))
                raise

def load_prev_kept_ids(state_path: Path) -> Dict[str, List[str]]:
    with state_path.open("r") as f:
        st = json.load(f)
    return (st.get("prev_kept_ids") or {})

def make_boundary_aware_rid2b(
    *,
    man,                         # ObjectManifest
    df_pred_o=None,              # df_pred_by_obj[o] (legacy input)
    sig2b: Optional[dict] = None,  # prebuilt signature->bitrate map (fast path)
    prev_ladder_rids: List[str], # from state json, low->high
    top_push_steps: int = 4,
    bot_push_steps: int = 2,
    top_push_frac: float = 0.25,
    eps: float = 1e-9,
) -> Callable[[str], float]:
    if sig2b is None:
        sig2b = build_sig_to_bitrate_from_df_pred(df_pred_o)

    def rid_bitrate(rid: str) -> float:
        # works even if rid not in man.reps (as long as sig2b can map signature)
        return float(client_rid_to_bitrate(rid, sig2b))

    # ---- global ordering of ALL candidates for this object ----
    reps_all = list(man.reps)
    reps_sorted = sorted(reps_all, key=lambda rep: rid_bitrate(rep.rep_id))
    rid_to_rank = {rep.rep_id: i for i, rep in enumerate(reps_sorted)}

    # ---- prev ladder boundaries in global rank space ----
    rid_bot = prev_ladder_rids[0] if prev_ladder_rids else None
    rid_top = prev_ladder_rids[-1] if prev_ladder_rids else None

    bot_rank = rid_to_rank.get(rid_bot) if rid_bot else None
    top_rank = rid_to_rank.get(rid_top) if rid_top else None

    # If boundary rids aren't in reps list for some reason, fallback to bitrate thresholds
    bot_b = rid_bitrate(rid_bot) if rid_bot else None
    top_b = rid_bitrate(rid_top) if rid_top else None

    def bitrate_at_rank(rank: int) -> float:
        rank = max(0, min(len(reps_sorted) - 1, rank))
        return rid_bitrate(reps_sorted[rank].rep_id)

    def push_top(b: float) -> float:
        # A request at/above the prev top is censored demand ("wanted more but
        # the menu capped there"): push it up both by candidate rank and by a
        # bitrate fraction (rank steps alone are ~0.1 Mbps in a dense Pareto
        # front). NEVER below its true bitrate — a genuine high request (e.g.
        # from a richer earlier menu) is real demand, not a boundary artifact.
        pushed = b * (1.0 + top_push_frac)
        if top_rank is not None:
            pushed = max(pushed, bitrate_at_rank(top_rank + top_push_steps))
        return max(b, pushed)

    def push_bot(b: float) -> float:
        pushed = bitrate_at_rank(bot_rank - bot_push_steps) if bot_rank is not None else b * 0.90
        return min(b, pushed)

    def rid2b_virtual(rid: str) -> float:
        b = rid_bitrate(rid)

        # no prev ladder? just return raw bitrate
        if (rid_bot is None) or (rid_top is None):
            return b

        # classify where this request sits relative to previous ladder
        # Use rank when possible, otherwise bitrate compare.
        if rid in rid_to_rank and bot_rank is not None and top_rank is not None:
            r = rid_to_rank[rid]
            if r >= top_rank - 0:  # at/above prev top
                return push_top(b)
            if r <= bot_rank + 0:  # at/below prev bottom
                return push_bot(b)
            return b
        else:
            # rid not in candidate list: compare against boundary bitrates
            if top_b is not None and b >= top_b - eps:
                return push_top(b)
            if bot_b is not None and b <= bot_b + eps:
                return push_bot(b)
            return b

    return rid2b_virtual


# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--current_seg_id", type=int, required=True)
    ap.add_argument("--last_seg_id", type=int, required=True)
    ap.add_argument("--view_dir", type=str, required=True)
    ap.add_argument("--requests_path", type=str, required=True)
    ap.add_argument("--state_path", type=str, required=True)
    ap.add_argument("--solver", type=str, default=config.LADDER_SOLVER, choices=["dp", "milp"])

    args = ap.parse_args()

    t = args.current_seg_id
    pre_t = args.last_seg_id
    view_dir = Path(args.view_dir)

    single_ladder = False

    start_time = time.time()

    W = config.RENDER_W
    H = config.RENDER_H
    frame_id = 1
    poc_offset = -1
    DRACO_ENCODER = config.DRACO_ENCODER
    DRACO_DECODER = config.DRACO_DECODER
    cl = config.DRACO_CL
    DO_DECODE = False
    FPS = config.FPS
    N_FRAMES = config.N_FRAMES
    PRESET = config.PRESET
    PIX_FMT = config.PIX_FMT

    ctx = load_context(frame_id=frame_id, poc_offset=poc_offset)
    object_templates = ctx.object_templates

    pre_state_path = Path(args.state_path) / f"state_{pre_t:04d}.json"
    state_path = Path(args.state_path) / f"state_{t:04d}.json"
    objects = list(object_templates.keys())

    state = load_state(pre_state_path, objects)

    prev_kept_ids: Dict[str, Set[str]] = {
        o: set(state["prev_kept_ids"].get(o, [])) for o in objects
    }
    prev_kept_ordered: Dict[str, List[str]] = {
        o: list(state["prev_kept_ids"].get(o, [])) for o in objects
    }

    solve_params = SolveParams(alpha=config.LADDER_ALPHA, Q_bound=1.0, S_bound=1.0, C_cap=config.LADDER_C_CAP, time_limit_s=3, msg=False) # msg=True prints more specific log
    if t == 0:
        obj_params = {o: PerObjectParams(min_o=2, l_o=8, beta_o=8) for o in object_templates.keys()}
    elif single_ladder:
        obj_params = {o: PerObjectParams(min_o=4, l_o=8, beta_o=8) for o in object_templates.keys()}
    else:
        obj_params = {o: PerObjectParams(min_o=4, l_o=8, beta_o=3) for o in object_templates.keys()}


    obj_tex_pattern_by_obj = config.GT_PNG_TEMPLATES
    obj_mesh_pattern_by_obj = config.GT_OBJ_TEMPLATES
    # Recomputed per interval below; segment t walks each object forward through
    # its own sequence and wraps independently when it runs out.
    start_idxs = config.segment_start_frames(0)

    from vstream.ladder.pipeline import build_interval_inputs
    from vstream.ladder.solver_dp import solve_otl_dp

    use_view_path = view_dir / f"segment_{t:04d}.json"
    cam_from_client = o3d.io.read_pinhole_camera_parameters(str(use_view_path))

    inputs = build_interval_inputs(
        ctx,
        t=t,
        cam=cam_from_client,
        requests_path=Path(args.requests_path),
        prev_kept_ids=prev_kept_ids,
        prev_kept_ordered=prev_kept_ordered,
    )
    manifests = inputs.manifests
    w_bar = inputs.w_bar
    w_even = inputs.w_even
    stats_r = inputs.stats_r
    print("w_bar", w_bar)
    print("timings_ms", inputs.timings_ms)

    if single_ladder:
        print("-----Single ladder-----")
        stats = IntervalStats(r=stats_r, w_bar=w_even, prev_kept_ids=prev_kept_ids)
    else:
        stats = IntervalStats(r=stats_r, w_bar=w_bar, prev_kept_ids=prev_kept_ids)

    #print("prev_kept_ids BEFORE:", {o: sorted(list(s)) for o, s in prev_kept_ids.items()})

    start_ladder = time.time()
    print("prepare time", time.time() - start_time)

    #prepare_time_2 = time.time() - start_time
    #print("prepare time 2", prepare_time_2-prepare_time_1)
    keys = list(object_templates.keys())  # ordered list of object names

    if single_ladder:
        # pick the first object as reference
        ref_o = keys[0]
        ref_reps = manifests[ref_o].reps

        # ----- sort by bitrate -----
        ref_reps_sorted = sorted(ref_reps, key=lambda r: r.bitrate_mbps)  # or r.bitrate if that's your field

        # ----- uniformly sample 4 indices -----
        M = len(ref_reps_sorted)
        num_keep = 6
        if M < num_keep:
            raise ValueError(f"Not enough reps ({M}) to sample {num_keep}")

        sampled_idx = [
            int(round(i * (M - 1) / (num_keep - 1)))
            for i in range(num_keep)
        ]

        sampled_reps = [ref_reps_sorted[i] for i in sampled_idx]
        sampled_ids = [rep.rep_id for rep in sampled_reps]  # rep_id ladder (ORDERED)

        # ----- apply SAME rep_id ladder to all objects (but use object-specific rep objects) -----
        chosen_reps = {}
        chosen_rep_ids = {}
        x_sol = {}  # optional, kept for debugging/consistency

        for o in keys:
            reps_o = manifests[o].reps
            id2idx = {r.rep_id: i for i, r in enumerate(reps_o)}

            kept_idx = [id2idx[rid] for rid in sampled_ids if rid in id2idx]

            xs = [0] * len(reps_o)
            for i in kept_idx:
                xs[i] = 1
            x_sol[o] = xs

            chosen_reps[o] = [reps_o[i] for i in kept_idx]
            chosen_rep_ids[o] = {reps_o[i].rep_id for i in kept_idx}

        # ----- build `out` to match the rest of your pipeline -----
        out = {
            "status": "Heuristic(t0_uniform4)",
            "objective": 0.0,
            "expected_served_bitrate": 0.0,
            "chosen_reps": chosen_reps,
            "chosen_rep_ids": chosen_rep_ids,
            "x_sol": x_sol,  # optional
        }

    elif args.solver == "milp":
        out = solve_otl(
            manifests=manifests,
            stats=stats,
            obj_params=obj_params,
            solve_params=solve_params,
            # key speed/feasibility knobs:
            L_map=8,
            single_ladder=single_ladder,
            anchor_indices=(0,),  # this is the crucial feasibility fix
        )
    else:
        out = solve_otl_dp(
            manifests=manifests,
            stats=stats,
            obj_params=obj_params,
            solve_params=solve_params,
            single_ladder=single_ladder,
            lambda_init=state.get("lambda_cap"),
        )

    #print("solve_time", time.time() - start_ladder)
    # convert chosen reps -> ids
    new_prev = {}
    for o, reps in out["chosen_reps"].items():
        new_prev[o] = [r.rep_id for r in reps]

    state["prev_kept_ids"] = new_prev
    state["last_seg_id"] = int(t)
    if "lambda_cap" in out:
        state["lambda_cap"] = float(out["lambda_cap"])
    # per-object weights the solver actually used (normalized), for debugging
    w_used = w_even if single_ladder else w_bar
    state["weights"] = {o: float(w_used.get(o, 0.0)) for o in objects}

    save_state_atomic(state_path, state)
    print(f"[STATE] Saved {state_path}")

    ladder_time = time.time()

    print("ladder time", ladder_time - start_time)
    # ladder results
    print(
        f"\n[t={t:02d}] status={out['status']} obj={out['objective']:.6f} exp_served={out['expected_served_bitrate']}")
    for o, reps in out["chosen_reps"].items():
        if single_ladder:
            print(f"  {o} (w_bar={w_even[o]:.4f}): kept {len(reps)}")
        else:
            print(f"  {o} (w_bar={w_bar[o]:.4f}): kept {len(reps)}")
        for rep in reps:
            meta = rep.meta
            print(
                f"    b={rep.bitrate_mbps:.3f}  Q={rep.quality:.3f} "
                f"(res={meta.get('resolution')}, crf={meta.get('crf')}, qp={meta.get('qp')})"
            )
    ladder_time = time.time()
    print("ladder time", ladder_time - start_time)

    # Segment t serves each object's own slice of its sequence, wrapping per
    # object rather than replaying one shared segment forever.
    start_idxs = config.segment_start_frames(t)

    package_all_reps_for_t(
        t=t,
        out=out,
        obj_mesh_pattern_by_obj=obj_mesh_pattern_by_obj,
        obj_tex_pattern_by_obj=obj_tex_pattern_by_obj,
        start_idxs=start_idxs,
        DRACO_ENCODER=DRACO_ENCODER,
        DRACO_DECODER=DRACO_DECODER,
        cl=cl,
        DO_DECODE=DO_DECODE,
        FFMPEG="ffmpeg",
        FPS=FPS,
        PRESET=PRESET,
        PIX_FMT=PIX_FMT,
        N_FRAMES=N_FRAMES,
        ensure_mtllib=ensure_mtllib,
        parallel=True,  # set False to debug
        max_workers=None,  #
    )
    package_all_reps_for_time = time.time()
    print("package_all_reps_for_t", package_all_reps_for_time - ladder_time)

    if single_ladder:
        mpd_path = write_ladder(
            out=out,
            weight=w_even,
            t=t,
            files_root=FILES_ROOT,
            start_idxs=start_idxs,
            n_frames=N_FRAMES,
            fps=FPS,
        )
    else:
        mpd_path = write_ladder(
            out=out,
            weight=w_bar,
            t=t,
            files_root=FILES_ROOT,
            start_idxs=start_idxs,
            n_frames=N_FRAMES,
            fps=FPS,
        )
    print(time.time() - start_time)

if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()

    main()
