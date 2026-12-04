"""Shared per-interval input construction for ladder generation.

Used by both the offline create_ladder.main() and the persistent
ladder_service worker. Replaces the previously duplicated (and drifted)
per-object inference / Pareto-prefilter / request-stats code in both entry
points with one vectorized implementation over the precomputed LadderContext.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import numpy as np

from vstream import config
from vstream.ladder.encoded_rates import encoded_mbps
from vstream.ladder.create_ladder import (
    LadderContext,
    ObjectManifest,
    Rep,
    compute_object_weight,
    make_boundary_aware_rid2b,
    normalize_weights,
)
from vstream.object_instances import source_object_name
from vstream.rendering import object_view_stats
from vstream.simulate import (
    expand_counts_to_bitrate_samples,
    load_request_record_for_seg,
    project_bitrate_samples_floor,
    simulate_requests_from_bandwidth,
    simulate_requests_mixture,
)


@dataclass
class IntervalInputs:
    manifests: Dict[str, ObjectManifest]
    stats_r: Dict[str, List[float]]
    w_bar: Dict[str, float]
    w_even: Dict[str, float]
    prev_kept_ids: Dict[str, Set[str]]
    mean_dists: Dict[str, float]
    portions: Dict[str, float]
    timings_ms: Dict[str, float] = field(default_factory=dict)


def floor_tracking_bandwidth(
    bandwidth_mbps: Optional[float],
    bw_history: Optional[Sequence[float]] = None,
    *,
    window: Optional[int] = None,
) -> Optional[float]:
    """Bandwidth figure that positions the LOWER end of the demand band.

    Returns the minimum over the last `window` observations (including the
    current one), so the published floor rises only once bandwidth has held up
    but falls the instant it drops.

    The asymmetry is the point. The published floor is what the client compares
    against its budget when deciding whether it is in deficit
    (ClientCore/abr.js selectObjectsToDownload); a floor left high by a stale
    estimate strands it with an unaffordable menu and it freezes objects. A
    ceiling left high by a stale estimate costs nothing, because the client never
    requests above its budget. So the ceiling may track the current estimate
    while the floor must be conservative. Mirrors the client's own drop guard
    (client.js: trust a collapsing link immediately).
    """
    if bandwidth_mbps is None or not (float(bandwidth_mbps) > 0):
        return None
    w = int(window if window is not None else config.LADDER_FLOOR_TRACK_WINDOW)
    vals = [float(bandwidth_mbps)]
    if bw_history:
        recent = [float(v) for v in bw_history if isinstance(v, (int, float)) and v > 0]
        if w > 1:
            vals.extend(recent[-(w - 1):])
    return min(vals)


def switch_budget_for_interval(
    bandwidth_mbps: Optional[float],
    prev_bandwidth_mbps: Optional[float],
    *,
    beta_base: Optional[int] = None,
    beta_upstep: Optional[int] = None,
    ratio: Optional[float] = None,
) -> int:
    """Per-object switch budget for this interval.

    Relaxed on a significant bandwidth step in EITHER direction, because the
    ladder has to cross several rungs at once and the base budget makes that take
    ~3 segments.

    Up-steps: until the ladder catches up the published ceiling sits below what
    the client could afford, so it cannot spend its bandwidth.

    Down-steps: this was initially left at the base budget on the reasoning that
    high rungs left behind are inert, since the client will not request them.
    That is true of the ceiling but WRONG of the floor. A stale-high floor is
    actively harmful — the cheapest published scene stops being affordable and the
    client hits its deficit path and freezes objects. Measured on the lte.csv run,
    the published floor exceeded the actual link on 9% of segments, concentrated
    right after drops. So a drop needs the budget too, in order to shed the low
    rungs promptly.
    """
    base = int(beta_base if beta_base is not None else 3)
    up = int(beta_upstep if beta_upstep is not None else config.LADDER_BETA_UPSTEP)
    thr = float(ratio if ratio is not None else config.LADDER_UPSTEP_RATIO)
    if bandwidth_mbps and prev_bandwidth_mbps and thr > 1.0:
        bw, prev = float(bandwidth_mbps), float(prev_bandwidth_mbps)
        stepped_up = bw >= thr * prev
        stepped_down = bw <= prev / thr
        if stepped_up or stepped_down:
            return max(base, up)
    return base


def pareto_prefilter_np(
    bitrates: np.ndarray,
    qualities: np.ndarray,
    must_keep_rows: Sequence[int] = (),
    bitrate_round: int = 6,
    *,
    eligible_rows: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Vectorized equivalent of create_ladder.pareto_prefilter.

    Returns row indices (into the candidate arrays) of the Pareto front,
    sorted by (bitrate asc, quality desc): collapse equal-bitrate ties keeping
    best quality, keep strictly-increasing quality as bitrate grows, then
    re-inject the protected rows.
    """
    b = np.asarray(bitrates, dtype=np.float64)
    q = np.asarray(qualities, dtype=np.float64)
    b_key_all = np.round(b, bitrate_round)
    rows = np.arange(len(b)) if eligible_rows is None else eligible_rows
    order = rows[np.lexsort((-q[rows], b_key_all[rows]))]
    b_key = b_key_all[order]

    # First element of each equal-bitrate run has the best quality in the run
    run_start = np.concatenate(([True], b_key[1:] != b_key[:-1]))
    collapsed = order[run_start]

    # Pareto front: strictly increasing quality as bitrate increases
    qc = q[collapsed]
    prev_max = np.concatenate(([-np.inf], np.maximum.accumulate(qc)[:-1]))
    front = collapsed[qc > prev_max]

    if len(must_keep_rows):
        in_front = set(front.tolist())
        if eligible_rows is not None:
            must_keep_rows = np.intersect1d(must_keep_rows, eligible_rows)
        extra = [int(r) for r in must_keep_rows if int(r) not in in_front]
        if extra:
            front = np.concatenate((front, np.asarray(extra, dtype=front.dtype)))
            front = front[np.lexsort((-q[front], b[front]))]

    return front


def build_interval_inputs(
    ctx: LadderContext,
    *,
    t: int,
    cam,
    requests_path: Optional[Path],
    prev_kept_ids: Dict[str, Set[str]],
    prev_kept_ordered: Dict[str, List[str]],
    raycast_w: Optional[int] = None,
    raycast_h: Optional[int] = None,
    bandwidth_mbps: Optional[float] = None,
    bw_history: Optional[Sequence[float]] = None,
    object_names: Optional[Sequence[str]] = None,
    source_starts: Optional[Dict[str, int]] = None,
    log=print,
) -> IntervalInputs:
    all_objects = list(ctx.object_templates.keys())
    objects = list(object_names) if object_names is not None else all_objects
    object_sources = {name: source_object_name(name) for name in objects}
    unknown = [name for name, source in object_sources.items()
               if source not in ctx.object_templates]
    if unknown:
        raise ValueError(f"unknown ladder object(s): {', '.join(unknown)}")
    if not objects:
        raise ValueError("a ladder scene must contain at least one object")
    active = set(object_sources.values())
    indices = [i for i, name in enumerate(all_objects) if name in active]
    obj_to_idx = {all_objects[i]: j for j, i in enumerate(indices)}
    timings: Dict[str, float] = {}

    # ---- viewpoint stats (persistent scenes, low-res raycast) ----
    t0 = time.perf_counter()
    W = int(raycast_w or config.VIEW_RAYCAST_W)
    H = int(raycast_h or config.VIEW_RAYCAST_H)
    if cam is None:
        # No viewpoint available (default manifest at startup): neutral stats
        # — equal screen share and a representative mid-range distance ->
        # uniform object weights and generic quality predictions.
        mean_dists_arr = [4000.0] * len(indices)
        portions_arr = np.zeros(len(indices), dtype=np.float64)
        for name in objects:
            portions_arr[obj_to_idx[object_sources[name]]] = 1.0 / len(objects)
        log("[VIEW] no viewpoint - using neutral defaults (uniform weights)")
    else:
        mean_dists_arr, portions_arr = object_view_stats([ctx.scenes[i] for i in indices], cam, W, H)
    timings["raycast_ms"] = (time.perf_counter() - t0) * 1000.0

    # ---- per-object quality predict + Pareto prefilter ----
    t0 = time.perf_counter()
    manifests: Dict[str, ObjectManifest] = {}
    w_raw: Dict[str, float] = {}
    mean_dists: Dict[str, float] = {}
    portions: Dict[str, float] = {}
    res_arr = ctx.knobs["resolution"]
    crf_arr = ctx.knobs["crf"]
    qp_arr = ctx.knobs["qp"]
    eligible_rows = None
    if config.GTAVI_MESH_MIN_QP:
        eligible_rows = np.flatnonzero(qp_arr >= config.GTAVI_MESH_MIN_QP)
        if not eligible_rows.size:
            raise ValueError(f"GTA-VI catalogue has no geometry at QP >= {config.GTAVI_MESH_MIN_QP}")

    rate_maps = {}
    for o in objects:
        source = object_sources[o]
        idx = obj_to_idx[source]
        md = float(mean_dists_arr[idx])
        po = float(portions_arr[idx])
        mean_dists[o] = md
        portions[o] = po

        # Aliases share immutable source features and bitrate predictions, but
        # each gets its own viewpoint columns and solver state.
        Xq = ctx.Xq_by_obj[source].copy()
        if "mean_dist" in Xq.columns:
            Xq["mean_dist"] = md
        if "portion" in Xq.columns:
            Xq["portion"] = po
        q_pred = ctx.q_model.predict(Xq).astype(np.float32)
        if config.USE_ENCODED_RATES:
            spec = config.OBJECT_SPECS[source]
            start = int((source_starts or {}).get(source, spec.segment_start_frame(t)))
            rates = {sig: encoded_mbps(spec, start, config.N_FRAMES, config.FPS, *sig)
                     for sig in ctx.sig_to_row}
            b_pred = np.array([rates[sig] for sig in zip(res_arr, crf_arr, qp_arr)])
            rate_maps[o] = rates
        else:
            b_pred = ctx.b_pred_by_obj[source]

        prev_ids_o = prev_kept_ids.get(o, set())
        must_keep_rows = [ctx.rid_to_row[rid] for rid in prev_ids_o if rid in ctx.rid_to_row]
        front = pareto_prefilter_np(b_pred, q_pred, must_keep_rows, eligible_rows=eligible_rows)
        #log(f"[Pre-filter] before={len(b_pred)} after={len(front)} (protected={len(must_keep_rows)})")

        gcs = int(ctx.static_feats.get(source, {}).get("gcs", 0))
        # A rung the client cannot hold decoded is worse than not offering it:
        # the object skips the segment entirely rather than degrading. See
        # config.LADDER_MAX_TEXTURE_RESOLUTION for the memory arithmetic.
        cap = config.LADDER_MAX_TEXTURE_RESOLUTION
        within_cap = [r for r in front if cap <= 0 or int(res_arr[r]) <= cap]
        # Geometry floor: drop rungs coarser than the configured draco qp. qp is
        # quantization bits, so the floor is a minimum, not a maximum — see
        # config.LADDER_MIN_GEOMETRY_QP.
        qp_floor = config.LADDER_MIN_GEOMETRY_QP
        affordable = [r for r in within_cap
                      if qp_floor <= 0 or int(qp_arr[r]) >= qp_floor]
        if not affordable:
            # Never strand an object: keep the rung that comes closest to
            # satisfying the constraints — the finest geometry inside the
            # texture cap, or the narrowest texture rung if the cap itself
            # removed everything.
            affordable = [max(within_cap, key=lambda r: int(qp_arr[r]))] if within_cap \
                else [min(front, key=lambda r: int(res_arr[r]))]
        reps = [
            Rep(
                rep_id=ctx.rep_ids[r],
                bitrate_mbps=float(b_pred[r]),
                quality=float(q_pred[r]),
                meta={
                    "resolution": int(res_arr[r]),
                    "crf": int(crf_arr[r]),
                    "qp": int(qp_arr[r]),
                    "gcs": gcs,
                },
            )
            for r in affordable
        ]

        manifests[o] = ObjectManifest(
            obj_name=o, mean_dist=md, portion=po, reps=reps, view_resolution=(W, H)
        )
        w_raw[o] = compute_object_weight(po, md)

    timings["predict_pareto_ms"] = (time.perf_counter() - t0) * 1000.0

    w_bar = normalize_weights(w_raw)
    w_even = {o: 1.0 / len(objects) for o in objects}

    # ---- request statistics ----
    t0 = time.perf_counter()
    stats_r: Dict[str, List[float]] = {}
    bw = float(bandwidth_mbps) if isinstance(bandwidth_mbps, (int, float)) and bandwidth_mbps > 0 else None
    if bw is not None:
        # Single-client demand model: the reported request counts only mirror
        # the previous menu (one sample per object), so synthesize demand from
        # the client's measured bandwidth instead — see
        # simulate_requests_from_bandwidth for the oscillation this avoids.
        bw_floor = floor_tracking_bandwidth(bw, bw_history)
        stats_r = simulate_requests_from_bandwidth(
            manifests, w_bar, bw,
            n_budgets=config.LADDER_DEMAND_N_BUDGETS,
            gamma=config.LADDER_DEMAND_GAMMA,
            floor_bandwidth_mbps=bw_floor,
            min_support=config.LADDER_DEMAND_MIN_SUPPORT,
            floor_budget_frac=config.LADDER_FLOOR_BUDGET_FRAC,
        )
        support = min(sum(1 for v in stats_r[o] if v > 0) for o in manifests)
        log(f"[REQ] demand synthesized from client link estimate {bw:.1f} Mbps "
            f"(floor tracks {bw_floor:.1f}, min support={support} rungs)")
    elif t == 0 or requests_path is None:
        for o, man in manifests.items():
            stats_r[o] = simulate_requests_mixture(len(man.reps), total=100, seed=0)
    else:
        try:
            rec = load_request_record_for_seg(Path(requests_path), seg_id=t)
        except FileNotFoundError:
            rec = None  # client has not reported yet (fresh run)
        log(f"rec {rec}")
        counts_per_object = (rec.get("countsPerObject", {}) if rec else {}) or {}
        for o, man in manifests.items():
            rid2b = make_boundary_aware_rid2b(
                man=man,
                sig2b=rate_maps[o] if config.USE_ENCODED_RATES else ctx.sig2b_by_obj[object_sources[o]],
                prev_ladder_rids=prev_kept_ordered.get(o, []),
                top_push_steps=4,
                bot_push_steps=1,
            )
            samples = expand_counts_to_bitrate_samples(counts_per_object.get(o, {}), rid2b)
            # project onto the *global candidate list* (man.reps), not prev ladder
            stats_r[o] = project_bitrate_samples_floor(samples, man.reps)
    timings["stats_ms"] = (time.perf_counter() - t0) * 1000.0

    return IntervalInputs(
        manifests=manifests,
        stats_r=stats_r,
        w_bar=w_bar,
        w_even=w_even,
        prev_kept_ids={o: set(prev_kept_ids.get(o, set())) for o in objects},
        mean_dists=mean_dists,
        portions=portions,
        timings_ms=timings,
    )
