#!/usr/bin/env python3
import math
import sys, json, time, traceback
from pathlib import Path
from typing import Dict, List, Set

import open3d as o3d

from vstream import config
from vstream.ladder import create_ladder as cl
from vstream.ladder.create_ladder import (
    IntervalStats,
    PerObjectParams,
    SolveParams,
    package_all_reps_for_t,
    load_context,
    solve_otl,
)
from vstream.ladder.pipeline import build_interval_inputs, switch_budget_for_interval
from vstream.ladder.solver_dp import solve_otl_dp
from vstream.object_instances import source_object_name
from vstream.util import load_state, save_state_atomic, ensure_mtllib, write_ladder

# ----------------------------
# Heavy context (loaded ONCE)
# ----------------------------
CTX = None


def _load_once():
    global CTX
    if CTX is None:
        CTX = load_context()


def resolve_viewpoint_path(view_dir: Path, view_seg_id, t: int):
    """Pick the viewpoint file that weights this solve.

    Returns ``(path, note)``. A ``path`` of None means solve with neutral
    weights; ``note`` is a line to log, or None when nothing needs saying.

    The pose is NOT derivable from ``t``. The server's per-segment path solves
    ``t = reported + 1`` so the pose it just wrote is ``t - 1``, while its
    viewpoint-bootstrap path solves ``t = reported`` so the pose is ``t``. The
    server therefore names the pose explicitly in ``view_seg_id`` and this
    function never guesses.

    It used to read ``segment_{t}.json`` and, failing that,
    ``sorted(glob)[-1]``. SERVER_VIEWPOINTS_DIR is shared by every broadcast and
    is never cleared, so ``segment_{t}.json`` always existed as a leftover from
    an earlier run: every live solve silently weighted itself with a *previous
    run's* camera pose, and because the exact path existed the fallback message
    never printed. Measured 2026-08-17: the weights published for run
    quest3_20260817-125528 reproduced run quest3_20260817-121123's pose at the
    same index to L1 = 0.0 on every freshly solved segment, while its own
    intended pose was off by up to 1.53. At t=8 that handed 65% of the scene
    weight to an object 99 degrees off-axis with portion 0.0 that the client was
    culling in all four segments.

    Neutral weights are strictly better than another run's pose: uniform
    weighting is merely uninformed, whereas a borrowed pose actively steers
    quality at whatever that user happened to be looking at.
    """
    if view_seg_id is None:
        # Legacy callers (the root ladder_service.py compat shim for the old
        # external repo) do not send it. Keep their historical convention but
        # without the cross-run glob fallback.
        legacy = view_dir / f"segment_{t:04d}.json"
        if legacy.exists():
            return legacy, (f"no view_seg_id in request; using {legacy.name} for "
                            "t=%d (legacy convention)" % t)
        return None, (f"no view_seg_id in request and {legacy.name} is absent; "
                      "solving with neutral weights")

    view_seg_id = int(view_seg_id)
    if view_seg_id < 0:
        return None, ("no client pose yet (view_seg_id=%d); solving with neutral "
                      "weights" % view_seg_id)

    path = view_dir / f"segment_{view_seg_id:04d}.json"
    if path.exists():
        return path, None
    return None, (f"{path.name} is missing; solving with neutral weights rather "
                  "than a pose from another segment or run")


def handle_request(req: dict) -> dict:
    """
    req fields (strings/ints):
      current_seg_id, last_seg_id, view_dir, requests_path, state_path,
      view_seg_id (which viewpoint file weights this solve; see
        resolve_viewpoint_path - it is not derivable from current_seg_id),
      files_root (optional), objects (optional per-run subset),
      solver (optional: "dp"|"milp"), single_ladder,
      W/H (optional raycast resolution override)
    """
    t0 = time.time()
    timings: Dict[str, float] = {}

    t = int(req["current_seg_id"])
    pre_t = int(req["last_seg_id"])
    view_dir = Path(req["view_dir"])
    requests_path = Path(req["requests_path"])
    state_root = Path(req["state_path"])

    # allow per-broadcast files_root; propagates to the packaging cache
    # globals in create_ladder
    cl.set_roots(Path(req.get("files_root", config.FILES_ROOT)))

    single_ladder = bool(req.get("single_ladder", False))
    solver = str(req.get("solver", config.LADDER_SOLVER)).lower()
    print(f"ladder service single ladder: {single_ladder} solver: {solver}")

    raycast_w = int(req.get("W", config.VIEW_RAYCAST_W))
    raycast_h = int(req.get("H", config.VIEW_RAYCAST_H))

    available_objects = list(config.OBJECT_FEATURES.keys())
    requested_objects = req.get("objects")
    objects = list(requested_objects) if requested_objects is not None else available_objects
    object_sources = {name: source_object_name(name) for name in objects}
    unknown = [name for name, source in object_sources.items()
               if source not in config.OBJECT_FEATURES]
    if unknown:
        raise ValueError(f"unknown scene object(s): {', '.join(unknown)}")
    if not objects:
        raise ValueError("scene object list is empty")

    pre_state_path = state_root / f"state_{pre_t:04d}.json"
    state_path = state_root / f"state_{t:04d}.json"
    state = load_state(pre_state_path, objects)

    prev_kept_ids: Dict[str, Set[str]] = {o: set(state["prev_kept_ids"].get(o, [])) for o in objects}
    prev_kept_ordered: Dict[str, List[str]] = {o: list(state["prev_kept_ids"].get(o, [])) for o in objects}

    # No state (e.g. fresh run without a t=0 bootstrap pass): the ladder the
    # client is actually using is the previous segment's menu.json — seed the
    # previous kept set from it so switch budgets stay meaningful.
    if not any(prev_kept_ids.values()):
        boot_menu = cl.FILES_ROOT / f"t_{pre_t:02d}" / "menu.json"
        if boot_menu.exists():
            try:
                menu = json.loads(boot_menu.read_text())
                for o, entry in (menu.get("objects") or {}).items():
                    if o in prev_kept_ids:
                        rids = [r["id"] for r in entry.get("representations", [])]
                        prev_kept_ids[o] = set(rids)
                        prev_kept_ordered[o] = rids
                print(f"[STATE] Seeded prev_kept_ids from {boot_menu}")
            except Exception as e:
                print(f"[STATE] Could not seed prev_kept_ids from {boot_menu}: {e}")

    # viewpoint-dependent portion/dist (per request; persistent scenes). The
    # pose is whichever one the server just received - it names it in
    # view_seg_id, because it is not derivable from t. See
    # resolve_viewpoint_path for what reading segment_{t}.json did instead.
    #
    # The pose itself is already the client's PREDICTED pose: the Quest client
    # posts OrbitSelectionPose(), which is viewportPredictor.TryPredict() at
    # viewportPredictionWindowSec of lead (StreamingController.cs
    # OrbitSelectionPose/OrbitViewpointJson). Reading the right file is what
    # puts that prediction to work; nothing else here needs to change for it.
    view_path, view_note = resolve_viewpoint_path(
        view_dir, req.get("view_seg_id"), t)
    if view_note:
        print(f"[VIEW] {view_note}")
    cam_from_client = (
        o3d.io.read_pinhole_camera_parameters(str(view_path))
        if view_path is not None else None
    )

    # Retain the per-request share for floor tracking even during overlap.
    bw = req.get("bandwidth_mbps")
    use_client_bw = isinstance(bw, (int, float)) and math.isfinite(bw) and bw > 0

    scene_budget = req.get("scene_budget_mbps", bw)
    if not isinstance(scene_budget, (int, float)) or not math.isfinite(scene_budget) or scene_budget <= 0:
        scene_budget = bw if use_client_bw else None

    # Short bandwidth history, carried in state, so the published FLOOR can track
    # a trailing minimum while the ceiling tracks the current estimate, and so an
    # up-step can be detected to relax the switch budget for one interval.
    bw_history = [float(v) for v in (state.get("bw_history") or [])
                  if isinstance(v, (int, float)) and v > 0]
    prev_bw = state.get("scene_budget_mbps", bw_history[-1] if bw_history else None)

    inputs = build_interval_inputs(
        CTX,
        t=t,
        cam=cam_from_client,
        requests_path=requests_path,
        prev_kept_ids=prev_kept_ids,
        prev_kept_ordered=prev_kept_ordered,
        raycast_w=raycast_w,
        raycast_h=raycast_h,
        bandwidth_mbps=float(bw) if use_client_bw else None,
        bw_history=bw_history,
        object_names=objects,
        source_starts=req.get("start_idxs"),
    )
    timings.update(inputs.timings_ms)

    # Cap the EXPECTED SERVED scene bitrate at a multiple of the client's
    # bandwidth estimate. This is the ceiling mechanism: lambda trades away the
    # expensive top rungs until the demand-weighted expected cost fits, which
    # constrains what the menu costs without dictating where the rungs sit. The
    # The demand deliberately runs up to each object's catalogue maximum, so the
    # unconstrained solution is expensive and lambda has something to trim; see
    # config.LADDER_C_CAP_FACTOR.
    c_cap = config.c_cap_for_bandwidth(scene_budget)
    if c_cap is not None:
        src = (f"{config.LADDER_C_CAP_FACTOR:g}x scene budget {scene_budget:.1f}"
               if config.LADDER_C_CAP is None and scene_budget is not None else "absolute")
        # Never set a cap below what the catalogue can physically achieve. The
        # cheapest possible scene already costs sum_o min(b_o), so a lower cap is
        # infeasible and the solver falls back to the min-served ladder — a
        # degenerate stack of near-identical floor rungs — instead of finding a
        # graceful lambda. Whenever the estimate sits near the scene floor this
        # is the difference between a usable menu and a useless one.
        scene_floor = sum(min(float(r.bitrate_mbps) for r in inputs.manifests[o].reps)
                          for o in objects)
        if c_cap < scene_floor:
            print(f"[SOLVE] C_cap {c_cap:.1f} below the scene floor {scene_floor:.1f} "
                  f"({src}); raising to the floor — the link cannot carry this scene")
            c_cap = scene_floor
            src += ", floored"
        print(f"[SOLVE] C_cap={c_cap:.1f} Mbps ({src})")
    solve_params = SolveParams(alpha=config.LADDER_ALPHA, Q_bound=1.0, S_bound=1.0,
                               C_cap=c_cap, rung_budget=config.LADDER_RUNG_BUDGET,
                               rung_budget_frac=config.LADDER_RUNG_BUDGET_FRAC,
                               time_limit_s=3, msg=False)
    if t == 0:
        obj_params = {o: PerObjectParams(min_o=2, l_o=8, beta_o=8) for o in objects}
    else:
        beta = switch_budget_for_interval(
            scene_budget, prev_bw, beta_base=3)
        if beta != 3:
            print(f"[SOLVE] bandwidth up-step ({prev_bw:.1f} -> {scene_budget:.1f} Mbps); "
                  f"switch budget relaxed to beta_o={beta} for this interval")
        obj_params = {o: PerObjectParams(min_o=4, l_o=8, beta_o=beta) for o in objects}

    w_used = inputs.w_even if single_ladder else inputs.w_bar
    if single_ladder:
        print("-----Single ladder-----")
    stats = IntervalStats(r=inputs.stats_r, w_bar=w_used, prev_kept_ids=prev_kept_ids)

    t_solve = time.perf_counter()
    if solver == "milp":
        out = solve_otl(
            manifests=inputs.manifests,
            stats=stats,
            obj_params=obj_params,
            solve_params=solve_params,
            L_map=8,
            single_ladder=single_ladder,
            anchor_indices=(0,),
        )
    else:
        out = solve_otl_dp(
            manifests=inputs.manifests,
            stats=stats,
            obj_params=obj_params,
            solve_params=solve_params,
            single_ladder=single_ladder,
            lambda_init=state.get("lambda_cap"),
            # The client commits only a fraction of its estimate (client.js
            # getBandwidthBudget), so a published floor above that puts it in
            # deficit and it starts freezing objects. Use the STRUGGLING
            # multiplier: the floor has to stay affordable even in the regime
            # where the client has throttled itself, which is exactly when a
            # freeze is most costly.
            client_budget_mbps=((config.CLIENT_BUDGET_MULTIPLIER_STRUGGLING * float(bw))
                                if use_client_bw else None),
        )
    timings["solve_ms"] = (time.perf_counter() - t_solve) * 1000.0

    # update state
    new_prev = {o: [r.rep_id for r in reps] for o, reps in out["chosen_reps"].items()}
    state["prev_kept_ids"] = new_prev
    state["last_seg_id"] = int(t)
    # per-object weights the solver actually used (normalized), for debugging
    state["weights"] = {o: float(w_used.get(o, 0.0)) for o in objects}
    if "lambda_cap" in out:
        state["lambda_cap"] = float(out["lambda_cap"])
    if scene_budget is not None:
        state["scene_budget_mbps"] = scene_budget
    if use_client_bw:
        # keep just enough history for the floor's trailing minimum
        keep = max(2, int(config.LADDER_FLOOR_TRACK_WINDOW))
        state["bw_history"] = (bw_history + [float(bw)])[-keep:]
    save_state_atomic(state_path, state)

    # packaging + mpd — catalogs default to config; requests may still override
    obj_mesh_pattern_by_obj = req.get("obj_mesh_pattern_by_obj") or config.GT_OBJ_TEMPLATES
    obj_tex_pattern_by_obj = req.get("obj_tex_pattern_by_obj") or config.GT_PNG_TEMPLATES
    # Per-segment, not fixed: each object walks forward through its own sequence
    # and wraps when it runs out (600-frame UMA loops every 10 segments, the
    # 300-frame captures every 5), so segment t serves different source frames.
    configured_start_idxs = config.segment_start_frames(t)
    requested_start_idxs = req.get("start_idxs") or {}
    start_idxs = {
        name: int(requested_start_idxs.get(
            name, requested_start_idxs.get(
                object_sources[name], configured_start_idxs[object_sources[name]])))
        for name in objects
    }

    # Package every selected source representation once. Logical aliases keep
    # independent solver ladders, while their manifest entries point back to
    # these existing source media directories.
    packaged_reps = {}
    packaged_ids = {}
    for name, reps in out["chosen_reps"].items():
        source = object_sources[name]
        packaged_reps.setdefault(source, [])
        packaged_ids.setdefault(source, set())
        for rep in reps:
            if rep.rep_id not in packaged_ids[source]:
                packaged_reps[source].append(rep)
                packaged_ids[source].add(rep.rep_id)
    package_out = {**out, "chosen_reps": packaged_reps}
    package_start_idxs = {
        source: int(requested_start_idxs.get(source, configured_start_idxs[source]))
        for source in packaged_reps
    }

    t_pack = time.perf_counter()
    package_all_reps_for_t(
        t=t, out=package_out,
        obj_mesh_pattern_by_obj=obj_mesh_pattern_by_obj,
        obj_tex_pattern_by_obj=obj_tex_pattern_by_obj,
        start_idxs=package_start_idxs,
        DRACO_ENCODER=config.DRACO_ENCODER,
        DRACO_DECODER=config.DRACO_DECODER,
        cl=config.DRACO_CL, DO_DECODE=False,
        FFMPEG="ffmpeg",
        FPS=config.FPS, PRESET=config.PRESET, PIX_FMT=config.PIX_FMT,
        N_FRAMES=config.N_FRAMES,
        ensure_mtllib=ensure_mtllib,
        parallel=True,
        max_workers=None,
    )
    timings["package_ms"] = (time.perf_counter() - t_pack) * 1000.0

    mpd_path = write_ladder(
        out=out,
        weight=w_used,
        t=t,
        files_root=cl.FILES_ROOT,
        start_idxs=start_idxs,
        n_frames=config.N_FRAMES,
        fps=config.FPS,
        object_sources=object_sources,
        quality_estimator=config.QUALITY_ESTIMATOR,
        bitrate_source="encoded" if config.USE_ENCODED_RATES else "predicted",
    )

    timings = {k: round(v, 1) for k, v in timings.items()}
    print(f"[TIMING] {json.dumps(timings)}")

    return {
        "status": out["status"],
        "t": t,
        "mpd_path": str(mpd_path),
        "solver": solver,
        "timings_ms": timings,
        "elapsed_sec": time.time() - t0,
    }


def main():
    # load heavy stuff once
    _load_once()

    # read JSON lines from stdin, write JSON lines to stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = handle_request(req)
        except Exception as e:
            resp = {
                "status": "error",
                "error": str(e),
                "traceback": traceback.format_exc(),
            }
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()

if __name__ == "__main__":
    main()
