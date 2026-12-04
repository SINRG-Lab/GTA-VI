import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import imageio
import numpy as np
import open3d as o3d

from vstream import config
from vstream.ladder.create_ladder import normalize_weights, compute_object_weight
from vstream.rendering import select_viewpoint
from vstream.util import render_meshes, flip_uv_v_inplace, compose_object_id_and_tri_id, visualize_object_id_map, masked_psnr, \
    qoe_for_segment, masked_ssim


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")

object_templates = config.OBJECT_COMPRESSED
object_gt = config.OBJECT_GT_DIR
obj_to_idx = config.OBJ_TO_IDX
START_FRAME_IDXs = config.START_FRAME_IDXS
GT_NAME_PREFIX = config.GT_NAME_PREFIX

FRAMES_PER_SEG = config.FRAMES_PER_SEG


def parse_rep(rep: str) -> Dict[str, str]:
    # rep example: r_res240_crf36_qp8
    parts = rep.split("_")
    out: Dict[str, str] = {}
    for p in parts:
        if p.startswith("res"):
            out["res"] = p.replace("res", "")
        elif p.startswith("crf"):
            out["crf"] = p.replace("crf", "")
        elif p.startswith("qp"):
            out["qp"] = p.replace("qp", "")    # "8"
    missing = [k for k in ("res", "crf", "qp") if k not in out]
    if missing:
        raise ValueError(f"Bad rep string '{rep}', missing {missing}")
    return out


def load_selection(seg_id: int):
    sel_path = Selection_dir / f"selection_{seg_id:04d}.json"
    if not sel_path.exists():
        print(f"[Warn] Missing selection file → skipping seg {seg_id}: {sel_path}")
        return None
    return json.loads(sel_path.read_text())


def seg_to_frame_range(obj_name: str, seg_id: int) -> Tuple[int, int]:
    """Inclusive [f_start, f_end] of source frames for that object and segment.

    Segments now advance through each object's own sequence and wrap on its own
    period (600-frame UMA every 10 segments, the 300-frame captures every 5),
    which has to match what the packager wrote or QoE scores the wrong frames.
    """
    spec = config.OBJECT_SPECS[obj_name]
    f_start = spec.segment_start_frame(seg_id)
    return f_start, f_start + FRAMES_PER_SEG - 1


def build_paths_for_object(obj_name: str, rep: str, seg_id: int) -> dict:
    base_dir = Path(object_templates[obj_name])
    gt_dir = Path(object_gt[obj_name])

    params = parse_rep(rep)
    res = params["res"]
    crf = params["crf"]
    qp = params["qp"]

    tex_dir = base_dir / "texture"/ f"{FRAMES_PER_SEG}" / f"decoded_w{res}_crf{crf}"
    geom_root = base_dir / "geometry"

    f_start, f_end = seg_to_frame_range(obj_name, seg_id)

    tex_paths: List[str] = []
    geom_paths: List[str] = []
    gt_paths: List[str] = []

    for f in range(f_start, f_end + 1):
        tex_paths.append(str(tex_dir / f"{obj_name}_fr{f:04d}.png"))

        geom_dir = geom_root / f"{obj_name}_{f:04d}"
        geom_paths.append(str(geom_dir / f"{obj_name}_qp_{qp}_decoded.obj"))

        gt_prefix = GT_NAME_PREFIX.get(obj_name, obj_name)
        gt_paths.append(str(gt_dir / f"{gt_prefix}_fr{f:04d}.obj"))

    return {
        "rep": rep,
        "params": params,
        "frame_range": (f_start, f_end),
        "texture_dir": str(tex_dir),
        "geometry_root": str(geom_root),
        "gt_dir": str(gt_dir),
        "texture_paths": tex_paths,
        "geometry_paths": geom_paths,
        "gt_mesh_paths": gt_paths,
    }


def build_gt_paths_for_object(obj_name: str, seg_id: int) -> List[str]:
    """GT mesh paths for one object over the segment's frames (no rep needed)."""
    gt_dir = Path(object_gt[obj_name])
    f_start, f_end = seg_to_frame_range(obj_name, seg_id)
    gt_prefix = GT_NAME_PREFIX.get(obj_name, obj_name)
    return [str(gt_dir / f"{gt_prefix}_fr{f:04d}.obj") for f in range(f_start, f_end + 1)]


def resolve_object_states(sel: dict, last_rep_by_obj: Dict[str, str]) -> Dict[str, dict]:
    """
    Decide the render state of EVERY configured object for this segment:
      - "ok":      downloaded this segment -> render the selected rep
      - "frozen":  not downloaded in time  -> render the last rep left in the buffer
      - "missing": nothing left in buffer  -> render nothing
    Updates last_rep_by_obj in place when an object downloads a rep.
    """
    objects = sel.get("objects", {}) or {}

    out: Dict[str, dict] = {}
    for obj_name in object_templates.keys():
        if obj_name not in object_gt:
            print(f"[Warning] obj not in object_gt: {obj_name}")
            continue

        obj_info = objects.get(obj_name)
        rep_id = None
        if isinstance(obj_info, str):
            rep_id = obj_info
        elif isinstance(obj_info, dict):
            decision = str(obj_info.get("decision") or "download").strip().lower()
            if decision != "freeze":
                rep_id = obj_info.get("repId") or obj_info.get("repID") or obj_info.get("rep")
        elif obj_info is not None:
            raise TypeError(f"Bad selection format for obj={obj_name}: {type(obj_info)}")

        if rep_id:
            last_rep_by_obj[obj_name] = rep_id
            out[obj_name] = {"state": "ok", "rep_id": rep_id}
        elif obj_name in last_rep_by_obj:
            out[obj_name] = {"state": "frozen", "rep_id": last_rep_by_obj[obj_name]}
        else:
            out[obj_name] = {"state": "missing", "rep_id": None}

    return out


# ============================================================
# Stall extraction from SAME selection json
# ============================================================
def load_stall_from_selection(sel: dict, obj_names) -> Dict[str, float]:
    """
    Returns per-object stall duration for THIS segment.
    Uses per-object segmentStallDurationSec when present; otherwise defaults to 0.
    """
    objs = sel.get("objects", {}) or {}
    stall_dur_by_obj: Dict[str, float] = {}

    for o in obj_names:
        info = objs.get(o, {})
        if isinstance(info, dict):
            stall_dur_by_obj[o] = float(info.get("segmentStallDurationSec", 0.0) or 0.0)
        else:
            stall_dur_by_obj[o] = 0.0

    return stall_dur_by_obj



# Stall level weights: a missing object (nothing to show) hurts more than a
# frozen one (stale content still on screen).
STALL_LEVEL_WEIGHT = {"missing": 1.0, "frozen": 0.6, "ok": 0.0}

SEG_DURATION_SEC = FRAMES_PER_SEG / float(config.FPS)


# ============================================================
# Frame-weighted QoE terms (what you asked for)
# ============================================================
def qoe_terms_for_frame(
    *,
    q_frame_by_obj: Dict[str, float],
    w_bar_frame: Dict[str, float],
    prev_quality_by_obj: Optional[Dict[str, float]],
    switch_penalty: float = 0.0,
    stall_dur_by_obj: Optional[Dict[str, float]] = None,
    state_by_obj: Optional[Dict[str, dict]] = None,
    stall_lambda: float = 0.0,
    stall_beta: float = 1.0,
    stall_gamma: float = 1.0,
) -> Tuple[float, float, float]:
    # ---- quality term (frame): sum_o w_o,f * q_o,f ----
    Qf = 0.0
    for o, q in q_frame_by_obj.items():
        q = float(q)
        #print("q_frame_by_obj", o, q, float(w_bar_frame.get(o, 0.0)))
        if not math.isfinite(q):
            continue
        Qf += float(w_bar_frame.get(o, 0.0)) * q
    #print("Qf", Qf)
    # ---- switch term (frame): sum_o w_o,f * beta * [q_prev_o - q_new_o,f]_+ ----
    Sf = 0.0
    if prev_quality_by_obj is not None and switch_penalty > 0.0:
        for o, q_new in q_frame_by_obj.items():
            if o not in prev_quality_by_obj:
                continue
            q_prev = float(prev_quality_by_obj[o])
            q_new = float(q_new)
            if not (math.isfinite(q_prev) and math.isfinite(q_new)):
                continue
            if q_prev > q_new:
                print("q_prev > q_new", q_prev, q_new)
                Sf += float(w_bar_frame.get(o, 0.0)) * float(switch_penalty) * (q_prev - q_new)
    print(f"[QoE] Sf: {Sf}")

    # ---- stall term (frame):
    #   Tf = lambda * sum_o c(level_o) * (w_o,f^stall_gamma) * (L_o^stall_beta)
    #   with stall level weights c: missing=1.0, frozen=0.6
    Tf = 0.0
    if stall_lambda > 0.0:
        agg = 0.0
        for o in q_frame_by_obj.keys():
            w = float(w_bar_frame.get(o, 0.0))
            if w <= 0.0:
                continue

            state = str(((state_by_obj or {}).get(o) or {}).get("state", "ok"))
            L = float((stall_dur_by_obj or {}).get(o, 0.0) or 0.0)

            # frozen/missing lasts the whole segment when no duration is reported
            if state in ("frozen", "missing") and L <= 0.0:
                L = SEG_DURATION_SEC

            if state == "ok":
                # a plain rebuffer stall on a downloaded object counts full weight
                sev = 1.0 if L > 0.0 else 0.0
            else:
                sev = STALL_LEVEL_WEIGHT.get(state, 0.0)

            if L <= 0.0 or sev <= 0.0:
                continue

            print("stall", o, state, "sev", sev, "w", w, "L", L, L ** float(stall_beta))
            agg += sev * (w ** float(stall_gamma)) * (L ** float(stall_beta))

        if agg > 0.0:
            Tf = float(stall_lambda) * (agg)

    return Qf, Sf, Tf


def sum_object_bitrates(sel: dict, *, only_downloaded: bool = False) -> float:
    objs = sel.get("objects", {}) or {}
    total = 0.0
    for o, info in objs.items():
        if not isinstance(info, dict):
            continue
        if only_downloaded and not bool(info.get("downloaded", True)):
            continue
        b = info.get("bitrate", 0.0)
        try:
            total += float(b)
        except Exception:
            pass
    return float(total)

def ssim_to_utility(s: float, eps: float = 1e-6) -> float:
    if not math.isfinite(s):
        return float("nan")
    s = float(np.clip(s, eps, 1.0 - eps))
    return math.log(s / (1.0 - s))   # logit

# ============================================================
# Main (FULL updated loop)
# ============================================================
if __name__ == "__main__":
    save_images = True
    new_viewpoints = False
    W = 1920
    H = 1920

    render_out_dir = config.RENDERS_ROOT
    render_out_dir.mkdir(parents=True, exist_ok=True)
    # QoE params
    switch_beta = 0.5

    # Stall penalty params (set to what you want)
    stall_lambda = 5.0   # λ
    stall_beta = 2.0     # exponent on duration
    stall_gamma = 1.3    # outer exponent

    bitrate_lambda = 0.04  # tune
    bitrate_gamma = 1.0  # 1.0 = linear; try 1.5 or 2.0 if you want convex

    # QoE time series (one value per seg_id)

    meshes = []
    for mesh_path in config.GT_FIRST_FRAME_MESHES:
        m = o3d.io.read_triangle_mesh(mesh_path, enable_post_processing=True)
        m.compute_vertex_normals()
        meshes.append(m)

    if new_viewpoints:
        client_viewpoint_dir = config.Client_VIEWPOINTS_DIR
        for i in range(0, 10):
            cam_new = select_viewpoint(meshes, width=W, height=H)
            view_dir = client_viewpoint_dir / "new"
            view_dir.mkdir(parents=True, exist_ok=True)
            view_path = view_dir / f"view_{i:02d}.json"
            o3d.io.write_pinhole_camera_parameters(str(view_path), cam_new)
            print(f"[View] Saved new view: {view_path}")
        sys.exit(0)


    #experiments = ["nuwins-1", "nuwins-1-single", "nuwins-1-single-static", "nuwins-2", "nuwins-2-single", "nuwins-2-single-static"]
    experiments = ["lte_mckp"]


    for exp in experiments:
        print(exp)
        qoe_by_seg = []
        breakdown_by_seg = []
        prev_quality_by_obj = None
        last_rep_by_obj: Dict[str, str] = {}  # client buffer: last downloaded rep per object

        out_recon_root = render_out_dir / f"{exp}" / "recon"
        out_gt_root = render_out_dir / f"{exp}" / "gt"
        out_recon_root.mkdir(parents=True, exist_ok=True)
        out_gt_root.mkdir(parents=True, exist_ok=True)

        QOE_LOG_JSONL = config.RESULTS_ROOT / f"qoe_by_seg_{exp}.jsonl"
        QOE_SUMMARY_JSON = config.RESULTS_ROOT / f"qoe_summary_{exp}.json"

        QOE_LOG_JSONL.write_text("")
        QOE_SUMMARY_JSON.write_text("")


        Selection_dir = config.SERVER_SELECTIONS_ROOT / f"results/{exp}"
        Viewpoint_dir = config.SERVER_VIEWPOINTS_DIR



        for seg_id in range(0, 90):
            sel = load_selection(seg_id)
            if sel is None:
                continue  # skip this segment completely
            sum_bitrate_all = sum_object_bitrates(sel, only_downloaded=False)
            bitrate_penalty = float(bitrate_lambda) * (sum_bitrate_all ** float(bitrate_gamma))

            # per-object render state (ok / frozen / missing); updates last_rep_by_obj
            state_by_obj = resolve_object_states(sel, last_rep_by_obj)
            all_objs = list(state_by_obj.keys())
            print(f"[Seg {seg_id:04d}] states:", {o: st["state"] for o, st in state_by_obj.items()})

            # recon paths only for objects with something to render (ok or frozen)
            paths = {
                o: build_paths_for_object(o, st["rep_id"], seg_id)
                for o, st in state_by_obj.items() if st["rep_id"]
            }
            # GT paths for EVERY object — GT always renders the full scene
            gt_paths_by_obj = {o: build_gt_paths_for_object(o, seg_id) for o in all_objs}

            # stall info comes from SAME selection json
            stall_dur_by_obj = load_stall_from_selection(sel, all_objs)

            view_path = Viewpoint_dir / f"segment_{seg_id:04d}.json"
            cam = o3d.io.read_pinhole_camera_parameters(str(view_path))
            print(f"\n[Seg {seg_id:04d}] View: {view_path}")

            skip = {3}

            # ---- segment accumulators for QoE terms (frame-wise, then averaged) ----
            Q_sum = 0.0
            S_sum = 0.0
            T_sum = 0.0
            F_cnt = 0

            # ---- segment accumulators for prev_quality_by_obj (object-level average over frames) ----
            q_obj_sum = {o: 0.0 for o in all_objs}
            q_obj_cnt = {o: 0 for o in all_objs}

            for frame_idx_in_seg in range(0, 1):
                if frame_idx_in_seg in skip:
                    continue

                recon_meshes = []
                gt_meshes = []

                for obj in all_objs:
                    st = state_by_obj[obj]

                    # GT ALWAYS renders every object, whatever the client managed to show
                    gt_obj_path = gt_paths_by_obj[obj][frame_idx_in_seg]
                    gt_m = o3d.io.read_triangle_mesh(gt_obj_path, enable_post_processing=True)
                    if gt_m.is_empty():
                        raise RuntimeError(f"Failed GT mesh: {gt_obj_path}")
                    if not gt_m.has_vertex_normals():
                        gt_m.compute_vertex_normals()
                    gt_meshes.append(gt_m)

                    if st["state"] == "missing":
                        print(f"[Render] {obj}: MISSING (nothing in buffer) -> not rendered in recon")
                        continue

                    info = paths[obj]
                    recon_obj_path = info["geometry_paths"][frame_idx_in_seg]
                    recon_tex_path = info["texture_paths"][frame_idx_in_seg]
                    if st["state"] == "frozen":
                        print(f"[Render] {obj}: FROZEN -> rendering last buffered rep {st['rep_id']}")
                    print("object", obj, recon_obj_path, recon_tex_path)

                    recon_m = o3d.io.read_triangle_mesh(recon_obj_path, enable_post_processing=True)
                    if recon_m.is_empty():
                        raise RuntimeError(f"Failed recon mesh: {recon_obj_path}")
                    if not recon_m.has_vertex_normals():
                        recon_m.compute_vertex_normals()

                    if Path(recon_tex_path).exists():
                        tex_img = o3d.io.read_image(recon_tex_path)
                        try:
                            recon_m.textures = [tex_img]
                        except Exception as e:
                            print(f"[Warn] attach texture failed for {obj}: {e}")

                    flip_uv_v_inplace(recon_m)
                    recon_meshes.append(recon_m)

                # occlusion-aware masks
                #o3d.visualization.draw_geometries(recon_meshes)
                #o3d.visualization.draw_geometries(gt_meshes)
                obj_id_map, tri_id_map, depth_best, per_mesh, order, mean_dists, portions_all = compose_object_id_and_tri_id(meshes, cam, W, H)

                w_raw = {}
                mask_obj = {}
                for obj in all_objs:
                    idx = obj_to_idx[obj]
                    w_raw[obj] = compute_object_weight(float(portions_all[idx]), float(mean_dists[idx]))
                    mask_obj[obj] = (obj_id_map == idx)

                w_bar_frame = normalize_weights(w_raw)  # per-frame normalized weights
                print("weight", w_bar_frame)
                # render
                recon_rgb, _, _ = render_meshes(recon_meshes, width=W, height=H, camera_params=cam)
                gt_rgb, _, _ = render_meshes(gt_meshes, width=W, height=H, camera_params=cam)

                # per-frame per-object PSNR (UNweighted) + accumulate obj averages
                # missing/frozen objects are scored too: recon lacks (or freezes)
                # them while GT shows them, so their masked quality drops
                q_frame_by_obj: Dict[str, float] = {}
                for obj in all_objs:
                    #psnr = masked_psnr(gt_rgb, recon_rgb, mask_obj[obj])
                    #ssim = psnr
                    ssim = masked_ssim(gt_rgb, recon_rgb, mask_obj[obj])
                    q = float(ssim) if math.isfinite(ssim) else float("nan")
                    #q = ssim_to_utility(float(ssim))
                    #print("updated ssim", q)
                    q_frame_by_obj[obj] = q

                    #print("psnr", f"segment id: {seg_id}", f"obj name: {obj}", q, float(w_bar_frame.get(obj, 0.0)))
                    print("ssim", f"segment id: {seg_id}", f"obj name: {obj}", ssim, float(w_bar_frame.get(obj, 0.0)))

                    if math.isfinite(q):
                        q_obj_sum[obj] += q
                        q_obj_cnt[obj] += 1
                #print(q_frame_by_obj)
                #print(prev_quality_by_obj)
                # frame-weighted QoE terms
                Qf, Sf, Tf = qoe_terms_for_frame(
                    q_frame_by_obj=q_frame_by_obj,
                    w_bar_frame=w_bar_frame,
                    prev_quality_by_obj=prev_quality_by_obj,
                    switch_penalty=switch_beta,
                    stall_dur_by_obj=stall_dur_by_obj,
                    state_by_obj=state_by_obj,
                    stall_lambda=stall_lambda,
                    stall_beta=stall_beta,
                    stall_gamma=stall_gamma,
                )

                Q_sum += Qf
                S_sum += Sf
                T_sum += Tf
                F_cnt += 1

                # -------- SAVE OUTPUT --------
                if save_images:
                    out_recon = out_recon_root / f"seg{seg_id:04d}_frame{frame_idx_in_seg:02d}_recon.png"
                    out_gt = out_gt_root / f"seg{seg_id:04d}_frame{frame_idx_in_seg:02d}_gt.png"

                    recon_np = np.asarray(recon_rgb)
                    gt_np = np.asarray(gt_rgb)

                    imageio.imwrite(out_recon, recon_np)
                    imageio.imwrite(out_gt, gt_np)

                    print(f"[Saved] {out_recon}")
                    print(f"[Saved] {out_gt}")

            # ---- segment-level per-object quality (for NEXT segment switch baseline) ----
            quality_by_obj: Dict[str, float] = {}
            for obj in all_objs:
                if q_obj_cnt[obj] > 0:
                    quality_by_obj[obj] = q_obj_sum[obj] / q_obj_cnt[obj]
                else:
                    quality_by_obj[obj] = float("nan")
            print("quality by obj", quality_by_obj)
            switch_term_seg = 0.0
            if prev_quality_by_obj is not None and switch_beta > 0.0:
                for o, q_new_seg in quality_by_obj.items():
                    if o not in prev_quality_by_obj:
                        continue
                    q_prev_seg = float(prev_quality_by_obj[o])
                    q_new_seg = float(q_new_seg)
                    print("pre", o, q_prev_seg)
                    print("new", o, q_new_seg)
                    if not (math.isfinite(q_prev_seg) and math.isfinite(q_new_seg)):
                        continue
                    if q_prev_seg > q_new_seg:
                        switch_term_seg += switch_beta * (q_prev_seg - q_new_seg)

            # ---- segment-level QoE (average frame terms) ----
            if F_cnt == 0:
                qoe_seg = float("nan")
                breakdown = {"quality_term": float("nan"), "switch_term": float("nan"), "stall_term": float("nan")}
            else:
                Q_avg = Q_sum / F_cnt * 55
                S_avg = S_sum / F_cnt
                T_avg = T_sum / F_cnt
                qoe_seg = Q_avg - switch_term_seg - T_avg - bitrate_penalty
                breakdown = {
                    "quality_term": Q_avg,
                    "switch_term": switch_term_seg,
                    "stall_term": T_avg,
                    "bitrate_penalty": bitrate_penalty,
                    "sum_bitrate_all_objects": sum_bitrate_all,
                }

            print(f"[Seg {seg_id:04d}] QoE={qoe_seg:.6f} breakdown={breakdown}")

            qoe_by_seg.append(qoe_seg)
            breakdown_by_seg.append(breakdown)

            append_jsonl(QOE_LOG_JSONL, {
                "qoe": None if (qoe_seg is None or not math.isfinite(qoe_seg)) else float(qoe_seg),
                "seg_id": seg_id,
                "breakdown": {
                    "quality_term": None if not math.isfinite(breakdown["quality_term"]) else float(
                        breakdown["quality_term"]),
                    "switch_term": None if not math.isfinite(breakdown["switch_term"]) else float(breakdown["switch_term"]),
                    "stall_term": None if not math.isfinite(breakdown["stall_term"]) else float(breakdown["stall_term"]),
                    "bitrate_penalty": bitrate_penalty,
                },
                "quality_by_obj": {
                    o: (None if (q is None or not math.isfinite(float(q))) else float(q))
                    for o, q in quality_by_obj.items()
                },
                "prev_quality_by_obj": None if prev_quality_by_obj is None else {
                    o: (None if (q is None or not math.isfinite(float(q))) else float(q))
                    for o, q in prev_quality_by_obj.items()
                },
                "objects_used": list(paths.keys()),
                "state_by_obj": {o: st["state"] for o, st in state_by_obj.items()},
                "n_frames_used": int(F_cnt),
                "totalBitrate": sum_bitrate_all,
            })

            # update previous SEGMENT quality for next segment's switch term
            prev_quality_by_obj = quality_by_obj
            print("prev_quality_by_obj", prev_quality_by_obj)

        print("QoE per segment:", qoe_by_seg)
        # Create a flat one-line qoe array
        qoe_array_flat = "[" + ",".join(
            "null" if (q is None or not math.isfinite(float(q))) else f"{float(q):.6f}"
            for q in qoe_by_seg
        ) + "]"

        # Build the rest of your JSON structure (except qoe_by_seg)
        summary = {
            "breakdown_by_seg": breakdown_by_seg,
            "seg_ids": list(range(0, 120)),
        }

        # Dump with indentation
        json_text = json.dumps(summary, indent=2)

        # Insert your flat array manually
        json_text = json_text.replace(
            '"breakdown_by_seg":',
            f'"qoe_by_seg": {qoe_array_flat},\n  "breakdown_by_seg":'
        )

        QOE_SUMMARY_JSON.write_text(json_text)

        print(f"[Saved] {QOE_LOG_JSONL}")
        print(f"[Saved] {QOE_SUMMARY_JSON}")