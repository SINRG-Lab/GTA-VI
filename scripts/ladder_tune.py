#!/usr/bin/env python3
"""Replay a finished run's viewpoints + bandwidth estimates through the solver
over a grid of demand/budget settings, so the knobs can be chosen from data.

Columns:
  ceil/est   median published ceiling / bandwidth estimate.
  ceilmin    WORST segment's ceiling/estimate, and <1x the fraction of segments
             below 1.0. The median hides these: at one point 27% of segments
             published a ceiling under the estimate while the median read 1.19,
             so the client could not spend its link. Judge on ceilmin, not median.
  floor/est  median published floor / estimate. Must stay under
             CLIENT_BUDGET_MULTIPLIER_STRUGGLING or the client freezes objects.
  r          Pearson(estimate, ceiling) - does the menu move with the link.
  rho_lo     within-segment Spearman(object weight, position of the ladder's
  rho_hi     FLOOR / CEILING within that object's own catalog range). These are
             the "important objects get a higher ladder at both ends" property.
             They replace an earlier span-based rho, which measured the ladder's
             WIDTH - equivalent to its position only while the floor was pinned
             at the cheapest rep. Expect them to hold only between the scene
             floor and the saturation point sum(b_max)/hi_f; outside that band
             there is either no surplus to allocate or every object is capped.
  REGRET     THE ACCEPTANCE METRIC. Weighted quality the client loses by picking
             from the published menu instead of the full Pareto front, at its own
             budget. Demand-independent, unlike q_raw (which is measured against
             whichever demand distribution is under test, so a narrower demand
             mechanically shrinks it). Units match QoE's Q_avg/55.
  deficit    fraction of segments where the cheapest published scene exceeds the
             client's budget, i.e. it must freeze objects. Dominated by the scene
             floor, so largely invariant to these knobs.

The t=0 segment is excluded: the client reports its pre-measurement default
(client.js estimatedBandwidth = 5) before it has measured anything, which as a
single 46x outlier dominates a mean of ratios.

Run: python scripts/ladder_tune.py --stride 3 --c-cap-factor 0.9 0.95 1.0
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import open3d as o3d

from vstream import config
from vstream.ladder.create_ladder import (
    IntervalStats,
    PerObjectParams,
    SolveParams,
    load_context,
)
from vstream.ladder.pipeline import (
    build_interval_inputs,
    floor_tracking_bandwidth,
    switch_budget_for_interval,
)
from vstream.ladder.solver_dp import solve_otl_dp


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    den = math.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den else float("nan")


def recorded_bandwidth(selections_dir: Path):
    out = {}
    for p in sorted(selections_dir.glob("selection_*.json")):
        t = int(p.stem.split("_")[1])
        try:
            sel = json.loads(p.read_text())
        except Exception:
            continue
        bw = sel.get("estimatedBandwidth")
        if isinstance(bw, (int, float)) and bw > 0:
            out[t] = float(bw)
    return out


def replay(ctx, objects, segs, bw_by_t, cams, *, rung_budget, n_budgets,
           rung_budget_frac=None, cap_factor=None):
    prev = {o: set() for o in objects}
    prev_ord = {o: [] for o in objects}
    sp = SolveParams(alpha=config.LADDER_ALPHA, Q_bound=1.0, S_bound=1.0,
                     C_cap=None, rung_budget=rung_budget,
                     rung_budget_frac=rung_budget_frac, msg=False)
    rows = []
    bw_history = []
    for t in segs:
        cam = o3d.io.read_pinhole_camera_parameters(str(cams[t]))
        prev_bw = bw_history[-1] if bw_history else None
        beta_t = 8 if t == segs[0] else switch_budget_for_interval(
            bw_by_t[t], prev_bw, beta_base=3)
        op = {o: PerObjectParams(min_o=4, l_o=8, beta_o=beta_t) for o in objects}
        inputs = build_interval_inputs(
            ctx, t=t, cam=cam, requests_path=None, prev_kept_ids=prev,
            prev_kept_ordered=prev_ord, bandwidth_mbps=bw_by_t[t],
            bw_history=bw_history, log=lambda *a: None,
        )
        stats = IntervalStats(r=inputs.stats_r, w_bar=inputs.w_bar, prev_kept_ids=prev)
        # per-interval cap, as production; cap_factor overrides the config default
        sp.C_cap = ((cap_factor * bw_by_t[t]) if cap_factor
                    else config.c_cap_for_bandwidth(bw_by_t[t]))
        out = solve_otl_dp(manifests=inputs.manifests, stats=stats, obj_params=op,
                           solve_params=sp, warn_degenerate=False,
                           client_budget_mbps=config.CLIENT_BUDGET_MULTIPLIER_STRUGGLING * bw_by_t[t])
        objs = {}
        for o in objects:
            brs = sorted(float(r.bitrate_mbps) for r in out["chosen_reps"][o])
            objs[o] = {"min": brs[0], "max": brs[-1], "n": len(brs),
                       "weight": float(inputs.w_bar[o]),
                       "menu_items": [(float(r.bitrate_mbps), float(r.quality))
                                      for r in out["chosen_reps"][o]],
                       "front_items": [(float(r.bitrate_mbps), float(r.quality))
                                       for r in inputs.manifests[o].reps]}
        rows.append({"t": t, "bw": bw_by_t[t], "objs": objs,
                     "ceiling": sum(v["max"] for v in objs.values()),
                     "floor": sum(v["min"] for v in objs.values()),
                     "q_raw": out["q_raw"],
                     "lam": out["lambda_cap"],
                     "served": out["expected_served_bitrate"],
                     "rungs": sum(v["n"] for v in objs.values())})
        prev = {o: set(out["chosen_ids"][o]) for o in objects}
        prev_ord = {o: [r.rep_id for r in sorted(out["chosen_reps"][o],
                                                 key=lambda x: float(x.bitrate_mbps))]
                    for o in objects}
        bw_history = (bw_history + [float(bw_by_t[t])])[-config.LADDER_FLOOR_TRACK_WINDOW:]
    return rows


def _mckp_value(items, weights, budget):
    """Approximate the client's own problem: maximize sum_o w_o*Q_o subject to
    sum_o b_o <= budget, choosing one (b, Q) per object.

    Lagrangian bisection on the per-object argmax of w_o*Q - lam*b. Near-exact
    for an MCKP of this size and far cheaper than replicating the client's
    quantized dict DP (ClientCore/abr.js solveMCKP_DP). Returns
    (value, spend, feasible): infeasible means even the cheapest choice for every
    object exceeds the budget, which is the client's deficit/freeze path.
    """
    objs = list(items.keys())
    cheapest = {o: min(items[o], key=lambda bq: bq[0]) for o in objs}
    min_spend = sum(cheapest[o][0] for o in objs)
    if min_spend > budget + 1e-9:
        return (sum(weights[o] * cheapest[o][1] for o in objs), min_spend, False)

    def pick(lam):
        tot_v = tot_b = 0.0
        for o in objs:
            b, q = max(items[o], key=lambda bq: weights[o] * bq[1] - lam * bq[0])
            tot_v += weights[o] * q
            tot_b += b
        return tot_v, tot_b

    lo, hi = 0.0, 1.0
    for _ in range(60):
        if pick(hi)[1] <= budget:
            break
        hi *= 4.0
    else:
        return (sum(weights[o] * cheapest[o][1] for o in objs), min_spend, True)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if pick(mid)[1] <= budget:
            hi = mid
        else:
            lo = mid
    v, b = pick(hi)
    return (v, b, True)


def menu_regret(rows):
    """Weighted-quality the client LOSES by choosing from the published menu
    instead of the full Pareto front, at its own budget
    (config.CLIENT_BUDGET_MULTIPLIER x its estimate).

    This is the acceptance metric, because neither of the two obvious candidates
    works: the ceiling/estimate ratio is the GOAL, not the benefit, and `q_raw`
    is computed against whichever demand distribution is under test, so a
    narrower demand mechanically shrinks it. Regret is demand-independent, and
    its units are weighted quality — the same quantity as QoE's Q_avg/55
    (vstream/evaluation/QoE.py) — so a reduction converts to QoE points.
    """
    regrets, deficits = [], 0
    for r in rows:
        budget = config.CLIENT_BUDGET_MULTIPLIER * r["bw"]
        pub = {o: v["menu_items"] for o, v in r["objs"].items()}
        full = {o: v["front_items"] for o, v in r["objs"].items()}
        w = {o: v["weight"] for o, v in r["objs"].items()}
        v_pub, _, feasible = _mckp_value(pub, w, budget)
        v_full, _, _ = _mckp_value(full, w, budget)
        regrets.append(v_full - v_pub)
        if not feasible:
            deficits += 1
    return float(np.mean(regrets)), deficits / max(1, len(rows))


def score(rows):
    est = np.array([r["bw"] for r in rows])
    ceil_ = np.array([r["ceiling"] for r in rows])
    cat_max, cat_min = {}, {}
    for r in rows:
        for o, v in r["objs"].items():
            cat_max[o] = max(cat_max.get(o, 0.0), v["max"])
            cat_min[o] = min(cat_min.get(o, 1e9), v["min"])
    cat_span = {o: max(1e-9, cat_max[o] - cat_min[o]) for o in cat_max}

    raw, norm, pos_lo, pos_hi = [], [], [], []
    for r in rows:
        spans = {o: v["max"] - v["min"] for o, v in r["objs"].items()}
        tot = sum(spans.values())
        if tot <= 0:
            continue
        ws = np.array([r["objs"][o]["weight"] for o in spans])
        raw.append(spearman(ws, np.array([spans[o] / tot for o in spans])))
        fr = np.array([spans[o] / cat_span[o] for o in spans])
        norm.append(spearman(ws, fr / fr.sum()))
        # POSITION of the window within each object's own catalog, at both ends.
        # This is the property actually being designed for ("important objects
        # get a higher ladder in both the lowest and the highest version").
        # rho_norm measures the window's WIDTH, which was equivalent to its
        # position only while the floor was pinned at the cheapest rep.
        pos_lo.append(spearman(ws, np.array(
            [(r["objs"][o]["min"] - cat_min[o]) / cat_span[o] for o in spans])))
        pos_hi.append(spearman(ws, np.array(
            [(r["objs"][o]["max"] - cat_min[o]) / cat_span[o] for o in spans])))
    return {
        "ratio_med": float(np.median(ceil_ / est)),
        "ratio_min": float(np.min(ceil_ / est)),
        "below1": float(np.mean((ceil_ / est) < 1.0)),
        "r": float(np.corrcoef(est, ceil_)[0, 1]),
        "rho_raw": float(np.nanmean(raw)),
        "rho_norm": float(np.nanmean(norm)),
        "q_raw": float(np.mean([r["q_raw"] for r in rows])),
        "rungs": float(np.mean([r["rungs"] for r in rows])),
        "floor_ratio_med": float(np.median([r["floor"] / r["bw"] for r in rows])),
        "served_ratio_med": float(np.median([r["served"] / r["bw"] for r in rows])),
        "lam_binding": float(np.mean([1.0 if r["lam"] > 0 else 0.0 for r in rows])),
        "rho_pos_lo": float(np.nanmean(pos_lo)),
        "rho_pos_hi": float(np.nanmean(pos_hi)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selections", default="system/Server/server_selections")
    ap.add_argument("--view_dir", default=str(config.SERVER_VIEWPOINTS_DIR))
    ap.add_argument("--stride", type=int, default=3, help="subsample segments")
    ap.add_argument("--c-cap-factor", type=float, nargs="+", default=[0.9, 0.95, 1.0, 1.1],
                    help="sweep the expected-served cap as a multiple of the estimate; "
                         "this is the ceiling control")
    ap.add_argument("--rung-budget", type=int, nargs="+", default=[0, 44, 38])
    ap.add_argument("--rung-budget-frac", type=float, nargs="+", default=None,
                    help="scene-size-independent alternative to --rung-budget: "
                         "position in [0,1] within [sum min_o, sum l_o]")
    args = ap.parse_args()

    ctx = load_context()
    objects = list(ctx.object_templates.keys())
    bw_by_t = recorded_bandwidth(Path(args.selections))
    cams = {int(p.stem.split("_")[1]): p
            for p in sorted(Path(args.view_dir).glob("segment_*.json"))}
    segs = [t for t in sorted(bw_by_t) if t in cams and t > 0][:: args.stride]
    if not segs:
        raise SystemExit("no segments with both a viewpoint and a bandwidth estimate")
    print(f"replaying {len(segs)} segments (t={segs[0]}..{segs[-1]}, stride {args.stride}); "
          f"est_bw {min(bw_by_t[t] for t in segs):.0f}-{max(bw_by_t[t] for t in segs):.0f} Mbps")
    print(f"\n{'capf':>4} {'budget':>11} | {'ceil/est':>8} {'floor/est':>9} "
          f"{'ceilmin':>8} {'<1x':>5} {'served/est':>10} {'lam>0':>6} "
          f"{'rho_lo':>7} | {'REGRET':>8} {'deficit':>7}")
    print("-" * 104)
    use_frac = args.rung_budget_frac is not None
    budgets = args.rung_budget_frac if use_frac else args.rung_budget
    for cf in args.c_cap_factor:
        for rb in budgets:
            rows = replay(ctx, objects, segs, bw_by_t, cams,
                          rung_budget=(None if use_frac else (None if rb == 0 else int(rb))),
                          rung_budget_frac=(rb if use_frac else None),
                          n_budgets=config.LADDER_DEMAND_N_BUDGETS,
                          cap_factor=cf)
            s = score(rows)
            reg, defrac = menu_regret(rows)
            label = f"{rb:.3f}" if use_frac else (str(int(rb)) if rb else "-")
            print(f"{cf:>4.2f} {label:>11} | {s['ratio_med']:>8.2f} "
                  f"{s['floor_ratio_med']:>9.2f} {s['ratio_min']:>8.2f} "
                  f"{s['below1']:>5.0%} {s['served_ratio_med']:>10.2f} "
                  f"{s['lam_binding']:>6.0%} {s['rho_pos_lo']:>7.2f} | "
                  f"{reg:>8.4f} {defrac:>7.0%}")


if __name__ == "__main__":
    main()
