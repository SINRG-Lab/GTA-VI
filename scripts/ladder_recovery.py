#!/usr/bin/env python3
"""Measure how fast the published ladder tracks a bandwidth step.

The switch budget beta_o bounds |S sym-diff prev| per interval, so the ladder
cannot jump to a new operating point in one segment. This replays a synthetic
bandwidth step (low -> high -> low) through the real pipeline and reports, per
segment, the switch count, the top published rung, and the achieved quality
loss, so the beta_o / churn trade-off can be judged from data instead of guessed.

Run: python scripts/ladder_recovery.py --betas 3 6 --probe dancer
"""
import argparse
from pathlib import Path

import open3d as o3d

from vstream import config
from vstream.ladder.create_ladder import (
    IntervalStats,
    PerObjectParams,
    SolveParams,
    load_context,
)
from vstream.ladder.pipeline import build_interval_inputs, switch_budget_for_interval
from vstream.ladder.solver_dp import solve_otl_dp


def run_trace(ctx, cam, objects, trace, beta, probe, solve_params, hold=3):
    prev = {o: set() for o in objects}
    prev_ord = {o: [] for o in objects}
    bw_history = []
    rows = []
    for t, bw in enumerate(trace):
        # mirror production: relax the switch budget on a detected up-step
        prev_bw = bw_history[-1] if bw_history else None
        beta_t = 8 if t == 0 else switch_budget_for_interval(bw, prev_bw, beta_base=beta)
        obj_params = {
            o: PerObjectParams(min_o=4, l_o=8, beta_o=beta_t) for o in objects
        }
        inputs = build_interval_inputs(
            ctx, t=t, cam=cam, requests_path=None, prev_kept_ids=prev,
            prev_kept_ordered=prev_ord, bandwidth_mbps=bw, bw_history=bw_history,
            log=lambda *a: None,
        )
        stats = IntervalStats(r=inputs.stats_r, w_bar=inputs.w_bar, prev_kept_ids=prev)
        solve_params.C_cap = config.c_cap_for_bandwidth(bw)   # per-interval, as production
        out = solve_otl_dp(manifests=inputs.manifests, stats=stats,
                           obj_params=obj_params, solve_params=solve_params,
                           warn_degenerate=False,
                           client_budget_mbps=config.CLIENT_BUDGET_MULTIPLIER_STRUGGLING * bw)
        switches = sum(len(out["chosen_ids"][o] ^ prev[o]) for o in objects)
        reps = sorted(out["chosen_reps"][probe], key=lambda r: float(r.bitrate_mbps))
        bw_history = (bw_history + [float(bw)])[-config.LADDER_FLOOR_TRACK_WINDOW:]
        rows.append({
            "t": t, "bw": bw, "switches": switches, "beta": beta_t,
            "floor_mbps": min((float(r.bitrate_mbps) for r in reps), default=0.0),
            "top_mbps": max((float(r.bitrate_mbps) for r in reps), default=0.0),
            "q_raw": out["q_raw"],
            "ladder": [round(float(r.bitrate_mbps), 1) for r in reps],
        })
        prev = {o: set(out["chosen_ids"][o]) for o in objects}
        prev_ord = {
            o: [r.rep_id for r in sorted(out["chosen_reps"][o],
                                         key=lambda x: float(x.bitrate_mbps))]
            for o in objects
        }
    return rows


def settle_index(rows, start):
    """First index at or after `start` where the ladder stops changing."""
    for i in range(start, len(rows)):
        if rows[i]["switches"] == 0:
            return i
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--betas", type=int, nargs="+", default=[3, 6])
    ap.add_argument("--low", type=float, default=5.0)
    ap.add_argument("--high", type=float, default=200.0)
    ap.add_argument("--hold", type=int, default=9, help="segments per plateau")
    ap.add_argument("--probe", default=None, help="object whose ladder is printed")
    ap.add_argument("--view_dir", default=str(config.SERVER_VIEWPOINTS_DIR))
    args = ap.parse_args()

    ctx = load_context()
    objects = list(ctx.object_templates.keys())
    probe = args.probe or objects[0]

    cams = sorted(Path(args.view_dir).glob("segment_*.json"))
    cam = o3d.io.read_pinhole_camera_parameters(str(cams[0])) if cams else None
    if cam is None:
        print(f"[VIEW] no viewpoints in {args.view_dir}; using neutral defaults")

    solve_params = SolveParams(alpha=config.LADDER_ALPHA, Q_bound=1.0, S_bound=1.0,
                               C_cap=None,   # set per-interval from bw below
                               rung_budget=config.LADDER_RUNG_BUDGET, msg=False)

    trace = ([args.low] * 3) + ([args.high] * args.hold) + ([args.low] * args.hold)
    up_at, down_at = 3, 3 + args.hold

    for beta in args.betas:
        rows = run_trace(ctx, cam, objects, trace, beta, probe, solve_params)
        print(f"\n=== beta_o={beta} ===")
        print(f"{'t':>3} {'bw':>7} {'be':>3} {'sw':>4} {'floor':>7} {'top':>7} "
              f"{'q_raw':>10}   ladder({probe})")
        for r in rows:
            print(f"{r['t']:>3} {r['bw']:>7.0f} {r['beta']:>3} {r['switches']:>4} "
                  f"{r['floor_mbps']:>7.1f} {r['top_mbps']:>7.1f} "
                  f"{r['q_raw']:>+10.5f}   {r['ladder']}")
        up = settle_index(rows, up_at)
        down = settle_index(rows, down_at)
        churn = sum(r["switches"] for r in rows[1:])
        print(f"  settle after step UP:   "
              f"{'never' if up is None else f'{up - up_at} segment(s)'}")
        print(f"  settle after step DOWN: "
              f"{'never' if down is None else f'{down - down_at} segment(s)'}")
        print(f"  converged q_raw high={rows[up_at + args.hold - 1]['q_raw']:+.5f} "
              f"low={rows[-1]['q_raw']:+.5f}   total switches (excl. bootstrap)={churn}")


if __name__ == "__main__":
    main()
