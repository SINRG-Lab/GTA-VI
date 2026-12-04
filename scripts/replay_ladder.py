#!/usr/bin/env python3
"""Offline A/B replay: DP solver vs ARTEMIS MILP over recorded viewpoints.

Replays the recorded server viewpoints (system/Server/server_viewpoints) and
request records (bitrate_intervals.jsonl) through the shared pipeline, solves
each interval with BOTH solvers (each evolving its own prev-kept state), and
scores both kept sets with the same floor-mapping scorer (evaluate_ladder).
Packaging is skipped.

Run: python scripts/replay_ladder.py [--out results/ladder_ab.jsonl]
"""
import argparse
import json
import time
from pathlib import Path

from vstream import config
from vstream.ladder.create_ladder import (
    IntervalStats,
    PerObjectParams,
    SolveParams,
    load_context,
    solve_otl,
)
from vstream.ladder.pipeline import build_interval_inputs
from vstream.ladder.solver_dp import evaluate_ladder, solve_otl_dp

import open3d as o3d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view_dir", default=str(config.SERVER_VIEWPOINTS_DIR))
    ap.add_argument("--requests_path",
                    default=str(config.SYSTEM_ROOT / "Server/server_results/bitrate_intervals.jsonl"))
    ap.add_argument("--out", default=str(config.RESULTS_ROOT / "ladder_ab.jsonl"))
    ap.add_argument("--synthetic", action="store_true",
                    help="use simulated request mixtures instead of recorded counts "
                         "(recorded runs predating the segmentId fix have unusable counts)")
    ap.add_argument("--c_cap", type=float, default=None,
                    help="expected-scene-bitrate cap (Mbps); default None matches "
                         "production, where the client owns the bandwidth constraint")
    args = ap.parse_args()

    view_dir = Path(args.view_dir)
    seg_ids = sorted(int(p.stem.split("_")[1]) for p in view_dir.glob("segment_*.json"))
    if not seg_ids:
        raise SystemExit(f"No segment_*.json viewpoints in {view_dir}")
    print(f"Replaying segments: {seg_ids}")

    ctx = load_context()
    objects = list(ctx.object_templates.keys())

    solve_params = SolveParams(alpha=config.LADDER_ALPHA, Q_bound=1.0, S_bound=1.0,
                               C_cap=None, time_limit_s=3, msg=False)
    requests_path = None if args.synthetic else Path(args.requests_path)

    # each solver evolves its own ladder state across the replay; the ordered
    # variant is bitrate-ascending (its ends are the ladder boundaries used by
    # the request-push logic)
    state = {name: {o: set() for o in objects} for name in ("dp", "milp")}
    state_ordered = {name: {o: [] for o in objects} for name in ("dp", "milp")}
    lam_prev = None
    rows = []

    for t in seg_ids:
        cam = o3d.io.read_pinhole_camera_parameters(str(view_dir / f"segment_{t:04d}.json"))
        if t == 0:
            obj_params = {o: PerObjectParams(min_o=2, l_o=8, beta_o=8) for o in objects}
        else:
            obj_params = {o: PerObjectParams(min_o=4, l_o=8, beta_o=3) for o in objects}

        row = {"t": t}
        for name in ("dp", "milp"):
            prev = state[name]
            inputs = build_interval_inputs(
                ctx, t=t, cam=cam, requests_path=requests_path,
                prev_kept_ids=prev,
                prev_kept_ordered=state_ordered[name],
                log=lambda *_: None,
            )
            stats = IntervalStats(r=inputs.stats_r, w_bar=inputs.w_bar, prev_kept_ids=prev)

            t0 = time.perf_counter()
            if name == "dp":
                out = solve_otl_dp(manifests=inputs.manifests, stats=stats,
                                   obj_params=obj_params, solve_params=solve_params,
                                   lambda_init=lam_prev)
                lam_prev = out.get("lambda_cap")
            else:
                out = solve_otl(manifests=inputs.manifests, stats=stats,
                                obj_params=obj_params, solve_params=solve_params,
                                L_map=8, single_ladder=False, anchor_indices=(0,))
            ms = (time.perf_counter() - t0) * 1000.0

            # Unclamped scorer: the milp_compat quirks (+sum(w_bar) offset and
            # the q<=0 clamp) collapse the objective to a constant 0 whenever
            # the total weighted loss is below 1.0, which is the normal case.
            score = evaluate_ladder(inputs.manifests, stats, out["chosen_ids"], solve_params)
            score_compat = evaluate_ladder(inputs.manifests, stats, out["chosen_ids"],
                                           solve_params, milp_compat=True)
            switches = sum(len(out["chosen_ids"][o] ^ prev[o]) for o in objects)
            row[name] = {
                "status": out["status"],
                "objective": round(score["objective"], 6),
                "objective_milp_compat": round(score_compat["objective"], 6),
                "q": round(score["q"], 6),
                "s": round(score["s"], 6),
                "served_mbps": round(score["expected_served_bitrate"], 3),
                "switches": switches,
                "solve_ms": round(ms, 1),
                "ladder_sizes": {o: len(out["chosen_ids"][o]) for o in objects},
                "demand_support": {o: int(sum(1 for v in inputs.stats_r[o] if v > 0))
                                   for o in objects},
            }
            state[name] = {o: set(out["chosen_ids"][o]) for o in objects}
            state_ordered[name] = {
                o: [r.rep_id for r in sorted(out["chosen_reps"][o],
                                             key=lambda rep: float(rep.bitrate_mbps))]
                for o in objects
            }
        rows.append(row)
        print(f"t={t:2d}  dp: obj={row['dp']['objective']:+.6f} served={row['dp']['served_mbps']:7.2f} "
              f"sw={row['dp']['switches']:2d} {row['dp']['solve_ms']:7.1f}ms | "
              f"milp: obj={row['milp']['objective']:+.6f} served={row['milp']['served_mbps']:7.2f} "
              f"sw={row['milp']['switches']:2d} {row['milp']['solve_ms']:8.1f}ms")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    n = len(rows)
    wins = sum(1 for r in rows if r["dp"]["objective"] >= r["milp"]["objective"] - 1e-9)
    worst = min((r["dp"]["objective"] - r["milp"]["objective"]) for r in rows)
    dp_ms = sorted(r["dp"]["solve_ms"] for r in rows)
    milp_ms = sorted(r["milp"]["solve_ms"] for r in rows)
    print(f"\nDP >= MILP objective on {wins}/{n} segments; worst gap {worst:+.6f}")
    print(f"solve time  dp: median={dp_ms[n//2]:.1f}ms max={dp_ms[-1]:.1f}ms | "
          f"milp: median={milp_ms[n//2]:.1f}ms max={milp_ms[-1]:.1f}ms")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
