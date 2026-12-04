#!/usr/bin/env python3
"""Benchmark the three ways of solving the ladder problem: exhaustive search,
the ARTEMIS MILP, and the Lagrangian per-object DP.

The point is to separate the two things that make the DP fast, and to measure
rather than assert them:

  1. The objective decomposes over ADJACENT kept rungs, because floor mapping
     means kept rung j serves exactly the requests in [j, next kept). So a
     partial ladder only needs its last kept rung plus two additive counters,
     and "choose a subset" collapses into "choose a path through a layered
     graph": O(l_o * beta * m^2) instead of sum_k C(m, k).
  2. With no cross-object constraint the objects are INDEPENDENT, so the scene
     is |O| small problems rather than one of size |O|*m.

Exhaustive search is only run where it terminates (small m); beyond that it is
extrapolated from the measured per-subset rate and labelled as such. The
extrapolation is generous to exhaustive search: it assumes the per-subset cost
stays flat, ignoring the growing enumeration and memory overhead.

Modes:
  --mode scaling   synthetic single objects over a range of m. Shows where the
                   two curves diverge, and verifies exhaustive and DP agree
                   exactly wherever both can run.
  --mode real      the recorded scene (8 objects, real Pareto fronts) through
                   the actual pipeline, MILP vs DP head to head.

Run:
  python scripts/bench_solvers.py --mode scaling
  python scripts/bench_solvers.py --mode real --segment 74
"""
import argparse
import itertools
import math
import time
from math import comb
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from vstream import config
from vstream.ladder.create_ladder import (
    IntervalStats,
    PerObjectParams,
    SolveParams,
    solve_otl,
)
from vstream.ladder.solver_dp import (
    MU_OVERSHOOT,
    _object_dp_by_k,
    _prep_object_arrays,
    evaluate_ladder,
    solve_otl_dp,
)


# --------------------------------------------------------------------- helpers

class Rep:
    __slots__ = ("rep_id", "bitrate_mbps", "quality", "meta")

    def __init__(self, rid, b, q):
        self.rep_id, self.bitrate_mbps, self.quality = rid, float(b), float(q)
        self.meta = {}


class Man:
    def __init__(self, reps):
        self.reps = reps


class Stats:
    def __init__(self, r, w_bar, prev_kept_ids):
        self.r, self.w_bar, self.prev_kept_ids = r, w_bar, prev_kept_ids


def synthetic_object(m: int, seed: int = 0):
    """One object whose rate/quality shape mirrors the real catalogue: ~2.5x
    bitrate range, concave quality, most reps bunched at the bottom."""
    rng = np.random.default_rng(seed)
    u = np.sort(rng.random(m)) ** 1.8              # bottom-loaded, like the real front
    b = 11.0 + u * (28.0 - 11.0)
    q = 26.0 + 16.0 * (1.0 - np.exp(-3.0 * u))     # concave in bitrate
    reps = [Rep(f"r{i}", b[i], q[i]) for i in range(m)]
    r = [float(x) for x in rng.integers(0, 9, size=m)]
    return reps, r


# ------------------------------------------------------- exhaustive reference

def exhaustive_object(arr, *, w_o, a_p, s_p, lam, n_o, min_o, l_o, beta_o,
                      mu=0.0, force_rung0=True, deadline=None):
    """Enumerate every feasible kept set and score it under floor mapping.

    This is the honest baseline: it exploits NO structure, which is exactly the
    point of comparison. Returns (best_value, best_set, n_evaluated, timed_out).
    """
    m = arr["m"]
    b, Q, r, prev = arr["b"], arr["Q"], arr["r"], arr["prev"]
    prev_pos = {j for j in range(m) if prev[j]}
    best_v, best_S, n = -math.inf, None, 0

    lo_k, hi_k = min(min_o, m), min(l_o, m)
    for k in range(lo_k, hi_k + 1):
        for S in itertools.combinations(range(m), k):
            n += 1
            if deadline is not None and (n & 0xFFFF) == 0 and time.perf_counter() > deadline:
                return best_v, best_S, n, True
            if force_rung0 and S[0] != 0:
                continue
            if len(set(S) ^ prev_pos) > beta_o:
                continue
            j0 = S[0]
            v = 0.0
            if j0:                                  # demand below the published floor
                for i in range(j0):
                    v -= mu * r[i] * (b[j0] - b[i])
            t = 0
            for i in range(j0, m):
                while t + 1 < k and S[t + 1] <= i:
                    t += 1
                f = S[t]
                v += r[i] * (a_p * w_o * (Q[f] - Q[i]) + s_p * (b[i] - b[f]))
                v -= lam * r[i] * b[f] / n_o
            if v > best_v:
                best_v, best_S = v, S
    return best_v, best_S, n, False


def dp_best(arr, **kw):
    curve = _object_dp_by_k(arr, **kw)
    if not curve:
        return -math.inf, None
    k = max(curve, key=lambda k: curve[k][0])
    return curve[k][0], tuple(curve[k][1])


def true_value(arr, S, *, w_o, a_p, s_p, lam, n_o, mu, **_):
    """Untied objective of an explicit set, so DP and exhaustive are comparable
    without the DP's TIE_EPS stability tie-break."""
    m = arr["m"]
    b, Q, r = arr["b"], arr["Q"], arr["r"]
    S = sorted(S)
    v = 0.0
    for i in range(S[0]):
        v -= mu * r[i] * (b[S[0]] - b[i])
    for i in range(S[0], m):
        f = max(j for j in S if j <= i)
        v += r[i] * (a_p * w_o * (Q[f] - Q[i]) + s_p * (b[i] - b[f])) - lam * r[i] * b[f] / n_o
    return v


# ------------------------------------------------------------- counting model

def dp_steps(m: int, l_o: int, beta_o: int) -> int:
    """States x successors: (l_o rung counts) x (beta+1 switch budgets) x m last
    rungs, each considering <= m next rungs."""
    return l_o * (beta_o + 1) * m * m


def exhaustive_subsets(m: int, min_o: int, l_o: int) -> int:
    return sum(comb(m, k) for k in range(min(min_o, m), min(l_o, m) + 1))


# ------------------------------------------------------------------- scaling

def mode_scaling(args):
    min_o, l_o, beta_o = args.min_o, args.l_o, args.beta
    print(f"single object, |S| in [{min_o},{l_o}], beta={beta_o}, rung 0 forced")
    print(f"exhaustive time budget per point: {args.budget:.1f}s "
          f"(beyond that: extrapolated from the measured per-subset rate)\n")

    hdr = (f"{'m':>4} {'subsets':>18} {'DP steps':>11} | {'exhaustive':>13} "
           f"{'MILP':>10} {'DP':>9} | {'exh/DP':>10} {'agree':>6}")
    print(hdr)
    print("-" * len(hdr))

    rate = None            # measured subsets/second, for extrapolation
    for m in args.m:
        reps, r = synthetic_object(m, seed=1)
        n_o = max(1.0, sum(r))
        base = dict(w_o=0.25, a_p=1.0 / n_o, s_p=0.0, lam=0.0, n_o=n_o,
                    min_o=min_o, l_o=l_o, mu=MU_OVERSHOOT / n_o, force_rung0=True)

        # Seed a realistic previous ladder. Without one, keeping >= min_o rungs
        # from an empty set costs >= min_o switches, so the production beta=3 is
        # infeasible for BOTH solvers and the comparison is meaningless.
        arr0 = _prep_object_arrays(Man(reps), r, set())
        _, S0 = dp_best(arr0, beta_o=l_o, **base)
        prev_ids = {reps[arr0["order"][p]].rep_id for p in (S0 or ())}
        arr = _prep_object_arrays(Man(reps), r, prev_ids)
        kw = dict(beta_o=beta_o, **base)

        # --- DP (best of N, it is fast enough that timer noise matters) ---
        t_dp = math.inf
        for _ in range(args.repeat):
            t0 = time.perf_counter()
            v_dp, S_dp = dp_best(arr, **kw)
            t_dp = min(t_dp, time.perf_counter() - t0)

        # --- exhaustive, with a deadline ---
        n_sub = exhaustive_subsets(m, min_o, l_o)
        t0 = time.perf_counter()
        v_ex, S_ex, n_eval, timed_out = exhaustive_object(
            arr, deadline=t0 + args.budget, **kw)
        t_ex = time.perf_counter() - t0
        if not timed_out and t_ex > 0.02:
            rate = n_eval / t_ex                    # keep the freshest good rate
        if timed_out:
            est = n_sub / rate if rate else float("nan")
            ex_str = f"~{fmt_time(est)}*"
            agree = "-"
        elif S_dp is None or S_ex is None:
            ex_str = fmt_time(t_ex)
            agree = "infeas" if (S_dp is None and S_ex is None) else "NO"
        else:
            ex_str = fmt_time(t_ex)
            agree = "yes" if abs(true_value(arr, S_dp, **kw) - v_ex) < 1e-9 else "NO"

        # --- MILP on a one-object scene ---
        t_milp, milp_str = None, "-"
        if not args.no_milp:
            man = {"o": Man(reps)}
            st = Stats({"o": r}, {"o": 1.0}, {"o": set(prev_ids)})
            op = {"o": PerObjectParams(min_o=min_o, l_o=l_o, beta_o=beta_o)}
            sp = SolveParams(alpha=1.0, Q_bound=1.0, S_bound=1.0, C_cap=None,
                             time_limit_s=args.milp_limit, msg=False)
            t0 = time.perf_counter()
            try:
                out = solve_otl(manifests=man, stats=st, obj_params=op, solve_params=sp,
                                L_map=8, single_ladder=False, anchor_indices=(0,))
                t_milp = time.perf_counter() - t0
                milp_str = fmt_time(t_milp) + ("" if out["status"] == "Optimal" else "!")
            except Exception:
                milp_str = "err"

        ratio = (n_sub / rate / t_dp) if (timed_out and rate) else (t_ex / t_dp)
        print(f"{m:>4} {n_sub:>18,} {dp_steps(m, l_o, beta_o):>11,} | {ex_str:>13} "
              f"{milp_str:>10} {fmt_time(t_dp):>9} | {ratio:>10,.0f}x {agree:>6}")

    print("\n* extrapolated at the measured rate of "
          f"{rate:,.0f} subsets/s; assumes flat per-subset cost, which flatters")
    print("  exhaustive search. '!' = MILP did not prove optimality within its limit.")
    print("'agree' compares the DP's chosen set, rescored without its tie-break,")
    print("against the exhaustive optimum - so it checks OPTIMALITY, not just timing.")


def fmt_time(s: float) -> str:
    if s != s:
        return "n/a"
    if s < 1e-3:
        return f"{s * 1e6:.0f}us"
    if s < 1.0:
        return f"{s * 1e3:.1f}ms"
    if s < 90:
        return f"{s:.2f}s"
    if s < 3600 * 48:
        return f"{s / 60:.1f}min" if s < 3600 else f"{s / 3600:.1f}h"
    y = s / (3600 * 24 * 365.25)
    return f"{y:.1e}yr" if y >= 1 else f"{s / (3600 * 24):.1f}d"


# ---------------------------------------------------------------------- real

def mode_real(args):
    import open3d as o3d
    from vstream.ladder.create_ladder import load_context
    from vstream.ladder.pipeline import build_interval_inputs

    ctx = load_context()
    objs = list(ctx.object_templates.keys())
    cams = sorted(Path(args.view_dir).glob("segment_*.json"))
    if not cams:
        raise SystemExit(f"no viewpoints in {args.view_dir}")
    cam = o3d.io.read_pinhole_camera_parameters(str(cams[min(args.segment, len(cams) - 1)]))

    inputs = build_interval_inputs(
        ctx, t=args.segment, cam=cam, requests_path=None,
        prev_kept_ids={o: set() for o in objs}, prev_kept_ordered={o: [] for o in objs},
        bandwidth_mbps=args.bandwidth, bw_history=[args.bandwidth] * 5,
        log=lambda *a: None)
    ms = {o: len(inputs.manifests[o].reps) for o in objs}
    print(f"recorded scene, segment {args.segment}, bandwidth {args.bandwidth:.0f} Mbps")
    print(f"  {len(objs)} objects, {sum(ms.values())} candidate reps "
          f"({min(ms.values())}-{max(ms.values())} each)\n")

    sp = SolveParams(alpha=1.0, Q_bound=1.0, S_bound=1.0, C_cap=None,
                     rung_budget=config.LADDER_RUNG_BUDGET,
                     rung_budget_frac=config.LADDER_RUNG_BUDGET_FRAC,
                     time_limit_s=args.milp_limit, msg=False)

    # Seed a realistic previous ladder, otherwise beta=3 is infeasible for the
    # MILP (keeping 4-8 rungs from an empty set needs >3 switches) and it
    # returns Infeasible rather than a comparable answer.
    op_boot = {o: PerObjectParams(min_o=args.min_o, l_o=args.l_o, beta_o=args.l_o) for o in objs}
    st0 = IntervalStats(r=inputs.stats_r, w_bar=inputs.w_bar,
                        prev_kept_ids={o: set() for o in objs})
    boot = solve_otl_dp(manifests=inputs.manifests, stats=st0, obj_params=op_boot,
                        solve_params=sp, warn_degenerate=False)
    prev = {o: set(boot["chosen_ids"][o]) for o in objs}
    st = IntervalStats(r=inputs.stats_r, w_bar=inputs.w_bar, prev_kept_ids=prev)

    total_sub = 1.0
    log_sub = 0.0
    steps = 0
    for o in objs:
        n = exhaustive_subsets(ms[o], args.min_o, args.l_o)
        log_sub += math.log10(n)
        total_sub += n
        steps += dp_steps(ms[o], args.l_o, args.beta + 1)
    print("search space of the SCENE:")
    print(f"  joint exhaustive (all objects at once) : 10^{log_sub:.1f} combinations")
    print(f"  per-object exhaustive, summed          : {int(total_sub):,}")
    print(f"  DP elementary steps                    : {steps:,}\n")

    hdr = f"{'case':>22} {'solver':>6} {'wall':>10} {'status':>12} {'q_raw':>12} {'speedup':>8}"
    print(hdr)
    print("-" * len(hdr))
    for label, beta in ((f"beta={args.beta} ", args.beta),
                        (f"beta={args.l_o} ", args.l_o)):
        op = {o: PerObjectParams(min_o=args.min_o, l_o=args.l_o, beta_o=beta) for o in objs}
        t0 = time.perf_counter()
        om = solve_otl(manifests=inputs.manifests, stats=st, obj_params=op, solve_params=sp,
                       L_map=8, single_ladder=False, anchor_indices=(0,))
        t_m = time.perf_counter() - t0
        t_d = math.inf
        for _ in range(args.repeat):
            t0 = time.perf_counter()
            od = solve_otl_dp(manifests=inputs.manifests, stats=st, obj_params=op,
                              solve_params=sp, warn_degenerate=False)
            t_d = min(t_d, time.perf_counter() - t0)
        qm = evaluate_ladder(inputs.manifests, st, om["chosen_ids"], sp)["q_raw"]
        qd = evaluate_ladder(inputs.manifests, st, od["chosen_ids"], sp)["q_raw"]
        print(f"{label:>22} {'MILP':>6} {fmt_time(t_m):>10} {om['status']:>12} {qm:>12.6f} {'':>8}")
        print(f"{label:>22} {'DP':>6} {fmt_time(t_d):>10} {od['status']:>12} {qd:>12.6f} "
              f"{t_m / t_d:>7.0f}x")
    print("\nNote the MILP's q_raw is worse even when it reports Optimal: it is optimal")
    print("for its OWN formulation, which needs L_map=8 to stay tractable and therefore")
    print("forbids a request from being served by a rung more than 8 positions below.")
    print("The DP has no such window, so it optimises the true floor-mapping objective.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("scaling", "real"), default="scaling")
    ap.add_argument("--m", type=int, nargs="+",
                    default=[12, 16, 20, 24, 28, 40, 55, 89])
    ap.add_argument("--min_o", type=int, default=4)
    ap.add_argument("--l_o", type=int, default=8)
    ap.add_argument("--beta", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--budget", type=float, default=6.0,
                    help="seconds allowed per exhaustive point before extrapolating")
    ap.add_argument("--milp-limit", type=int, default=300)
    ap.add_argument("--no-milp", action="store_true")
    ap.add_argument("--segment", type=int, default=74)
    ap.add_argument("--bandwidth", type=float, default=244.6)
    ap.add_argument("--view_dir", default=str(config.SERVER_VIEWPOINTS_DIR))
    args = ap.parse_args()
    (mode_scaling if args.mode == "scaling" else mode_real)(args)


if __name__ == "__main__":
    main()
