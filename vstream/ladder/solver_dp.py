"""Fast object-level ladder solver: Lagrangian-relaxed per-object DP.

Drop-in replacement for create_ladder.solve_otl (the ARTEMIS-style CBC MILP).
Same inputs (manifests / IntervalStats / PerObjectParams / SolveParams) and the
same output dict shape, so state, packaging and write_ladder are untouched.

Semantics
---------
Request rung i is served by the *floor* rung f_S(i) = max{j in S : j <= i}
(reps sorted by bitrate ascending). The published floor is itself a decision:
with force_rung0=False the ladder may open above the cheapest rep, and demand
below that floor is charged both a quality-free overspend penalty (mu) and its
real lambda cost. This matches project_bitrate_samples_floor, i.e. what the client
actually experiences; the MILP's L_map mapping window is dropped as a
CBC-sparsification artifact.

Per object o the value of a kept set S is

    V_o(S) = sum_i r_i * ( a'*w_o*(Q_f(i) - Q_i) + s'*(b_i - b_f(i)) )

with a' = alpha/(Q_bound*N), s' = (1-alpha)/(S_bound*N), N total requests —
the MILP objective alpha*q/Qb + (1-alpha)*s/Sb without the MILP's constant
quality offset and q<=0 clamp (both are reporting quirks; evaluate_ladder can
reproduce them via milp_compat=True for apples-to-apples comparison, but they
are OFF by default because they clamp the reported objective to 0 in the normal
operating regime).

Constraints per object: |S| in [min_o, l_o], 0 in S, and the symmetric
difference to the previous kept set <= beta_o. For fixed multipliers the problem
decomposes and each object is solved EXACTLY by a small DP over its Pareto
front; _object_dp_by_k exposes the whole value-vs-|S| curve, which the two
global constraints below consume.

Global (cross-object) constraints, both optional:

  * rung budget  sum_o |S_o| <= rung_budget  — allocated EXACTLY by a small
    knapsack over the per-object curves (_allocate_rung_budget). This is the
    coupling that lets viewpoint-derived object weights shape the ladder: the
    marginal value of one more rung scales with w_o, so importance decides who
    gets manifest granularity. Without any coupling the objects decouple and
    w_o — a positive per-object scale on a per-object argmax — cannot change
    any single object's answer.

  * expected SCENE bitrate  sum_o (1/n_o) sum_i r_i*b_f(i) <= C_cap, with n_o
    the object's request count so the cap is in Mbps and directly comparable to
    the client's bandwidth. Relaxed with a multiplier lambda, bisected when the
    cap binds and warm-started from the previous interval. This is the ladder's
    CEILING control (config.LADDER_C_CAP_FACTOR, a multiple of the client's
    estimate): the demand runs up to each object's catalogue maximum, so the
    unconstrained solution is expensive and lambda trims the top rungs until the
    expected bill fits.

    NOTE the served total must include demand BELOW the published floor, priced
    at the floor rung the client is forced to buy (sub_served in
    _prep_object_arrays). Omitting it made raising the floor look like it shed
    cost, so under a tight cap lambda pushed the floor UP on a bandwidth
    collapse - the opposite of what the trailing-minimum floor tracking is for.

The solver is only as good as stats.r: if the demand has no more distinct
support points than l_o, the ladder can cover every demanded rung exactly, the
objective goes flat and the tie-break picks the published menu. demand_
diagnostics detects that and solve_otl_dp warns.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

NEG = -1e18
# Tiny per-switch tie-break so equal-value solutions prefer the previous
# ladder (stability when the request vector is all zeros).
TIE_EPS = 1e-9
INVALID_D = 1 << 20
# Penalty on demand stranded below the published floor, in quality-units per
# Mbps of forced overspend, before the 1/N normalization. The demand model
# already puts almost no mass below the band's lower end, so this only has to
# deter the tail: at 1.0 an Mbps of stranded demand costs roughly an order of
# magnitude more than a typical quality-loss term, which is the intent.
MU_OVERSHOOT = 1.0


def _prep_object_arrays(man, r_list, prev_set: Set[str]):
    """Sorted candidate arrays + prefix sums + DP cost matrices for one object.

    Returns dict with:
      order:  indices into man.reps sorted by bitrate asc (quality desc ties)
      M0:     (m, m+1) lambda-independent segment value, column m = tail to end
      M1:     (m, m+1) served bitrate mass (unnormalized: sum r_i * b_j)
      D:      (m, m) switch cost of transition j -> j' (add j' + drop prevs in
              the open interval); INVALID_D on/below the diagonal
      prev:   (m,) 0/1 membership of the previous kept set
      P:      (m+1,) prefix sums of prev
    """
    reps = man.reps
    m = len(reps)
    order = sorted(range(m), key=lambda i: (float(reps[i].bitrate_mbps), -float(reps[i].quality)))
    b = np.array([float(reps[i].bitrate_mbps) for i in order])
    Q = np.array([float(reps[i].quality) for i in order])
    r = np.array([float(r_list[i]) for i in order])
    prev = np.array([1 if reps[i].rep_id in prev_set else 0 for i in order], dtype=np.int64)

    SR = np.concatenate(([0.0], np.cumsum(r)))
    SRQ = np.concatenate(([0.0], np.cumsum(r * Q)))
    SRB = np.concatenate(([0.0], np.cumsum(r * b)))
    P = np.concatenate(([0], np.cumsum(prev)))

    # segment [j, j') : requests i in [j, j') are served by rung j
    cnt = SR[None, :] - SR[:, None][:m]      # (m, m+1)
    sQ = SRQ[None, :] - SRQ[:, None][:m]
    sB = SRB[None, :] - SRB[:, None][:m]
    qual = cnt * Q[:, None] - sQ             # sum r_i * (Q_j - Q_i)  (<= 0)
    sav = sB - cnt * b[:, None]              # sum r_i * (b_i - b_j)  (>= 0)
    served = cnt * b[:, None]                # sum r_i * b_j

    # D[j, j'] for j' > j: (1 - prev[j']) + sum prev over open interval (j, j')
    D = (1 - prev)[None, :] + (P[:m][None, :] - P[1 : m + 1][:, None])
    jj, kk = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    D = np.where(kk > jj, D, INVALID_D).astype(np.int64)

    # Cost of opening the ladder at rung j, i.e. of NOT publishing anything
    # cheaper: requests i < j have no rung to be floored onto, so the client must
    # overspend to b_j (or freeze). Charged as the bitrate overshoot
    #     understrand[j] = sum_{i<j} r_i * (b_j - b_i) = b_j*SR[j] - SRB[j]
    # and deliberately given NO quality credit - the qual term above would be
    # POSITIVE for i < j (Q_j >= Q_i) and would reward stranding demand.
    understrand = b * SR[:m] - SRB[:m]         # (m,), >= 0, understrand[0] == 0

    # What the client actually PAYS for that sub-floor demand: it has to buy the
    # floor rung b_j for every request below j. This must be in the served total,
    # or raising the floor looks like it SHEDS cost (the low demand simply drops
    # out of the sum) and the lambda term rewards it — which inverted the floor on
    # a bandwidth collapse, exactly the case the trailing-minimum floor tracking
    # exists to protect against.
    sub_served = b * SR[:m]                    # (m,), sub_served[0] == 0

    # Switch cost of opening at rung j: add j (if new) and drop every previously
    # kept rung strictly below it.
    open_cost = (1 - prev) + P[:m]             # (m,)

    return {
        "order": order,
        "m": m,
        "b": b,
        "Q": Q,
        "r": r,
        "prev": prev,
        "P": P,
        "qual": qual,
        "sav": sav,
        "served": served,
        "D": D,
        "understrand": understrand,
        "sub_served": sub_served,
        "open_cost": open_cost.astype(np.int64),
    }


def _object_dp_by_k(arr, *, w_o: float, a_p: float, s_p: float, lam: float, n_o: float,
                    min_o: int, l_o: int, beta_o: int, mu: float = 0.0,
                    force_rung0: bool = True):
    """Exact DP for one object at fixed lambda, resolved per rung count.

    Same problem as _object_dp but returns the whole value-vs-|S| curve:
        {k: (value, kept_sorted_positions, served_mass)}
    for every feasible k in [min_o, l_o]. The inner DP already carries k as a
    state dimension, so the curve costs one extra backtrack per k and nothing
    else — which is what makes the exact cross-object rung-budget knapsack in
    _allocate_rung_budget cheap.

    With force_rung0=False the ladder may open at ANY rung, not just the cheapest
    one: the published floor becomes a decision, so an object whose demand sits
    well above its cheapest rep can spend that rung on useful granularity
    instead. Opening at rung j costs `mu * understrand[j]` — the bitrate the
    client is forced to overspend on demand below j, which it must either pay or
    freeze on.

    `mu` MUST be > 0 whenever force_rung0 is False. Demand below the floor
    contributes nothing to the objective (see _prep_object_arrays: it gets no
    quality credit, deliberately), and the quality term is <= 0 everywhere, so at
    mu = 0 discarding demand is pure profit and the DP opens as high as
    min_o allows. mu is the only thing tying the floor to real demand.

    Returns {} if no k is feasible.
    """
    if not force_rung0 and mu <= 0.0:
        raise ValueError(
            "a variable floor (force_rung0=False) requires mu > 0: with mu = 0 "
            "stranding demand below the floor is free and the DP opens as high "
            "as min_o permits"
        )
    m = arr["m"]
    P = arr["P"]
    prev = arr["prev"]
    D = arr["D"]

    M_full = a_p * w_o * arr["qual"] + s_p * arr["sav"] - (lam / n_o) * arr["served"]
    M = M_full[:, :m]          # transitions j -> j' (j' < m)
    tail = M_full[:, m]        # closing segment [j, m)

    l_max = min(l_o, m)
    min_k = min(min_o, m)

    dp = np.full((l_max + 1, beta_o + 1, m), NEG)
    par = np.full((l_max + 1, beta_o + 1, m, 2), -1, dtype=np.int32)

    # Opening states: one per admissible first rung.
    # TIE_EPS is charged on EVERY switch (the opening add/drops here, the
    # adds/drops inside transitions below, and the drops above the last kept rung
    # in the finalize step) so the tie-break is exactly
    # -TIE_EPS * |S sym-diff prev|. Charging only some of them made equal-value
    # solutions prefer a SHORTER ladder over the previous one, because trailing
    # drops looked free.
    open_cost = arr["open_cost"]
    understrand = arr["understrand"]
    sub_served = arr["sub_served"]
    j_hi = 1 if force_rung0 else m
    any_open = False
    for j in range(j_hi):
        cj = int(open_cost[j])
        if cj > beta_o:
            continue
        # a ladder opening at j still needs room for min_k rungs at or above it
        if m - j < min_k:
            continue
        # the lambda term must see the sub-floor cost too, otherwise raising the
        # floor appears to reduce served bitrate
        v = (-mu * float(understrand[j])
             - (lam / n_o) * float(sub_served[j])
             - TIE_EPS * cj)
        if v > dp[1, cj, j]:
            dp[1, cj, j] = v
            any_open = True
    if not any_open:
        return {}

    d_vals = [int(d) for d in np.unique(D) if 0 <= d <= beta_o]
    masks = {d: np.where(D == d, M - TIE_EPS * d, NEG) for d in d_vals}

    for k in range(1, l_max):
        for c in range(beta_o + 1):
            row = dp[k, c]
            if row.max() <= NEG / 2:
                continue
            for d, Md in masks.items():
                cn = c + d
                if cn > beta_o:
                    continue
                cand = row[:, None] + Md                      # (m, m)
                best_j = np.argmax(cand, axis=0)
                best_v = cand[best_j, np.arange(m)]
                # require a REACHABLE predecessor: a finite row entry plus a NEG
                # (invalid) transition still lands above NEG, so without this
                # guard unreachable states get written with parent pointers.
                improve = (best_v > dp[k + 1, cn]) & (best_v > NEG / 2)
                if improve.any():
                    dp[k + 1, cn, improve] = best_v[improve]
                    par[k + 1, cn, improve, 0] = c
                    par[k + 1, cn, improve, 1] = best_j[improve]

    # finalize: add tail segment and count drops of prev rungs above the last kept
    drops_above = int(P[m]) - P[1 : m + 1]                    # (m,) per last-kept j

    def _backtrack(k0: int, c0_: int, j0: int) -> List[int]:
        kept: List[int] = []
        k, c, j = k0, c0_, j0
        while j >= 0:
            kept.append(j)
            c_prev, j_prev = int(par[k, c, j, 0]), int(par[k, c, j, 1])
            k, c, j = k - 1, c_prev, j_prev
        kept.reverse()
        return kept

    curve: Dict[int, Tuple[float, List[int], float]] = {}
    for k in range(min_k, l_max + 1):
        best_k = (NEG, -1, -1)
        for c in range(beta_o + 1):
            row = dp[k, c]
            ok = (row > NEG / 2) & (c + drops_above <= beta_o)
            if not ok.any():
                continue
            vals = np.where(ok, row + tail - TIE_EPS * drops_above, NEG)
            j = int(np.argmax(vals))
            if vals[j] > best_k[0]:
                best_k = (float(vals[j]), c, j)
        if best_k[1] < 0:
            continue
        v, c, j = best_k
        kept = _backtrack(k, c, j)
        served = float(sub_served[kept[0]])   # demand below the published floor
        for a, bnd in zip(kept, kept[1:] + [m]):
            served += float(arr["served"][a, bnd])
        curve[k] = (v, kept, served)

    return curve


def _object_dp(arr, **kw):
    """Best (value, kept_sorted_positions, served_mass) over all rung counts, or
    None if infeasible. Thin collapse of _object_dp_by_k."""
    curve = _object_dp_by_k(arr, **kw)
    if not curve:
        return None
    k_best = max(curve, key=lambda k: curve[k][0])
    return curve[k_best]


def _allocate_rung_budget(curves: Dict[str, Dict[int, Tuple[float, List[int], float]]],
                          L_total: int) -> Optional[Dict[str, int]]:
    """Exact knapsack over per-object value-vs-rung-count curves.

    Chooses k_o for each object to maximize sum_o value_o(k_o) subject to
    sum_o k_o <= L_total. Returns {object: k} or None if even every object's
    smallest feasible ladder does not fit.

    This is the coupling constraint that replaced C_cap. It is what makes the
    viewpoint-derived object weights matter again: with the cap gone and lambda
    at 0 the objects decouple, and w_o is then a positive per-object scale on a
    per-object argmax, so it cannot change any single object's answer. It CAN
    change how a shared budget is divided — the marginal value of one more rung
    is proportional to w_o, so importance decides who gets granularity.

    Exact rather than greedy because value_o(k) need not be concave: the
    TIE_EPS switch tie-break and (when enabled) the lambda term can both make
    an extra rung locally unattractive. The table is |O| x L_total x l_o, which
    is a few thousand cells for a 7-object scene.
    """
    objs = list(curves.keys())
    if not objs:
        return {}
    if any(not c for c in curves.values()):
        return None
    if sum(min(curves[o]) for o in objs) > L_total:
        return None

    L = int(L_total)
    n = len(objs)
    NEGI = float("-inf")
    dp = [[NEGI] * (L + 1) for _ in range(n + 1)]
    pick = [[-1] * (L + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0

    for idx, o in enumerate(objs):
        for used in range(L + 1):
            base = dp[idx][used]
            if base == NEGI:
                continue
            for k, (v, _kept, _served) in curves[o].items():
                nu = used + k
                if nu > L:
                    continue
                cand = base + v
                if cand > dp[idx + 1][nu]:
                    dp[idx + 1][nu] = cand
                    pick[idx + 1][nu] = k

    best_used, best_val = -1, NEGI
    for used in range(L + 1):
        if dp[n][used] > best_val:
            best_val, best_used = dp[n][used], used
    if best_used < 0:
        return None

    alloc: Dict[str, int] = {}
    used = best_used
    for idx in range(n, 0, -1):
        k = pick[idx][used]
        if k < 0:
            return None
        alloc[objs[idx - 1]] = k
        used -= k
    return alloc


def _resolve_rung_budget(absolute: Optional[int], frac: Optional[float], *,
                         min_needed: int, max_useful: int,
                         log=print) -> Optional[int]:
    """Resolve the total-rung budget for THIS interval's object set.

    Two ways to specify it, because they answer different questions:

    absolute — a hard total across all objects, i.e. a server-side encoding /
      storage / MPD cost cap ("I can only afford to publish N representations
      per segment"). Object-count dependent BY DESIGN: add objects and each one
      gets fewer rungs. Use this when the cost is what you are capping.

    frac — a position in [0, 1] within the feasible range
      [sum_o min_o, sum_o l_o]: 0 puts every object at its floor, 1 leaves the
      budget non-binding. This scales automatically with the object count and
      with min_o / l_o, so it keeps its meaning when the scene changes. Use this
      when what you want is allocation PRESSURE — forcing the solver to trade
      rungs between objects so the viewpoint weights actually decide something.

    `absolute` wins if both are given. An absolute value is easy to get wrong
    when the scene size changes (44 is binding at 7 objects, silently
    non-binding at 5, and forces every object to its floor at 12), so both
    out-of-range cases warn loudly rather than degrading quietly.
    """
    if absolute is None and frac is None:
        return None
    if max_useful <= min_needed:
        return None  # no slack to allocate

    if absolute is not None:
        b = int(absolute)
        if frac is not None:
            log(f"[DP] NOTE: both rung_budget={b} and rung_budget_frac={frac} set; "
                f"using the absolute value")
        if b < min_needed:
            log(f"[DP] WARNING: rung_budget={b} is below the sum of min_o ({min_needed}) "
                f"for this object set; raising it to {min_needed}, which pins every "
                f"object at its floor. Consider rung_budget_frac, which scales with "
                f"the object count.")
            return min_needed
        if b >= max_useful:
            log(f"[DP] WARNING: rung_budget={b} >= the maximum useful total "
                f"({max_useful}) for this object set, so it is NOT BINDING and object "
                f"weights cannot shape the ladder. Lower it, or use "
                f"rung_budget_frac, which scales with the object count.")
            return None
        return b

    f = float(frac)
    if not 0.0 <= f <= 1.0:
        log(f"[DP] WARNING: rung_budget_frac={f} outside [0, 1]; clamping")
        f = min(1.0, max(0.0, f))
    b = int(round(min_needed + f * (max_useful - min_needed)))
    if b >= max_useful:
        return None  # frac == 1: deliberately unconstrained
    return max(b, min_needed)


def _solve_all_objects(arrays, stats, obj_params, *, a_p, s_p, lam, beta_relaxed=None,
                       rung_budget: Optional[int] = None, mu: float = 0.0,
                       force_rung0: bool = True):
    """total_served is the expected SCENE bitrate: sum_o served_o / n_o.

    beta_relaxed, if given, is a dict updated in place with {object: beta_used}
    for every object whose switch budget had to be relaxed to stay feasible.
    Callers own it so the relaxation is reported once per solve rather than
    once per lambda iteration.

    rung_budget, if given, caps the TOTAL rungs published across all objects and
    is allocated exactly by _allocate_rung_budget. If None each object
    independently takes its best rung count.

    mu / force_rung0 control the published floor; see _object_dp_by_k.
    """
    curves: Dict[str, Dict[int, Tuple[float, List[int], float]]] = {}
    n_by_o: Dict[str, float] = {}
    for o, arr in arrays.items():
        p = obj_params[o]
        n_o = max(1.0, float(np.sum(arr["r"])))
        n_by_o[o] = n_o
        beta = int(p.beta_o)
        curve: Dict[int, Tuple[float, List[int], float]] = {}
        while not curve:
            curve = _object_dp_by_k(
                arr, w_o=float(stats.w_bar[o]), a_p=a_p, s_p=s_p, lam=lam, n_o=n_o,
                min_o=int(p.min_o), l_o=int(p.l_o), beta_o=beta,
                mu=mu, force_rung0=force_rung0,
            )
            if not curve:
                beta += 2
                if beta > arr["m"] + 2:
                    raise RuntimeError(f"DP infeasible for {o} even with beta={beta}")
                if beta_relaxed is not None:
                    beta_relaxed[o] = beta
        curves[o] = curve

    alloc = None
    if rung_budget is not None:
        alloc = _allocate_rung_budget(curves, int(rung_budget))
    if alloc is None:
        # no budget, or the budget cannot be met: each object takes its own best
        alloc = {o: max(c, key=lambda k: c[k][0]) for o, c in curves.items()}

    total_served = 0.0
    kept_by_o: Dict[str, List[int]] = {}
    value = 0.0
    for o, curve in curves.items():
        v, kept, served = curve[alloc[o]]
        kept_by_o[o] = kept
        value += v
        total_served += served / n_by_o[o]
    return value, kept_by_o, total_served


def evaluate_ladder(manifests, stats, kept_ids_by_o: Dict[str, Set[str]], solve_params,
                    *, milp_compat: bool = False):
    """Floor-mapping scorer for a kept set.

    By default reports the objective the DP actually optimizes. With
    milp_compat=True it reproduces solve_otl's two reporting quirks — the
    constant +sum(w_bar) offset in the quality constraint and the q<=0 / s>=0
    clamps — so both solvers' kept sets can be scored on identical terms.

    The quirks are OFF by default because they make the reported objective
    useless in the normal operating regime: w_bar is normalized, so the offset
    is exactly 1.0, and any total weighted quality loss below 1.0 is clamped to
    zero. With the bandwidth-synthesized demand (N ~ tens of requests) that is
    always the case and 'objective' comes back identically 0. q_raw/s_raw are
    always the unclamped, unoffset values.
    """
    alpha = float(solve_params.alpha)
    Qb = max(1e-9, float(solve_params.Q_bound))
    Sb = max(1e-9, float(solve_params.S_bound))

    N = sum(sum(stats.r[o]) for o in manifests.keys())
    if N <= 0:
        N = 1.0

    q_sum = 0.0
    s_sum = 0.0
    served_scene = 0.0
    overshoot_sum = 0.0
    understrand_mass = 0.0
    for o, man in manifests.items():
        kept_ids = kept_ids_by_o[o]
        order = sorted(range(len(man.reps)),
                       key=lambda i: (float(man.reps[i].bitrate_mbps), -float(man.reps[i].quality)))
        w_o = float(stats.w_bar[o])
        n_o = max(1.0, sum(float(v) for v in stats.r[o]))
        served_o = 0.0
        # Walk in bitrate order. The published floor is now a decision, so demand
        # BELOW the cheapest kept rep has no rung to be floored onto: the client
        # has to overspend to the floor rung or freeze. Charge that overshoot
        # instead of pretending the object's cheapest rep was on the menu (which
        # is what this used to do while rung 0 was hard-forced, and which
        # understated the cost of a raised floor).
        floor_rep = next((man.reps[i] for i in order if man.reps[i].rep_id in kept_ids), None)
        if floor_rep is None:                     # nothing kept: degenerate, fall back
            floor_rep = man.reps[order[0]]
        last_kept = None
        for i in order:
            rep = man.reps[i]
            if rep.rep_id in kept_ids:
                last_kept = rep
            ri = float(stats.r[o][i])
            if ri == 0:
                continue
            if last_kept is None:
                # sub-floor demand: served by the floor rung, at a higher price.
                # No quality credit - it is not an improvement the client asked
                # for, and crediting it would reward stranding demand.
                overshoot_sum += ri * (float(floor_rep.bitrate_mbps) - float(rep.bitrate_mbps))
                understrand_mass += ri
                served_o += ri * float(floor_rep.bitrate_mbps)
                continue
            q_sum += w_o * ri * (float(last_kept.quality) - float(rep.quality))
            s_sum += ri * (float(rep.bitrate_mbps) - float(last_kept.bitrate_mbps))
            served_o += ri * float(last_kept.bitrate_mbps)
        served_scene += served_o / n_o

    q_raw = q_sum / N
    s_raw = s_sum / N
    if milp_compat:
        # MILP quirk: constant offset sum(w_bar) (== 1.0 for normalized
        # weights) in the quality constraint, then clamp.
        q = min(0.0, (q_sum + sum(float(stats.w_bar[o]) for o in manifests.keys())) / N)
        s = max(0.0, s_raw)
    else:
        q, s = q_raw, s_raw
    return {
        "objective": alpha * q / Qb + (1.0 - alpha) * s / Sb,
        "q": q,
        "s": s,
        "q_raw": q_raw,
        "s_raw": s_raw,
        "milp_compat": milp_compat,
        # expected SCENE bitrate (sum of per-object expected served Mbps) —
        # directly comparable to C_cap / client bandwidth
        "expected_served_bitrate": served_scene,
        # demand that fell BELOW the published floor: the client must overspend
        # to reach the cheapest published rep, or freeze. Mbps-weighted overshoot
        # and the request mass affected, both per request.
        "overshoot": overshoot_sum / N,
        "understrand_frac": understrand_mass / N,
    }


def demand_diagnostics(manifests, stats, obj_params) -> Dict[str, Any]:
    """Detect the regime in which the ladder problem has no content.

    The DP picks |S_o| <= l_o rungs to minimize the quality loss requests incur
    from being floored down to the nearest kept rung. If the demand vector r_o
    has at most l_o distinct nonzero rungs, the ladder can cover every demanded
    rung exactly, the loss is zero for a whole family of ladders, and the
    solution is decided entirely by the tie-break rather than the objective.
    That is a demand-model problem, not a solver problem, so surface it loudly.
    """
    per_obj = {}
    degenerate = []
    for o, man in manifests.items():
        support = int(sum(1 for v in stats.r[o] if float(v) > 0))
        l_o = int(obj_params[o].l_o)
        per_obj[o] = {"support": support, "l_o": l_o, "m": len(man.reps)}
        if support <= l_o:
            degenerate.append(o)
    return {"per_object": per_obj, "degenerate_objects": degenerate,
            "degenerate": len(degenerate) > 0}


def solve_otl_dp(
    manifests,
    stats,
    obj_params,
    solve_params,
    *,
    single_ladder: bool = False,
    lambda_init: Optional[float] = None,
    warn_degenerate: bool = True,
    client_budget_mbps: Optional[float] = None,
    variable_floor: bool = True,
    **_ignored,  # accepts and ignores MILP-only knobs (L_map, anchor_indices)
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    O = list(manifests.keys())

    alpha = float(solve_params.alpha)
    Qb = max(1e-9, float(solve_params.Q_bound))
    Sb = max(1e-9, float(solve_params.S_bound))
    N = sum(sum(stats.r[o]) for o in O)
    if N <= 0:
        N = 1.0
    a_p = alpha / (Qb * N)
    s_p = (1.0 - alpha) / (Sb * N)

    diag = demand_diagnostics(manifests, stats, obj_params)
    if warn_degenerate and diag["degenerate"]:
        worst = min(diag["per_object"][o]["support"] for o in diag["degenerate_objects"])
        print(f"[DP] WARNING: demand support <= l_o for {len(diag['degenerate_objects'])}/"
              f"{len(O)} objects (min support={worst}); the ladder can cover every demanded "
              f"rung exactly, so the objective is flat and the tie-break decides the ladder. "
              f"Widen the demand model's support.")

    arrays = {o: _prep_object_arrays(manifests[o], stats.r[o], stats.prev_kept_ids.get(o, set()))
              for o in O}

    # Total-rung budget: resolve and validate once, outside the lambda loop.
    rung_budget = _resolve_rung_budget(
        getattr(solve_params, "rung_budget", None),
        getattr(solve_params, "rung_budget_frac", None),
        min_needed=sum(min(int(obj_params[o].min_o), len(manifests[o].reps)) for o in O),
        max_useful=sum(min(int(obj_params[o].l_o), len(manifests[o].reps)) for o in O),
    )

    # Penalty per Mbps of demand stranded below the published floor. Normalized
    # by N like every other term so it is commensurate with the quality term.
    mu = MU_OVERSHOOT / N

    C_cap = solve_params.C_cap
    lam_used = 0.0
    beta_relaxed: Dict[str, int] = {}
    force0 = not variable_floor
    _, kept_by_o, served = _solve_all_objects(arrays, stats, obj_params, a_p=a_p, s_p=s_p,
                                              lam=0.0, beta_relaxed=beta_relaxed,
                                              rung_budget=rung_budget, mu=mu,
                                              force_rung0=force0)

    # Safety: the published floor must stay within what the client can spend, or
    # it hits its deficit path and freezes objects. lo_f <= 0.9 in the demand
    # model makes this unreachable, which is exactly why it is worth checking.
    floor_forced = False
    if client_budget_mbps is not None:
        published_floor = sum(float(manifests[o].reps[arrays[o]["order"][kept_by_o[o][0]]]
                                    .bitrate_mbps) for o in O)
        catalog_floor = sum(min(float(rep.bitrate_mbps) for rep in manifests[o].reps)
                            for o in O)
        if published_floor > float(client_budget_mbps) + 1e-9 and published_floor > catalog_floor:
            print(f"[DP] WARNING: published floor {published_floor:.1f} Mbps exceeds the "
                  f"client budget {float(client_budget_mbps):.1f}; re-solving with the "
                  f"cheapest rung forced (catalog floor {catalog_floor:.1f})")
            floor_forced = True
            force0 = True
            _, kept_by_o, served = _solve_all_objects(
                arrays, stats, obj_params, a_p=a_p, s_p=s_p, lam=0.0,
                beta_relaxed=beta_relaxed, rung_budget=rung_budget, mu=mu,
                force_rung0=force0)
    n_iters = 1
    cap_infeasible = False

    if C_cap is not None and served > float(C_cap):
        C = float(C_cap)
        LAM_MAX = 1e9
        # feasibility probe: minimum achievable served under floor mapping
        _, kept_min, served_min = _solve_all_objects(
            arrays, stats, obj_params, a_p=a_p, s_p=s_p, lam=LAM_MAX,
            beta_relaxed=beta_relaxed, rung_budget=rung_budget, mu=mu,
            force_rung0=force0)
        n_iters += 1
        if served_min > C:
            # Cap unreachable: fall back to the CHEAPEST achievable ladder, not
            # the lambda=0 one. Keeping lambda=0 here returned the single most
            # expensive solution as the response to "too expensive".
            cap_infeasible = True
            kept_by_o, served, lam_used = kept_min, served_min, LAM_MAX
            print(f"[DP] WARNING: cap infeasible under floor mapping "
                  f"(min served={served_min:.2f} > C_cap={C}); using the min-served ladder")
        else:
            # find lam_hi with served <= C (warm-start from previous interval)
            lam_lo = 0.0
            lam_hi = max(1e-4, float(lambda_init or 0.0))
            for _ in range(30):
                if lam_hi >= LAM_MAX:
                    kept_by_o, served, lam_used = kept_min, served_min, LAM_MAX
                    break
                _, kept_hi, served_hi = _solve_all_objects(
                    arrays, stats, obj_params, a_p=a_p, s_p=s_p, lam=lam_hi,
                    beta_relaxed=beta_relaxed, rung_budget=rung_budget, mu=mu,
                    force_rung0=force0)
                n_iters += 1
                if served_hi <= C:
                    kept_by_o, served, lam_used = kept_hi, served_hi, lam_hi
                    break
                lam_lo = lam_hi
                lam_hi *= 4.0
            # bisect for the smallest feasible lambda
            for _ in range(10):
                if lam_hi - lam_lo <= max(1e-6, 0.01 * lam_hi):
                    break
                mid = 0.5 * (lam_lo + lam_hi)
                _, kept_mid, served_mid = _solve_all_objects(
                    arrays, stats, obj_params, a_p=a_p, s_p=s_p, lam=mid,
                    beta_relaxed=beta_relaxed, rung_budget=rung_budget, mu=mu,
                    force_rung0=force0)
                n_iters += 1
                if served_mid <= C:
                    kept_by_o, served, lam_used = kept_mid, served_mid, mid
                    lam_hi = mid
                else:
                    lam_lo = mid

    # ---- assemble output (same shape as solve_otl) ----
    kept_ids_by_o: Dict[str, Set[str]] = {}
    for o in O:
        arr = arrays[o]
        kept_ids_by_o[o] = {manifests[o].reps[arr["order"][p]].rep_id for p in kept_by_o[o]}

    # switch diagnostics (mirrors the MILP's log format)
    '''
    print("\n--- Switch diagnostics ---")
    total_switches = 0
    for o in O:
        prev_set = stats.prev_kept_ids.get(o, set())
        switched = sorted(kept_ids_by_o[o] ^ prev_set)
        total_switches += len(switched)
        print(f"      switched_ids={switched}")
    print(f"\nTOTAL switches across objects = {total_switches}")
    '''

    x_sol: Dict[str, List[int]] = {}
    chosen: Dict[str, List[Any]] = {}
    chosen_ids: Dict[str, Set[str]] = {}

    if single_ladder:
        # mirror solve_otl: all objects share the reference object's rep_id ladder
        ref_o = O[0]
        ref_arr = arrays[ref_o]
        ref_ids = [manifests[ref_o].reps[ref_arr["order"][p]].rep_id for p in kept_by_o[ref_o]]
        for o in O:
            reps = manifests[o].reps
            id2idx = {rep.rep_id: i for i, rep in enumerate(reps)}
            kept_idx = [id2idx[rid] for rid in ref_ids if rid in id2idx]
            # The reference object's rep_ids are not all present in every other
            # object's Pareto front, so the intersection can drop below min_o
            # and can omit the object's cheapest rep - which would publish a
            # menu with no floor rung and make evaluate_ladder score the object
            # as if a rep it never offered were available. Repair both here, in
            # bitrate order, using that object's own candidates.
            by_bitrate = sorted(range(len(reps)), key=lambda i: (
                float(reps[i].bitrate_mbps), -float(reps[i].quality)))
            kept_set = set(kept_idx)
            if by_bitrate[0] not in kept_set:
                kept_set.add(by_bitrate[0])
            min_needed = min(int(obj_params[o].min_o), len(reps))
            for i in by_bitrate:
                if len(kept_set) >= min_needed:
                    break
                kept_set.add(i)
            kept_idx = [i for i in by_bitrate if i in kept_set]
            xs = [0] * len(reps)
            for i in kept_idx:
                xs[i] = 1
            x_sol[o] = xs
            chosen[o] = [reps[i] for i in kept_idx]
            chosen_ids[o] = {reps[i].rep_id for i in kept_idx}
    else:
        for o in O:
            reps = manifests[o].reps
            kept_ids = kept_ids_by_o[o]
            xs = [1 if rep.rep_id in kept_ids else 0 for rep in reps]
            kept_idx = [i for i, v in enumerate(xs) if v == 1]
            x_sol[o] = xs
            chosen[o] = [reps[i] for i in kept_idx]
            chosen_ids[o] = kept_ids

    scored = evaluate_ladder(manifests, stats, chosen_ids, solve_params)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if beta_relaxed:
        print(f"[DP] switch budget relaxed to stay feasible: "
              f"{ {o: b for o, b in sorted(beta_relaxed.items())} }")
    print(f"[DP] solved in {elapsed_ms:.1f} ms ({n_iters} lambda iteration(s), "
          f"lambda={lam_used:.4g}, served={scored['expected_served_bitrate']:.2f} Mbps)")

    return {
        "status": "DP_Optimal",
        "objective": scored["objective"],
        "q": scored["q"],
        "s": scored["s"],
        "q_raw": scored["q_raw"],
        "s_raw": scored["s_raw"],
        "demand": diag,
        "expected_served_bitrate": scored["expected_served_bitrate"],
        "x": x_sol,
        "chosen_reps": chosen,
        "chosen_ids": chosen_ids,
        "lambda_cap": lam_used,
        "cap_infeasible": cap_infeasible,
        "floor_forced": floor_forced,
        "overshoot": scored["overshoot"],
        "understrand_frac": scored["understrand_frac"],
        "beta_relaxed": dict(beta_relaxed),
        "solve_ms": elapsed_ms,
    }
