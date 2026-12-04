"""Client request / bandwidth simulation and request-record helpers.

Split out of the original util.py; vstream.util re-exports everything.
"""
import bisect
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
from typing import List, Literal, Optional, Dict, Tuple, Any, Sequence, Set
import math


def simulate_requests(
    m: int,
    condition: Literal["bad", "normal", "good"] = "normal",
    *,
    total: float = 100.0,
    K: Optional[int] = None,
    floor_frac: float = 0.02,
    strength: float = 0.8,
    noise: float = 0.15,
    seed: Optional[int] = None,
) -> List[float]:
    """
    Simulate per-representation request weights r[i] for an OT interval.

    Args:
      m: number of reps (sorted by increasing bitrate)
      condition: "bad" (skew low), "normal" (mid), "good" (skew high)
      total: scale so sum(r)=total (treat as weighted demand, can be float)
      K: optional truncation band size:
         - bad: keep only lowest K rungs
         - good: keep only highest K rungs
         - normal: keep only a middle band of size K
         If None, uses full support with a small floor.
      floor_frac: mix in uniform floor to avoid vanishing tails (0..1)
      strength: how strong the skew is (bigger -> stronger bias)
      noise: multiplicative log-normal noise level (0 -> deterministic)
      seed: set for reproducibility

    Returns:
      r: list of length m, nonnegative floats, sum == total
    """
    if seed is not None:
        random.seed(seed)

    if m <= 0:
        return []

    # ---- base shape weights (unnormalized) ----
    w = [0.0] * m

    if condition == "bad":
        # decay toward higher rungs
        alpha = max(1e-6, float(strength))  # ~0.4-1.2 good range
        for i in range(m):
            w[i] = math.exp(-alpha * i)

        if K is not None:
            K = max(1, min(K, m))
            for i in range(K, m):
                w[i] = 0.0

    elif condition == "good":
        # grow toward higher rungs
        alpha = max(1e-6, float(strength))
        for i in range(m):
            w[i] = math.exp(alpha * i)

        if K is not None:
            K = max(1, min(K, m))
            for i in range(0, m - K):
                w[i] = 0.0

    elif condition == "normal":
        # bell curve around middle
        mu = 0.5 * (m - 1)
        sigma = max(1e-6, 0.25 * m / max(1e-6, strength))  # larger strength -> narrower peak
        for i in range(m):
            w[i] = math.exp(-0.5 * ((i - mu) / sigma) ** 2)

        if K is not None:
            K = max(1, min(K, m))
            start = int(round(mu - 0.5 * (K - 1)))
            start = max(0, min(start, m - K))
            end = start + K
            for i in range(0, start):
                w[i] = 0.0
            for i in range(end, m):
                w[i] = 0.0

    else:
        raise ValueError(f"Unknown condition: {condition}")

    # ---- add multiplicative noise (keeps positivity) ----
    # log-normal noise: multiply by exp(N(0, noise))
    if noise > 0:
        for i in range(m):
            if w[i] > 0:
                w[i] *= math.exp(random.gauss(0.0, float(noise)))

    # ---- mix uniform floor to avoid degenerate tails ----
    floor_frac = float(floor_frac)
    floor_frac = max(0.0, min(1.0, floor_frac))
    if floor_frac > 0:
        u = 1.0
        w = [(1.0 - floor_frac) * wi + floor_frac * u for wi in w]

    # ---- normalize to sum = total ----
    s = sum(w)
    if s <= 0:
        return [total / m] * m
    return [total * wi / s for wi in w]

def _waterfill_shares(
    floors: Dict[str, float],
    caps: Dict[str, float],
    w_bar: Dict[str, float],
    bandwidth_mbps: float,
    gamma: float = 1.0,
) -> Dict[str, float]:
    """Split `bandwidth_mbps` across objects: floor first, then surplus by weight.

    Every object is seated at its own cheapest rep, then the SURPLUS above the
    scene floor is distributed in proportion to w_o^gamma. Any object whose share
    exceeds its cap is pinned there and its overflow redistributed to the rest,
    repeated until nothing overflows (at most len(floors) passes).

    Returns shares with `floors[o] <= share[o] <= max(floors[o], caps[o])` and
    `sum(share) == min(bandwidth, sum(caps))` whenever bandwidth exceeds the
    scene floor.

    Why floor-plus-surplus rather than `w_o * bandwidth`: with a 14x spread in
    weights, a plain proportional split puts most objects BELOW their own
    cheapest rep (measured: 5 of 8 objects at 128 Mbps), so their demand is a
    point mass at the floor and carries no bandwidth signal at all. It also
    mirrors what the client's ABR actually does — admit every object at its
    cheapest rep, then spend what is left by weighted value
    (ClientCore/abr.js selectObjectsToDownload / solveMCKP_DP).

    Why water-filling is required rather than a nicety: an object's usable share
    is bounded by its catalog. Without redistribution a high-weight object's
    share runs far past its own top rep (thomas_sub: 50.4 Mbps against a 26.3
    Mbps maximum at 244 Mbps), its entire demand band lands above that rep,
    the demand support collapses to a single point, and the tie-break rather
    than the objective decides that object's ladder.

    Pure dict-in/dict-out on purpose: it sees only the rate axis and the weights,
    never a quality value, so the demand model cannot re-derive the solver's own
    preferences.
    """
    objs = list(floors.keys())
    if not objs:
        return {}
    bw = float(bandwidth_mbps)
    g = max(0.0, float(gamma))
    eff_cap = {o: max(float(caps.get(o, floors[o])), float(floors[o])) for o in objs}

    share = {o: float(floors[o]) for o in objs}
    active = {o for o in objs if eff_cap[o] > share[o]}

    for _ in range(len(objs) + 1):
        surplus = bw - sum(share.values())
        if surplus <= 1e-9 or not active:
            break
        tot_w = sum(max(0.0, float(w_bar.get(o, 0.0))) ** g for o in active)
        if tot_w <= 0.0:
            # no usable weights: split what is left evenly among the active set
            tot_w = float(len(active))
            wts = {o: 1.0 for o in active}
        else:
            wts = {o: max(0.0, float(w_bar.get(o, 0.0))) ** g for o in active}
        overflow = []
        for o in active:
            share[o] += surplus * wts[o] / tot_w
            if share[o] > eff_cap[o]:
                overflow.append(o)
        if not overflow:
            break
        for o in overflow:
            share[o] = eff_cap[o]
            active.discard(o)

    return share


def simulate_requests_from_bandwidth(
    manifests: Dict[str, Any],
    w_bar: Dict[str, float],
    bandwidth_mbps: float,
    *,
    n_budgets: int = 48,
    gamma: float = 1.0,
    floor_bandwidth_mbps: Optional[float] = None,
    min_support: int = 12,
    floor_budget_frac: float = 0.8,
    total: float = 100.0,
) -> Dict[str, List[float]]:
    """Synthesize the request distribution for a SINGLE bandwidth-limited client.

    The ARTEMIS-style empirical histogram assumes a population of viewers whose
    counts reveal demand. With one client the reported counts are a single sample
    per object reflecting whatever the previous MENU offered, not what the link
    could carry - a low menu reproduces itself through the requests
    (menu -> selection -> demand -> menu oscillation). So demand has to be
    synthesized rather than measured.

    Each object's demand spans [floor_target_o, b_max_o], log-uniform.

    The UPPER end is always that object's catalogue maximum, deliberately
    independent of bandwidth. The ceiling is controlled downstream, by the
    expected-served-bitrate cap and its multiplier lambda (config.LADDER_C_CAP*),
    and lambda can only push the ceiling DOWN - so the unconstrained solution has
    to be expensive for the cap to control anything. Capping demand at some
    multiple of bandwidth instead left the cap slack and the ceiling unmanaged.

    Bandwidth enters in exactly ONE place: floor_target_o, the per-object share of
    `floor_bandwidth_mbps` from _waterfill_shares. Pass a trailing minimum of
    recent bandwidth (pipeline.floor_tracking_bandwidth) so the published floor
    rises only once bandwidth has held up but falls immediately: a stale-high
    ceiling is inert because the client never requests above its budget, whereas a
    stale-high floor strands it with an unaffordable menu.

    Two guards bound the floor target, both load-bearing (see config):
      * `floor_budget_frac`: sum_o floor_target_o <= frac * floor bandwidth, so the
        cheapest published scene keeps slack against the client's budget.
      * `min_support`: floor_target_o may not exceed the min_support-th rep from
        the top of that object's front, so candidates always remain above it.
        Without this the target water-fills to b_max and demand collapses to a
        single point (measured support of 1), at which point the objective is flat
        and the tie-break rather than the optimiser picks the ladder.

    Uses ONLY the rate axis and bandwidth - never a quality value - so the demand
    model cannot re-derive the solver's own preferences. Enforced by
    tests/test_demand_model.py::test_does_not_use_quality_values.

    `total` is the per-object request mass (matching simulate_requests_mixture).

    Returns counts vectors aligned with manifests[o].reps (same contract as
    project_bitrate_samples_floor / build_stats_r_from_record).
    """
    objs = list(manifests.keys())
    BW = max(1e-6, float(bandwidth_mbps))
    BW_floor = min(BW, max(1e-6, float(floor_bandwidth_mbps))) if floor_bandwidth_mbps else BW
    n_budgets = max(2, int(n_budgets))
    need = max(1, int(min_support))

    order_by_o: Dict[str, List[int]] = {}
    b_by_o: Dict[str, List[float]] = {}
    floors: Dict[str, float] = {}
    caps: Dict[str, float] = {}
    for o in objs:
        reps = manifests[o].reps
        if not reps:
            continue
        order = sorted(range(len(reps)), key=lambda i: (float(reps[i].bitrate_mbps),
                                                       -float(reps[i].quality)))
        order_by_o[o] = order
        b = [float(reps[i].bitrate_mbps) for i in order]
        b_by_o[o] = b
        floors[o] = b[0]
        # density guard: keep at least `need` candidates above the floor target
        caps[o] = b[max(0, len(b) - need)]

    # scene guard: the cheapest published scene must leave the client slack
    budget = max(sum(floors.values()), float(floor_budget_frac) * BW_floor)
    share = _waterfill_shares(floors, caps, w_bar, budget, gamma)

    counts: Dict[str, List[float]] = {}
    for o in objs:
        reps = manifests[o].reps
        m = len(reps)
        if m == 0:
            counts[o] = []
            continue
        order, b = order_by_o[o], b_by_o[o]
        lo = min(max(b[0], share.get(o, b[0])), caps[o])
        acc = [0.0] * m
        if b[-1] > lo:
            targets = np.exp(np.linspace(math.log(lo), math.log(b[-1]), n_budgets))
        else:
            targets = [lo]
        for tgt in targets:
            k = bisect.bisect_right(b, float(tgt)) - 1
            acc[order[max(0, k)]] += 1.0
        s = sum(acc)
        counts[o] = [total * v / s for v in acc] if s > 0 else [total / m] * m

    return counts


def simulate_requests_mixture(m, total=100.0, seed=0):
    import random, math
    random.seed(seed)

    parts = [
        ("bad",    0.25, dict(strength=2, floor_frac=0.08, noise=0.25)),
        ("normal", 0.5, dict(strength=0.8, floor_frac=0.05, noise=0.20)),
        ("good",   0.25, dict(strength=1.0, floor_frac=0.08, noise=0.25)),
    ]

    r = [0.0]*m
    for k,(cond,wgt,kw) in enumerate(parts):
        rk = simulate_requests(m, condition=cond, total=total*wgt, seed=seed+17*k, K=10, **kw)
        for i in range(m):
            r[i] += rk[i]
    # sums to total
    return r

def simulate_bandwidth_trace(
    T_LIST: List[int],
    condition: str = "good",
    seed: int = 0,
) -> List[float]:
    """
    Simple bandwidth trace in Mbps. Tune ranges to match your emulation.
    """
    rng = np.random.default_rng(seed)

    if condition == "good":
        lo, hi = 60.0, 120.0
        noise = 6.0
    elif condition == "mid":
        lo, hi = 20.0, 60.0
        noise = 5.0
    else:  # "bad"
        lo, hi = 4.0, 20.0
        noise = 3.0

    base = rng.uniform(lo, hi, size=len(T_LIST)).astype(np.float32)
    jitter = rng.normal(0.0, noise, size=len(T_LIST)).astype(np.float32)

    bw = np.clip(base + jitter, 0.5, None)
    return bw.tolist()

_REP_RE_A = re.compile(r"^r_res(\d+)_crf(\d+)_qp(\d+)$")

_REP_RE_B = re.compile(r"^r(\d+)_c(\d+)_q(\d+)$")

def rep_signature(rep_id: str) -> Optional[Tuple[int, int, int]]:
    """
    Convert either:
      - client id: r_res240_crf36_qp8
      - solver id: r240_c36_q8
    into a canonical tuple: (res, crf, qp)
    """
    rep_id = rep_id.strip()
    m = _REP_RE_A.match(rep_id)
    if m:
        res = int(m.group(1))
        crf = int(m.group(2))
        qp  = int(m.group(3))
        #print(res, crf, qp)
        return (res, crf, qp)

    m = _REP_RE_B.match(rep_id)
    if m:
        res = int(m.group(1))
        crf = int(m.group(2))
        qp  = int(m.group(3))
        print(res, crf, qp)
        #return (res, crf, qp)
    return None

def load_request_record_for_seg(requests_path: Path, seg_id: int) -> Optional[Dict[str, Any]]:
    """Return the freshest usable request record for `seg_id`.

    Exact segmentId match preferred; otherwise the latest record with
    0 <= segmentId <= seg_id (reports can be sparser than ladder updates).
    Records without a segmentId are ignored.
    """
    if not requests_path.exists():
        raise FileNotFoundError(f"requests_path not found: {requests_path}")

    txt = requests_path.read_text().strip()
    if not txt:
        return None

    records: List[Dict[str, Any]] = []

    # Try normal JSON first (single dict or list), fall back to JSONL
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            records = [obj]
        elif isinstance(obj, list):
            records = [r for r in obj if isinstance(r, dict)]
    except Exception:
        for line in txt.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                if isinstance(r, dict):
                    records.append(r)
            except Exception:
                continue

    best: Optional[Dict[str, Any]] = None
    best_sid = -1
    for r in records:
        try:
            sid = int(r.get("segmentId", -1))
        except (TypeError, ValueError):
            continue
        if sid < 0 or sid > int(seg_id):
            continue
        if sid >= best_sid:  # later record wins on equal segmentId
            best, best_sid = r, sid

    return best

def build_stats_r_from_record(
    record: Dict[str, Any],
    manifests: Dict[str, "ObjectManifest"],
    *,
    normalize: bool = False,
) -> Dict[str, List[float]]:
    """
    record["countsPerObject"][obj][client_rep_id] = count
    -> stats_r[obj] is a list aligned with manifests[obj].reps order
    """
    counts_per_object = record.get("countsPerObject", {}) or {}
    stats_r: Dict[str, List[float]] = {}

    for o, man in manifests.items():
        m = len(man.reps)
        vec = [0.0] * m

        # Build lookup: canonical signature -> index in man.reps
        sig_to_idx: Dict[Tuple[int, int, float, int], int] = {}
        for i, rep in enumerate(man.reps):
            sig = rep_signature(rep.rep_id)
            if sig is not None:
                sig_to_idx[sig] = i

        # Fill counts from client
        obj_counts: Dict[str, Any] = counts_per_object.get(o, {}) or {}
        for client_rid, cnt in obj_counts.items():
            sig = rep_signature(str(client_rid))
            if sig is None:
                continue
            idx = sig_to_idx.get(sig, None)
            if idx is None:
                # not in current Pareto front / not kept -> ignore
                continue
            vec[idx] += float(cnt)

        if normalize:
            s = sum(vec)
            if s > 0:
                vec = [v / s for v in vec]

        stats_r[o] = vec

    return stats_r

def build_sig_to_bitrate_from_df_pred(df_pred) -> dict:
    """
    df_pred has columns: resolution, crf, qp, bitrate_mbps
    returns: (res, crf, qp) -> bitrate_mbps
    """
    sig2b = {}
    for _, row in df_pred.iterrows():
        sig = (int(row["resolution"]), int(row["crf"]), int(row["qp"]))
        sig2b[sig] = float(row["bitrate_mbps"])
    return sig2b

def client_rid_to_bitrate(client_rid: str, sig2b: dict) -> float | None:
    sig = rep_signature(client_rid)   # from my earlier code: returns (res,crf,qp)
    if sig is None:
        return None
    return sig2b.get(sig, None)

def expand_counts_to_bitrate_samples(counts: dict, rid_to_bitrate_func) -> list[float]:
    out = []
    for rid, c in (counts or {}).items():
        b = rid_to_bitrate_func(str(rid))
        if b is None:
            continue
        out.extend([float(b)] * int(c))
    return out

def project_bitrate_samples_floor(requested_bitrates: list[float], reps: list) -> list[float]:
    """
    reps: list of Rep (current candidates), uses rep.bitrate_mbps
    returns r list aligned with reps order (same length)
    """
    m = len(reps)
    if m == 0:
        return []

    cand_b = [float(r.bitrate_mbps) for r in reps]

    # sort by bitrate but return aligned to original indices
    order = sorted(range(m), key=lambda i: cand_b[i])
    b_sorted = [cand_b[i] for i in order]

    counts_sorted = [0.0] * m
    for br in requested_bitrates:
        br = float(br)
        k = bisect.bisect_right(b_sorted, br) - 1
        if k < 0:
            k = 0
        counts_sorted[k] += 1.0

    # map back
    r = [0.0] * m
    for k_sorted, rep_idx in enumerate(order):
        r[rep_idx] = counts_sorted[k_sorted]
    return r

def make_bitrate_bins(reps, K_bins: int):
    b = np.array([float(r.bitrate_mbps) for r in reps], dtype=np.float64)
    bmin, bmax = float(b.min()), float(b.max())
    if bmax <= bmin + 1e-9:
        # all same bitrate -> single bin containing all
        return [list(range(len(reps)))] + [[] for _ in range(K_bins - 1)]

    edges = np.linspace(bmin, bmax, K_bins + 1)
    bins = [[] for _ in range(K_bins)]
    for i, bi in enumerate(b):
        k = int(np.searchsorted(edges, bi, side="right") - 1)
        k = max(0, min(K_bins - 1, k))
        bins[k].append(i)
    return bins
