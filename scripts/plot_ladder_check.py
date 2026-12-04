#!/usr/bin/env python3
"""Sanity-check the ladder algorithm against a finished run.

Three checks, one figure:
  A. Bandwidth tracking (time series): the menu's bitrate range
     (floor..ceiling) should follow the client's bandwidth estimate up and
     down, the ceiling sitting at/above it; the client's chosen totalBitrate
     should ride just under.
  B. Weight allocation (scatter): each object's share of the menu ceiling vs
     its viewpoint weight, pooled over segments. Points hugging the diagonal
     = high-weight objects get proportionally richer ladders.
  C. Bandwidth response (scatter): menu ceiling vs the bandwidth estimate the
     solver saw. Points on/above the diagonal that move with x = the ladder
     scales with the link.

Also prints a per-segment log (--log) with per-object rung ranges sorted by
weight so you can eyeball individual updates.

Usage:
  python scripts/plot_ladder_check.py                  # figure -> results/ladder_check.png
  python scripts/plot_ladder_check.py --log            # per-segment text log too
  python scripts/plot_ladder_check.py --trace system/Client/traces/lte.csv
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent

# palette (validated): categorical slots + text/surface tokens
BLUE = "#2a78d6"    # menu ceiling/range
AQUA = "#1baf7a"    # bandwidth estimate
VIOLET = "#4a3aa7"  # client selection
GRAY = "#9b9a94"    # context (trace ground truth)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e8e7e3"


def load_run(files_root: Path, selections_dir: Path):
    rows = []
    for menu_path in sorted(files_root.glob("t_*/menu.json"), key=lambda p: int(p.parent.name[2:])):
        t = int(menu_path.parent.name[2:])
        menu = json.loads(menu_path.read_text())
        sel_path = selections_dir / f"selection_{t:04d}.json"
        sel = json.loads(sel_path.read_text()) if sel_path.exists() else None

        objs = {}
        for o, e in menu.get("objects", {}).items():
            brs = sorted(r["predicted"]["bitrate_mbps"] for r in e["representations"])
            objs[o] = {
                "min": brs[0],
                "max": brs[-1],
                "n": len(brs),
                "weight": float(e.get("weight", 0.0)),
            }
        row = {
            "t": t,
            "objs": objs,
            "floor": sum(v["min"] for v in objs.values()),
            "ceiling": sum(v["max"] for v in objs.values()),
            "est_bw": None,
            "budget": None,
            "total_bitrate": None,
            "playback": None,
            "frozen": [],
        }
        if sel:
            row["est_bw"] = sel.get("estimatedBandwidth")
            row["budget"] = sel.get("bitrateBudget")
            row["total_bitrate"] = sel.get("totalBitrate")
            row["playback"] = sel.get("playbackTime")
            row["frozen"] = sel.get("frozenObjects") or []
        rows.append(row)
    return rows


def load_trace(path: Path):
    out = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            if r.get("time") and r.get("bandwidth"):
                out[int(r["time"])] = float(r["bandwidth"])
    return out


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files-root", default=str(REPO / "files"))
    ap.add_argument("--selections", default=str(REPO / "system/Server/server_selections"))
    ap.add_argument("--trace", default=str(REPO / "system/Client/traces/lte.csv"))
    ap.add_argument("--out", default=str(REPO / "results/ladder_check.png"))
    ap.add_argument("--log", action="store_true", help="print per-segment per-object rung log")
    ap.add_argument("--min-est", type=float, default=20.0,
                    help="ignore segments whose bandwidth estimate is below this when "
                         "scoring; the client reports a hardcoded default before it has "
                         "measured anything, which distorts a mean of ratios")
    args = ap.parse_args()

    rows = load_run(Path(args.files_root), Path(args.selections))
    if not rows:
        raise SystemExit("no files/t_*/menu.json found")
    trace = load_trace(Path(args.trace)) if Path(args.trace).exists() else {}

    if args.log:
        for r in rows:
            frozen = set(r["frozen"])
            parts = []
            for o, v in sorted(r["objs"].items(), key=lambda kv: -kv[1]["weight"]):
                flag = "*FROZEN" if o in frozen else ""
                parts.append(f"{o} w={v['weight']:.2f} [{v['min']:.0f}-{v['max']:.0f}]x{v['n']}{flag}")
            bw = f"{r['est_bw']:.0f}" if r["est_bw"] else "-"
            print(f"t={r['t']:3d} bw={bw:>4} menu=[{r['floor']:.0f}..{r['ceiling']:.0f}]  " + "  ".join(parts))

    T = [r["t"] for r in rows]
    ceiling = np.array([r["ceiling"] for r in rows])
    floor = np.array([r["floor"] for r in rows])
    est = np.array([r["est_bw"] if r["est_bw"] else np.nan for r in rows])
    total = np.array([r["total_bitrate"] if r["total_bitrate"] else np.nan for r in rows])
    tr = np.array([
        trace.get(min(int(r["playback"]), max(trace))) if (trace and r["playback"] is not None) else np.nan
        for r in rows
    ])

    fig = plt.figure(figsize=(13, 9), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.34, wspace=0.24,
                          left=0.06, right=0.97, top=0.93, bottom=0.07)

    # ---- Panel A: time series -------------------------------------------
    axA = fig.add_subplot(gs[0, :])
    style_axes(axA)
    axA.fill_between(T, floor, ceiling, color=BLUE, alpha=0.10, linewidth=0)
    axA.plot(T, ceiling, color=BLUE, linewidth=2, solid_joinstyle="round", label="Menu ceiling (Σ top rungs)")
    axA.plot(T, floor, color=BLUE, linewidth=2, alpha=0.45, solid_joinstyle="round", label="Menu floor (Σ min rungs)")
    if np.isfinite(tr).any():
        axA.plot(T, tr, color=GRAY, linewidth=2, solid_joinstyle="round", label="Trace bandwidth (truth)")
    #axA.plot(T, est, color=AQUA, linewidth=2, solid_joinstyle="round", label="Client bandwidth estimate")
    axA.plot(T, total, color=VIOLET, linewidth=2, solid_joinstyle="round", label="Client chosen Bitrate")

    # direct end-labels (selective; aqua's contrast relief)
    def end_label(y, text, color):
        idx = np.where(np.isfinite(y))[0]
        if len(idx):
            axA.annotate(text, (T[idx[-1]], y[idx[-1]]), xytext=(6, 0), textcoords="offset points",
                         fontsize=9, color=INK2, va="center")
    end_label(ceiling, "ceiling", BLUE)
    #end_label(est, "estimate", AQUA)
    end_label(total, "chosen", VIOLET)
    end_label(tr, "Trace", GRAY)

    # frozen segments as ticks along the bottom
    frozen_t = [r["t"] for r in rows if r["frozen"]]
    xlabel = "segment"
    if frozen_t:
        y0 = axA.get_ylim()[0]
        axA.plot(frozen_t, [y0] * len(frozen_t), linestyle="none", marker="|",
                 markersize=8, color=VIOLET, alpha=0.8)
        xlabel = "segment      ( |  ticks: segments with frozen objects )"

    axA.set_title("A — Ladder range tracks bandwidth over the run", loc="left", fontsize=11.5, color=INK, pad=10)
    axA.set_xlabel(xlabel, fontsize=9.5, color=INK2)
    axA.set_ylabel("Mbps", fontsize=9.5, color=INK2)
    axA.legend(loc="lower right", frameon=False, fontsize=9, ncol=2, labelcolor=INK2)



    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, facecolor=SURFACE)
    print(f"[Saved] {out}")



def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    denom = math.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denom) if denom else float("nan")


if __name__ == "__main__":
    main()
