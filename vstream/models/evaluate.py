"""Standalone evaluation for the quality/bitrate predictors.

Every dataset is used for training. The ladder serves exactly these objects, so
the question is not "does this transfer to unseen content" but "does it predict
a rep it was not shown for content it knows". Held-out *viewpoints* answer that:
a whole camera pose is removed from the fit and predicted back, which is the
real deployment case (the headset moves, the object catalogue does not).

Predictions are out-of-fold across a K-fold sweep, so every row gets a
prediction from a model that never saw it, and the reported metrics and figures
cover the entire dataset rather than one holdout slice.

Reports:
  1. Out-of-fold accuracy, overall and per dataset.
  2. Monotonicity of the predicted R-D surface -- the DP solver picks from this
     surface, so a backwards pair is a rung it can select.
  3. Pareto-front fidelity: quality gap at matched bitrate.
  4. Inference cost per megamanifest-sized predict.

Figures:
  rd_scatter.png     measured vs predicted quality-bitrate points, per object
  pred_vs_actual.png out-of-fold predicted against measured, both targets

Usage:
    python -m vstream.models.evaluate \\
        --quality_csv .../quality_all.csv --bitrate_csv .../bitrate_all.csv \\
        --out_dir .../eval
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from vstream.models.train import MONOTONE_DIRECTION  # noqa: E402

QUALITY_TARGET = "quality"
BITRATE_TARGET = "bitrate_mbps"


def feature_cols(df: pd.DataFrame, target: str) -> list[str]:
    # Guard: tex_bitrate_mbps matches this prefix and is part of the target.
    tex = sorted(c for c in df.columns if c.startswith("tex_") and not c.endswith("_mbps"))
    knobs = [c for c in ("resolution", "crf", "qp") if c in df.columns]
    geom = [c for c in ("gcs",) if c in df.columns]
    view = [c for c in ("mean_dist", "portion") if c in df.columns]
    # Bitrate is a property of the encode, not of where the camera is standing.
    return (view if target == QUALITY_TARGET else []) + knobs + geom + tex


def make_model(cols: list[str], seed: int, monotone: bool, n_estimators: int,
               max_depth: int, num_leaves: int):
    import lightgbm as lgb
    kw = dict(n_estimators=n_estimators, learning_rate=0.05, num_leaves=num_leaves,
              max_depth=max_depth, subsample=0.9, colsample_bytree=0.9,
              random_state=seed, n_jobs=-1, verbose=-1)
    if monotone:
        cons = [MONOTONE_DIRECTION.get(c, 0) for c in cols]
        if any(cons):
            kw["monotone_constraints"] = cons
    return lgb.LGBMRegressor(**kw)


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, float); p = np.asarray(p, float)
    err = p - y
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "p90_ae": float(np.percentile(np.abs(err), 90)),
        "max_ae": float(np.max(np.abs(err))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "bias": float(np.mean(err)),
    }


def fold_labels(df: pd.DataFrame, args) -> np.ndarray:
    """What gets held out together.

    Quality rows sharing a viewpoint also share mean_dist/portion, so splitting
    them apart would leak the viewpoint across the fold boundary. Group by
    (dataset, view); bitrate has no viewpoint, so group by rep instead.
    """
    if args.split == "dataset":
        return df["dataset"].astype(str).to_numpy()
    if "view_id" in df.columns:
        return (df["dataset"].astype(str) + "::" + df["view_id"].astype(str)).to_numpy()
    return (df["dataset"].astype(str) + "::"
            + df[["resolution", "crf", "qp"]].astype(str).agg("_".join, axis=1)).to_numpy()


def out_of_fold(df, target, log_target, args) -> np.ndarray:
    """Prediction for every row, each from a model that never saw that row."""
    from sklearn.model_selection import GroupKFold
    cols = feature_cols(df, target)
    groups = fold_labels(df, args)
    n_splits = min(args.folds, len(np.unique(groups)))
    oof = np.full(len(df), np.nan)
    gkf = GroupKFold(n_splits=n_splits)
    X = df[cols]
    y = np.log1p(df[target]) if log_target else df[target]
    for tr_i, te_i in gkf.split(X, y, groups=groups):
        m = make_model(cols, args.seed, not args.no_monotone,
                       args.n_estimators, args.max_depth, args.num_leaves)
        m.fit(X.iloc[tr_i], y.iloc[tr_i])
        p = m.predict(X.iloc[te_i])
        if log_target:
            p = np.clip(np.expm1(p), 0.0, None)
        oof[te_i] = p
    return oof


def per_dataset_metrics(df, target, oof) -> pd.DataFrame:
    rows = []
    for ds in sorted(df["dataset"].unique()):
        m = df.dataset == ds
        rows.append({"dataset": ds, "n": int(m.sum()),
                     **metrics(df.loc[m, target], oof[m.to_numpy()])})
    return pd.DataFrame(rows)


def fit_full(df, target, log_target, args):
    """The deployment model: fit on every row."""
    cols = feature_cols(df, target)
    m = make_model(cols, args.seed, not args.no_monotone,
                   args.n_estimators, args.max_depth, args.num_leaves)
    m.fit(df[cols], np.log1p(df[target]) if log_target else df[target])
    return m, cols


def monotonicity_report(df, target, log_target, args) -> dict:
    """Fraction of adjacent rep pairs where the predicted surface runs backwards.

    Swept on a full megamanifest grid for one held-out object, which is exactly
    the surface the ladder's Pareto prefilter sees.
    """
    cols = feature_cols(df, target)
    held = sorted(df["dataset"].unique())[-1]
    tr, te = df[df.dataset != held], df[df.dataset == held]
    m = make_model(cols, args.seed, not args.no_monotone,
                   args.n_estimators, args.max_depth, args.num_leaves)
    y_tr = np.log1p(tr[target]) if log_target else tr[target]
    m.fit(tr[cols], y_tr)

    res = sorted(df.resolution.unique()); crf = sorted(df.crf.unique()); qp = sorted(df.qp.unique())
    grid = pd.DataFrame(list(itertools.product(res, crf, qp)),
                        columns=["resolution", "crf", "qp"])
    row = te.iloc[0]
    for c in cols:
        if c not in grid.columns:
            grid[c] = row[c]
    pred = m.predict(grid[cols])
    if log_target:
        pred = np.clip(np.expm1(pred), 0.0, None)
    grid["pred"] = pred

    viol = total = 0
    detail = {}
    for keys, col in ((["resolution", "qp"], "crf"),
                      (["resolution", "crf"], "qp"),
                      (["crf", "qp"], "resolution")):
        sign = MONOTONE_DIRECTION[col]
        v = t = 0
        for _, sub in grid.groupby(keys):
            s = sub.sort_values(col)["pred"].to_numpy()
            d = np.diff(s) * sign
            v += int((d < -1e-9).sum()); t += len(d)
        detail[col] = {"violations": v, "pairs": t,
                       "pct": round(100.0 * v / t, 3) if t else 0.0}
        viol += v; total += t
    return {"held_out": held, "violations": viol, "pairs": total,
            "pct": round(100.0 * viol / total, 3) if total else 0.0, "by_knob": detail}


def pareto_front(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """(bitrate, quality) pairs on the lower-bitrate / higher-quality frontier."""
    pts = sorted(points, key=lambda t: (t[0], -t[1]))
    front, best = [], -np.inf
    for bkps, qv in pts:
        if qv > best:
            front.append((bkps, qv)); best = qv
    return front


def front_fidelity(q_df, b_df, q_oof, b_oof, args) -> pd.DataFrame:
    """How far is the predicted Pareto front from the measured one?

    Reported as the mean quality gap at matched bitrate - the error the ladder
    actually inherits, rather than error averaged over reps it would never pick.
    Uses out-of-fold predictions, so no row is scored by a model that saw it.
    """
    key = ["dataset", "resolution", "crf", "qp"]
    bmap = dict(zip(map(tuple, b_df[key].to_numpy()), b_oof))
    out = []
    for ds in sorted(q_df["dataset"].unique()):
        sub = q_df[q_df.dataset == ds]
        view = sub["view_id"].iloc[0]
        sub = sub[sub.view_id == view]
        if len(sub) < 5 or BITRATE_TARGET not in sub.columns:
            continue
        idx = sub.index.to_numpy()
        q_pred = q_oof[q_df.index.get_indexer(idx)]
        b_pred = np.array([bmap.get(tuple(r), np.nan) for r in sub[key].to_numpy()])
        ok = np.isfinite(b_pred) & np.isfinite(q_pred)
        if ok.sum() < 5:
            continue
        f_true = pareto_front(list(zip(sub[BITRATE_TARGET][ok], sub[QUALITY_TARGET][ok])))
        f_pred = pareto_front(list(zip(b_pred[ok], q_pred[ok])))
        tb = np.array([x[0] for x in f_true]); tq = np.array([x[1] for x in f_true])
        pb = np.array([x[0] for x in f_pred]); pq = np.array([x[1] for x in f_pred])
        o = np.argsort(pb)
        grid_b = np.linspace(max(tb.min(), pb.min()), min(tb.max(), pb.max()), 25)
        if grid_b[0] >= grid_b[-1]:
            continue
        gap = np.interp(grid_b, pb[o], pq[o]) - np.interp(grid_b, tb, tq)
        out.append({"dataset": ds, "view": view,
                    "n_true_front": len(f_true), "n_pred_front": len(f_pred),
                    "mean_abs_gap_db": float(np.mean(np.abs(gap))),
                    "max_abs_gap_db": float(np.max(np.abs(gap))),
                    "mean_signed_gap_db": float(np.mean(gap))})
    return pd.DataFrame(out)


def latency(df, target, log_target, args) -> dict:
    cols = feature_cols(df, target)
    m = make_model(cols, args.seed, not args.no_monotone,
                   args.n_estimators, args.max_depth, args.num_leaves)
    y = np.log1p(df[target]) if log_target else df[target]
    m.fit(df[cols], y)
    n_rows = args.latency_rows
    X = df[cols].sample(n=n_rows, replace=True, random_state=0)
    m.predict(X)
    t0 = time.perf_counter()
    for _ in range(args.latency_reps):
        m.predict(X)
    per = (time.perf_counter() - t0) / args.latency_reps * 1000.0
    return {"rows": n_rows, "ms_per_predict": round(per, 4),
            "ms_for_8_objects": round(per * 8, 3),
            "ms_for_19_objects": round(per * 19, 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quality_csv", required=True)
    ap.add_argument("--bitrate_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5,
                    help="K for the out-of-fold sweep (grouped by viewpoint)")
    ap.add_argument("--split", choices=["view", "dataset"], default="view",
                    help="What a fold holds out. 'view' keeps every object in "
                         "training and holds out camera poses (deployment case). "
                         "'dataset' holds out whole objects (content transfer).")
    ap.add_argument("--n_estimators", type=int, default=150)
    ap.add_argument("--max_depth", type=int, default=5)
    ap.add_argument("--num_leaves", type=int, default=15)
    ap.add_argument("--no_monotone", action="store_true")
    ap.add_argument("--latency_rows", type=int, default=1428)
    ap.add_argument("--latency_reps", type=int, default=100)
    ap.add_argument("--no_plots", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    q = pd.read_csv(args.quality_csv).reset_index(drop=True)
    b = pd.read_csv(args.bitrate_csv).reset_index(drop=True)

    print(f"quality {q.shape} over {q.dataset.nunique()} datasets; "
          f"bitrate {b.shape} over {b.dataset.nunique()}")
    print(f"all datasets used for training; folds hold out '{args.split}' "
          f"({args.folds}-fold, out-of-fold predictions)")
    print(f"monotone constraints: {'OFF' if args.no_monotone else 'ON'}  "
          f"({args.n_estimators} trees, depth {args.max_depth}, {args.num_leaves} leaves)\n")

    report: dict = {"config": vars(args)}

    print("== out-of-fold accuracy ==")
    q_oof = out_of_fold(q, QUALITY_TARGET, False, args)
    b_oof = out_of_fold(b, BITRATE_TARGET, True, args)
    for name, df, target, oof, unit in (("quality", q, QUALITY_TARGET, q_oof, "dB"),
                                        ("bitrate", b, BITRATE_TARGET, b_oof, "Mbps")):
        overall = metrics(df[target], oof)
        pds = per_dataset_metrics(df, target, oof)
        pds.to_csv(out / f"oof_{name}_per_dataset.csv", index=False)
        report[f"oof_{name}"] = {"overall": overall, "per_dataset": pds.to_dict("records")}
        print(f"  {name:<8} MAE {overall['mae']:.4f} {unit}   RMSE {overall['rmse']:.4f}   "
              f"R2 {overall['r2']:+.4f}   p90 {overall['p90_ae']:.3f}")
        print(f"           worst object: {pds.loc[pds.mae.idxmax(),'dataset']} "
              f"(MAE {pds.mae.max():.3f})")

    print("\n== monotonicity of the predicted R-D surface ==")
    for name, df, target, log in (("quality", q, QUALITY_TARGET, False),
                                  ("bitrate", b, BITRATE_TARGET, True)):
        mono = monotonicity_report(df, target, log, args)
        report[f"monotonicity_{name}"] = mono
        print(f"  {name:<8} {mono['violations']}/{mono['pairs']} pairs "
              f"({mono['pct']}%) run backwards"
              + ("" if mono["violations"] == 0 else "   <-- ladder can pick these"))

    print("\n== Pareto-front fidelity (what the ladder consumes) ==")
    ff = front_fidelity(q, b, q_oof, b_oof, args)
    if len(ff):
        ff.to_csv(out / "front_fidelity.csv", index=False)
        report["front_fidelity"] = {"per_dataset": ff.to_dict("records"),
                                    "mean_abs_gap_db": float(ff.mean_abs_gap_db.mean())}
        print(f"  mean |quality gap| at matched bitrate: {ff.mean_abs_gap_db.mean():.3f} dB "
              f"(worst {ff.mean_abs_gap_db.max():.3f} on "
              f"{ff.loc[ff.mean_abs_gap_db.idxmax(),'dataset']})")

    print("\n== inference latency ==")
    for name, df, target, log in (("quality", q, QUALITY_TARGET, False),
                                  ("bitrate", b, BITRATE_TARGET, True)):
        lat = latency(df, target, log, args)
        report[f"latency_{name}"] = lat
        print(f"  {name:<8} {lat['ms_per_predict']:.3f} ms / {lat['rows']} rows  "
              f"-> {lat['ms_for_19_objects']:.1f} ms for 19 objects")

    if not args.no_plots:
        try:
            rd_scatter(q, b, q_oof, b_oof, out)
            pred_vs_actual(q, b, q_oof, b_oof, out)
            print(f"\nfigures -> {out}/rd_scatter.png, {out}/pred_vs_actual.png")
        except Exception as exc:      # plotting must never sink the metrics
            print(f"\n[WARN] plots skipped: {exc}")

    (out / "evaluation.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"report -> {out / 'evaluation.json'}")


def rd_scatter(q, b, q_oof, b_oof, out: Path) -> None:
    """Quality against bitrate: measured points vs predicted, one panel per object.

    This is the plane the ladder works in, so it is the plot that shows whether
    the models are usable - a good R^2 on each target separately can still give
    a displaced R-D cloud once the two are combined.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    key = ["dataset", "resolution", "crf", "qp"]
    bmap = dict(zip(map(tuple, b[key].to_numpy()), b_oof))
    btrue = dict(zip(map(tuple, b[key].to_numpy()), b[BITRATE_TARGET].to_numpy()))

    names = sorted(q["dataset"].unique())
    ncol = 3
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.8 * nrow), squeeze=False)
    for ax, ds in zip(axes.ravel(), names):
        sub = q[q.dataset == ds]
        view = sub["view_id"].iloc[0]
        sub = sub[sub.view_id == view]
        idx = q.index.get_indexer(sub.index.to_numpy())
        qp_pred = q_oof[idx]
        rows = sub[key].to_numpy()
        bp = np.array([bmap.get(tuple(r), np.nan) for r in rows])
        bt = np.array([btrue.get(tuple(r), np.nan) for r in rows])
        ok = np.isfinite(bp) & np.isfinite(bt) & np.isfinite(qp_pred)

        ax.scatter(bt[ok], sub[QUALITY_TARGET].to_numpy()[ok], s=9, alpha=0.45,
                   color="#3b6ea5", edgecolors="none", label="measured")
        ax.scatter(bp[ok], qp_pred[ok], s=9, alpha=0.45,
                   color="#c4622d", edgecolors="none", label="predicted")
        for pts, col, lab in ((list(zip(bt[ok], sub[QUALITY_TARGET].to_numpy()[ok])), "#1f3f66", "measured front"),
                              (list(zip(bp[ok], qp_pred[ok])), "#8c3d16", "predicted front")):
            f = pareto_front(pts)
            ax.plot([x[0] for x in f], [x[1] for x in f], lw=1.6, color=col, label=lab)
        ax.set_title(f"{ds}  ({view})", fontsize=10)
        ax.set_xlabel("bitrate (Mbps)"); ax.set_ylabel("quality (dB)")
        ax.grid(alpha=0.3, lw=0.5)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.suptitle("Quality vs bitrate - measured and out-of-fold predicted", y=0.995)
    fig.tight_layout(rect=[0, 0.035, 1, 0.985])
    fig.savefig(out / "rd_scatter.png", dpi=150)
    plt.close(fig)


def pred_vs_actual(q, b, q_oof, b_oof, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (name, df, target, oof, unit) in zip(
            axes, (("quality", q, QUALITY_TARGET, q_oof, "dB"),
                   ("bitrate", b, BITRATE_TARGET, b_oof, "Mbps"))):
        y = df[target].to_numpy(); p = oof
        ax.scatter(y, p, s=3, alpha=0.15, edgecolors="none")
        lo, hi = float(min(y.min(), p.min())), float(max(y.max(), p.max()))
        ax.plot([lo, hi], [lo, hi], lw=1.2, color="0.3")
        ax.set_xlabel(f"measured {name} ({unit})"); ax.set_ylabel(f"predicted ({unit})")
        ax.set_title(f"{name}: out-of-fold")
        ax.grid(alpha=0.3, lw=0.5)
    fig.tight_layout()
    fig.savefig(out / "pred_vs_actual.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
