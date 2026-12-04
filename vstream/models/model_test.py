import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd

from vstream.models.train import compute_regression_metrics, format_markdown_table

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_name_path_specs(specs: list[str] | None, arg_name: str) -> dict[str, str]:
    parsed = {}
    for raw in specs or []:
        if "=" not in raw:
            raise ValueError(f"{arg_name} entries must look like name=/path/to/item, got: {raw}")
        name, path = raw.split("=", 1)
        name = name.strip()
        path = path.strip()
        if not name or not path:
            raise ValueError(f"{arg_name} entries must look like name=/path/to/item, got: {raw}")
        parsed[name] = path
    return parsed


def parse_view_indices(spec: str) -> list[int]:
    spec = spec.strip()
    if ":" in spec:
        parts = spec.split(":")
        if len(parts) not in {2, 3}:
            raise ValueError(f"Invalid --rd_view_indices range: {spec}")
        start = int(parts[0])
        stop = int(parts[1])
        step = int(parts[2]) if len(parts) == 3 else 1
        return list(range(start, stop, step))
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def load_gt_front(gt_json_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    data = json.loads(gt_json_path.read_text())
    reps = data.get("reps", [])
    points = []
    for rep in reps:
        points.append(
            {
                "bitrate_mbps": float(rep["bitrate_mbps"]),
                "quality": float(rep["quality"]),
                "resolution": int(rep.get("resolution", -1)),
                "crf": int(rep.get("crf", -1)),
                "qp": int(rep.get("qp", -1)),
                "rep_id": rep.get("rep_id", ""),
            }
        )
    return data, points


def plot_gt_vs_model(
    gt_points: list[dict[str, Any]],
    model_points: list[dict[str, Any]],
    title: str,
    save_path: Path,
) -> None:
    gt_b = np.array([p["bitrate_mbps"] for p in gt_points], dtype=np.float64)
    gt_q = np.array([p["quality"] for p in gt_points], dtype=np.float64)
    model_b = np.array([p["bitrate_mbps"] for p in model_points], dtype=np.float64)
    model_q = np.array([p["quality"] for p in model_points], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.scatter(gt_b, gt_q, s=24, marker="o", label="GT Pareto")
    ax.scatter(model_b, model_q, s=24, marker="x", label="Model Pareto")
    ax.set_xlabel("Bitrate (Mbps)")
    ax.set_ylabel("Quality (dB)")
    ax.set_title(title)
    ax.grid(True, linewidth=0.5)
    ax.legend()
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def benchmark_predict(model: Any, X: pd.DataFrame, repeats: int, warmup: int, batch_sizes: tuple[int | None, ...]) -> dict[str, Any]:
    for _ in range(warmup):
        if batch_sizes[0] is None:
            _ = model.predict(X)
        else:
            _ = model.predict(X.iloc[: min(len(X), batch_sizes[0])])

    results = {}
    n_rows = len(X)

    for batch_size in batch_sizes:
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            if batch_size is None:
                _ = model.predict(X)
            else:
                for start in range(0, n_rows, batch_size):
                    _ = model.predict(X.iloc[start : start + batch_size])
            times.append(time.perf_counter() - t0)

        times = np.asarray(times, dtype=np.float64)
        key = "full_batch" if batch_size is None else f"batch_{batch_size}"
        median_s = float(np.median(times))
        results[key] = {
            "n_rows": int(n_rows),
            "median_s": median_s,
            "mean_s": float(np.mean(times)),
            "p90_s": float(np.quantile(times, 0.90)),
            "rows_per_sec_median": float(n_rows / median_s) if median_s > 0 else float("inf"),
            "ms_per_row_median": float(1e3 * median_s / max(n_rows, 1)),
        }
    return results


def load_payload(joblib_path: Path) -> dict[str, Any]:
    obj = joblib.load(joblib_path)
    if not isinstance(obj, dict):
        raise ValueError(f"Unrecognized model payload in {joblib_path}")
    if "pipeline" not in obj and "model" not in obj:
        raise ValueError(f"Payload in {joblib_path} does not contain a model.")
    return obj


def get_estimator(payload: dict[str, Any]) -> Any:
    if "pipeline" in payload:
        return payload["pipeline"]
    return payload["model"]


def ensure_columns(df: pd.DataFrame, cols: list[str], context: str) -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise KeyError(f"{context}: missing columns {missing}")


def clean_eval_df(df: pd.DataFrame, features: list[str], target_col: str) -> pd.DataFrame:
    return df.replace([np.inf, -np.inf], np.nan).dropna(subset=features + [target_col]).copy()


def evaluate_variant(
    *,
    variant: dict[str, Any],
    df: pd.DataFrame,
    target_name: str,
    target_col: str,
    out_dir: Path,
    benchmark_repeats: int,
    benchmark_warmup: int,
    batch_sizes: tuple[int | None, ...],
) -> dict[str, Any]:
    payload = load_payload(Path(variant["model_path"]))
    estimator = get_estimator(payload)
    features = list(payload["features"])

    ensure_columns(df, features + [target_col], f"{target_name}:{variant['variant_name']}")
    eval_df = clean_eval_df(df, features, target_col)
    if eval_df.empty:
        raise RuntimeError(
            f"No usable evaluation rows for {target_name}:{variant['variant_name']} after dropping NaN/Inf values."
        )

    X = eval_df[features]
    y_true = eval_df[target_col].to_numpy(dtype=np.float64)

    bench = benchmark_predict(
        estimator,
        X,
        repeats=benchmark_repeats,
        warmup=benchmark_warmup,
        batch_sizes=batch_sizes,
    )

    pred_model = np.asarray(estimator.predict(X), dtype=np.float64)
    if payload.get("target") == "log1p(bitrate_mbps)":
        y_pred = np.clip(np.expm1(pred_model), 0.0, None)
    else:
        y_pred = pred_model

    metrics = compute_regression_metrics(y_true, y_pred)
    if payload.get("target") == "log1p(bitrate_mbps)":
        y_true_log = np.log1p(y_true)
        metrics["mae_log"] = float(np.mean(np.abs(y_true_log - pred_model)))
        metrics["rmse_log"] = float(np.sqrt(np.mean(np.square(y_true_log - pred_model))))

    metrics["variant_name"] = variant["variant_name"]
    metrics["target_name"] = target_name
    metrics["model_name"] = payload.get("model_name", variant.get("model_name", "unknown"))
    metrics["feature_mode"] = payload.get("feature_mode", variant.get("feature_mode", "unknown"))
    metrics["feature_count"] = len(features)
    metrics["rows"] = int(len(eval_df))
    metrics["is_primary"] = bool(variant.get("is_primary", False))
    metrics["timing_ms_per_row_full_batch"] = bench["full_batch"]["ms_per_row_median"]
    metrics["timing_rows_per_sec_full_batch"] = bench["full_batch"]["rows_per_sec_median"]

    pred_df = eval_df.copy()
    pred_col = f"{target_name}_pred"
    err_col = f"{target_name}_error"
    pred_df[pred_col] = y_pred
    pred_df[err_col] = pred_df[pred_col] - pred_df[target_col]
    if payload.get("target") == "log1p(bitrate_mbps)":
        pred_df[f"{target_name}_pred_log1p"] = pred_model

    variant_dir = out_dir / "variants" / f"{target_name}__{variant['variant_name']}"
    variant_dir.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(variant_dir / "predictions.csv", index=False)
    (variant_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (variant_dir / "timing.json").write_text(json.dumps(bench, indent=2))

    return {
        "variant": variant,
        "payload": payload,
        "metrics": metrics,
        "predictions": pred_df,
        "benchmark": bench,
        "variant_dir": variant_dir,
    }


def sample_for_plot(df: pd.DataFrame, max_points: int) -> pd.DataFrame:
    if max_points and len(df) > max_points:
        return df.sample(n=max_points, random_state=0)
    return df


def plot_metric_bars(metrics_df: pd.DataFrame, target_name: str, out_path: Path) -> None:
    if metrics_df.empty:
        return

    plot_df = metrics_df.sort_values("mae").reset_index(drop=True)
    labels = plot_df["variant_name"].tolist()
    colors = ["tab:red" if is_primary else "tab:blue" for is_primary in plot_df["is_primary"].tolist()]

    fig, axes = plt.subplots(1, 4, figsize=(max(13, 1.8 * len(labels)), 4.5))
    metric_specs = [
        ("mae", "MAE"),
        ("rmse", "RMSE"),
        ("r2", "R2"),
        ("timing_ms_per_row_full_batch", "ms / row"),
    ]

    for ax, (metric_name, title) in zip(axes, metric_specs):
        ax.bar(labels, plot_df[metric_name], color=colors)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(True, axis="y", linestyle="--", alpha=0.3)

    fig.suptitle(f"{target_name.capitalize()} Variant Comparison")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_diagnostics(
    evaluations: list[dict[str, Any]],
    target_name: str,
    target_col: str,
    out_path: Path,
    max_points: int,
) -> None:
    if not evaluations:
        return

    ordered = sorted(evaluations, key=lambda item: item["metrics"]["mae"])
    n_rows = len(ordered)
    fig, axes = plt.subplots(n_rows, 2, figsize=(12, max(4.5, 4.0 * n_rows)))
    axes = np.atleast_2d(axes)

    units = "Mbps" if target_name == "bitrate" else "dB"

    for row_idx, result in enumerate(ordered):
        pred_df = sample_for_plot(result["predictions"], max_points)
        pred_col = f"{target_name}_pred"
        err_col = f"{target_name}_error"
        y_true = pred_df[target_col]
        y_pred = pred_df[pred_col]
        err = pred_df[err_col]

        ax0, ax1 = axes[row_idx, 0], axes[row_idx, 1]
        ax0.scatter(y_true, y_pred, s=12, alpha=0.35)
        lim_min = float(min(y_true.min(), y_pred.min()))
        lim_max = float(max(y_true.max(), y_pred.max()))
        ax0.plot([lim_min, lim_max], [lim_min, lim_max], color="black", linewidth=1)
        ax0.set_xlabel(f"GT {target_name} ({units})")
        ax0.set_ylabel(f"Pred {target_name} ({units})")
        ax0.set_title(f"{result['variant']['variant_name']} parity")
        ax0.grid(True, linestyle="--", alpha=0.3)

        ax1.scatter(y_true, err, s=12, alpha=0.35)
        ax1.axhline(0.0, color="black", linewidth=1)
        ax1.set_xlabel(f"GT {target_name} ({units})")
        ax1.set_ylabel(f"Error ({units})")
        ax1.set_title(f"{result['variant']['variant_name']} residual")
        ax1.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(f"{target_name.capitalize()} Diagnostics by Variant")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(variant: dict[str, Any], target_name: str, out_path: Path, top_k: int = 15) -> None:
    importance_raw = variant.get("importance_path")
    if not importance_raw:
        return

    importance_path = Path(importance_raw)
    if not importance_path.exists() or not importance_path.is_file():
        return

    imp_df = pd.read_csv(importance_path)
    if imp_df.empty or "importance" not in imp_df.columns:
        return

    plot_df = imp_df.head(top_k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(plot_df))))
    ax.barh(plot_df["feature"], plot_df["importance"], color="tab:green")
    ax.set_title(f"{target_name.capitalize()} Primary Feature Importance")
    ax.set_xlabel("Importance")
    ax.grid(True, axis="x", linestyle="--", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_joint_rd_curves(
    quality_payload: dict[str, Any],
    bitrate_payload: dict[str, Any],
    quality_df: pd.DataFrame,
    out_dir: Path,
    max_points: int,
) -> None:
    q_features = list(quality_payload["features"])
    b_features = list(bitrate_payload["features"])
    ensure_columns(quality_df, q_features + b_features + ["quality", "bitrate_mbps"], "joint_rd")
    eval_df = quality_df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=q_features + b_features + ["quality", "bitrate_mbps"]
    ).copy()
    if eval_df.empty:
        return

    q_model = get_estimator(quality_payload)
    b_model = get_estimator(bitrate_payload)
    eval_df["quality_pred"] = np.asarray(q_model.predict(eval_df[q_features]), dtype=np.float64)
    bitrate_pred = np.asarray(b_model.predict(eval_df[b_features]), dtype=np.float64)
    if bitrate_payload.get("target") == "log1p(bitrate_mbps)":
        bitrate_pred = np.clip(np.expm1(bitrate_pred), 0.0, None)
    eval_df["bitrate_pred_mbps"] = bitrate_pred

    plot_df = sample_for_plot(eval_df, max_points)

    fig1, ax1 = plt.subplots(figsize=(7, 5))
    ax1.scatter(plot_df["bitrate_mbps"], plot_df["quality"], s=10, alpha=0.35, label="GT")
    ax1.scatter(plot_df["bitrate_pred_mbps"], plot_df["quality_pred"], s=10, alpha=0.35, label="Pred")
    ax1.set_xlabel("Bitrate (Mbps)")
    ax1.set_ylabel("Quality")
    ax1.set_title("Primary Models: Quality vs Bitrate")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()
    fig1.tight_layout()
    fig1.savefig(out_dir / "q_vs_b_gt_vs_pred.png", dpi=200, bbox_inches="tight")
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(7, 5))
    bitrate_err = plot_df["bitrate_pred_mbps"] - plot_df["bitrate_mbps"]
    ax2.scatter(plot_df["bitrate_mbps"], bitrate_err, s=10, alpha=0.35)
    ax2.axhline(0.0, linewidth=1, color="black")
    ax2.set_xlabel("GT Bitrate (Mbps)")
    ax2.set_ylabel("Bitrate error (Mbps)")
    ax2.set_title("Primary Bitrate Model Error vs GT Bitrate")
    ax2.grid(True, linestyle="--", alpha=0.4)
    fig2.tight_layout()
    fig2.savefig(out_dir / "bitrate_error_vs_bitrate.png", dpi=200, bbox_inches="tight")
    plt.close(fig2)

    fig3, ax3 = plt.subplots(figsize=(7, 5))
    quality_err = plot_df["quality_pred"] - plot_df["quality"]
    ax3.scatter(plot_df["bitrate_mbps"], quality_err, s=10, alpha=0.35)
    ax3.axhline(0.0, linewidth=1, color="black")
    ax3.set_xlabel("GT Bitrate (Mbps)")
    ax3.set_ylabel("Quality error")
    ax3.set_title("Primary Quality Model Error vs GT Bitrate")
    ax3.grid(True, linestyle="--", alpha=0.4)
    fig3.tight_layout()
    fig3.savefig(out_dir / "quality_error_vs_bitrate.png", dpi=200, bbox_inches="tight")
    plt.close(fig3)


def build_report(
    *,
    out_dir: Path,
    manifest: dict[str, Any] | None,
    quality_metrics_df: pd.DataFrame,
    bitrate_metrics_df: pd.DataFrame,
) -> None:
    lines = ["# Evaluation Report", ""]
    if manifest is not None:
        lines.extend(
            [
                "## Experiment",
                f"- Created at: {manifest.get('created_at_utc', 'unknown')}",
                f"- Split mode: `{manifest.get('split_mode', 'unknown')}`",
                f"- Variant mode: `{manifest.get('variant_mode', 'unknown')}`",
                "",
            ]
        )

    if not quality_metrics_df.empty:
        rows = [
            [
                row.variant_name,
                row.model_name,
                row.feature_mode,
                row.mae,
                row.rmse,
                row.r2,
                row.smape_pct,
                row.timing_ms_per_row_full_batch,
            ]
            for row in quality_metrics_df.sort_values("mae").itertuples()
        ]
        lines.extend(
            [
                "## Quality Metrics",
                "",
                format_markdown_table(
                    ["Variant", "Model", "Features", "MAE", "RMSE", "R2", "sMAPE%", "ms/row"],
                    rows,
                ),
                "",
            ]
        )

    if not bitrate_metrics_df.empty:
        rows = [
            [
                row.variant_name,
                row.model_name,
                row.feature_mode,
                row.mae,
                row.rmse,
                row.r2,
                row.smape_pct,
                row.timing_ms_per_row_full_batch,
            ]
            for row in bitrate_metrics_df.sort_values("mae").itertuples()
        ]
        lines.extend(
            [
                "## Bitrate Metrics",
                "",
                format_markdown_table(
                    ["Variant", "Model", "Features", "MAE", "RMSE", "R2", "sMAPE%", "ms/row"],
                    rows,
                ),
                "",
            ]
        )

    (out_dir / "evaluation_report.md").write_text("\n".join(lines))


def load_manifest(experiment_dir: Path) -> dict[str, Any]:
    manifest_path = experiment_dir / "experiment_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    return json.loads(manifest_path.read_text())


def build_legacy_manifest(args: argparse.Namespace) -> dict[str, Any]:
    if not args.quality_model or not args.bitrate_model or not args.csv:
        raise ValueError(
            "Legacy mode requires --csv, --quality_model, and --bitrate_model, or use --experiment_dir."
        )

    csv_path = str(Path(args.csv).resolve())
    return {
        "created_at_utc": "legacy",
        "split_mode": "external",
        "variant_mode": "legacy",
        "splits": {
            "quality_test_csv": csv_path,
            "bitrate_test_csv": csv_path,
        },
        "variants": {
            "quality": [
                {
                    "variant_name": "primary",
                    "model_path": str(Path(args.quality_model).resolve()),
                    "model_name": "unknown",
                    "feature_mode": "legacy",
                    "is_primary": True,
                }
            ],
            "bitrate": [
                {
                    "variant_name": "primary",
                    "model_path": str(Path(args.bitrate_model).resolve()),
                    "model_name": "unknown",
                    "feature_mode": "legacy",
                    "is_primary": True,
                }
            ],
        },
    }


def maybe_generate_pareto_rd_figures(
    *,
    args: argparse.Namespace,
    manifest: dict[str, Any],
    primary_quality_eval: dict[str, Any] | None,
    primary_bitrate_eval: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    if not args.rd_enable:
        return

    if primary_quality_eval is None or primary_bitrate_eval is None:
        raise RuntimeError("Pareto RD generation requires both primary quality and bitrate models.")
    if not args.rd_megamanifest_json:
        raise ValueError("--rd_megamanifest_json is required when --rd_enable is used.")
    if not args.rd_view_dir or not args.rd_gt_dir:
        raise ValueError("--rd_view_dir and --rd_gt_dir are required when --rd_enable is used.")

    object_feature_dirs = parse_name_path_specs(args.rd_object_feature, "--rd_object_feature")
    object_mesh_paths = parse_name_path_specs(args.rd_object_mesh, "--rd_object_mesh")
    object_order = list(object_mesh_paths.keys())
    if not object_order:
        raise ValueError("At least one --rd_object_mesh name=/path pair is required for --rd_enable.")
    if set(object_feature_dirs.keys()) != set(object_mesh_paths.keys()):
        raise ValueError("The object names in --rd_object_feature and --rd_object_mesh must match.")

    try:
        import open3d as o3d
    except Exception as exc:
        raise RuntimeError("open3d is required for --rd_enable") from exc

    from ladder import build_model_input_for_object, load_per_object_static_feats, pareto_prefilter
    from util import compose_object_id_and_tri_id

    mega_df = pd.DataFrame(json.loads(Path(args.rd_megamanifest_json).read_text()))
    for col in ["resolution", "crf", "qp"]:
        if col not in mega_df.columns:
            raise KeyError(f"Megamanifest missing required column: {col}")

    frame_id = int(args.rd_frame_id)
    poc_offset = int(args.rd_poc_offset)
    width = int(args.rd_width)
    height = int(args.rd_height)
    view_indices = parse_view_indices(args.rd_view_indices)

    per_obj_feats = load_per_object_static_feats(
        object_templates=object_feature_dirs,
        frame_id=frame_id,
        poc_offset=poc_offset,
    )

    meshes = []
    for obj_name in object_order:
        mesh_path = Path(object_mesh_paths[obj_name])
        mesh = o3d.io.read_triangle_mesh(str(mesh_path), enable_post_processing=True)
        mesh.compute_vertex_normals()
        meshes.append(mesh)

    q_payload = primary_quality_eval["payload"]
    b_payload = primary_bitrate_eval["payload"]
    q_model = get_estimator(q_payload)
    b_model = get_estimator(b_payload)
    q_feats = list(q_payload["features"])
    b_feats = list(b_payload["features"])

    pareto_dir = out_dir / "pareto_rd"
    pareto_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for view_idx in view_indices:
        view_file = Path(args.rd_view_dir) / args.rd_view_file_pattern.format(view=view_idx)
        gt_file = Path(args.rd_gt_dir) / args.rd_gt_file_pattern.format(view=view_idx)

        cam = o3d.io.read_pinhole_camera_parameters(str(view_file))
        _, _, _, _, _, mean_dists, portions_all = compose_object_id_and_tri_id(meshes, cam, width, height)

        _, gt_pts_all = load_gt_front(gt_file)
        gt_front = pareto_prefilter(list(gt_pts_all), bitrate_round=args.rd_bitrate_round)

        for obj_idx, obj_name in enumerate(object_order):
            mean_dist_o = float(mean_dists[obj_idx])
            portion_o = float(portions_all[obj_idx])

            Xq, Xb = build_model_input_for_object(
                mega_df=mega_df,
                mean_dist=mean_dist_o,
                portion=portion_o,
                obj_static_feats=per_obj_feats.get(obj_name, {}),
                q_feats=q_feats,
                b_feats=b_feats,
            )

            q_pred = np.asarray(q_model.predict(Xq), dtype=np.float64)
            b_pred_raw = np.asarray(b_model.predict(Xb), dtype=np.float64)
            if b_payload.get("target") == "log1p(bitrate_mbps)":
                b_pred = np.clip(np.expm1(b_pred_raw), 0.0, None)
            else:
                b_pred = np.clip(b_pred_raw, 0.0, None)

            df_pred = mega_df.copy()
            df_pred["quality"] = q_pred
            df_pred["bitrate_mbps"] = b_pred
            df_pred["mean_dist"] = mean_dist_o
            df_pred["portion"] = portion_o
            for key, value in per_obj_feats.get(obj_name, {}).items():
                df_pred[key] = float(value)

            pred_points = df_pred[
                ["resolution", "crf", "qp", "gcs", "quality", "bitrate_mbps"]
            ].to_dict("records")
            model_front = pareto_prefilter(pred_points, bitrate_round=args.rd_bitrate_round)

            fig_path = pareto_dir / f"compare_{obj_name}_view_{view_idx:02d}.png"
            title = (
                f"View {view_idx:02d} | {obj_name} | "
                f"mean_dist={mean_dist_o:.1f} portion={portion_o:.3f}"
            )
            plot_gt_vs_model(gt_front, model_front, title=title, save_path=fig_path)

            pd.DataFrame(gt_front).to_csv(
                pareto_dir / f"gt_front_{obj_name}_view_{view_idx:02d}.csv",
                index=False,
            )
            pd.DataFrame(model_front).to_csv(
                pareto_dir / f"model_front_{obj_name}_view_{view_idx:02d}.csv",
                index=False,
            )

            gt_curve_df = pd.DataFrame(gt_front)
            model_curve_df = pd.DataFrame(model_front)
            paired_len = min(len(gt_curve_df), len(model_curve_df))
            summary_rows.append(
                {
                    "object_name": obj_name,
                    "view_idx": int(view_idx),
                    "mean_dist": mean_dist_o,
                    "portion": portion_o,
                    "gt_points": int(len(gt_curve_df)),
                    "model_points": int(len(model_curve_df)),
                    "gt_quality_max": float(gt_curve_df["quality"].max()) if not gt_curve_df.empty else float("nan"),
                    "model_quality_max": float(model_curve_df["quality"].max()) if not model_curve_df.empty else float("nan"),
                    "gt_bitrate_min": float(gt_curve_df["bitrate_mbps"].min()) if not gt_curve_df.empty else float("nan"),
                    "model_bitrate_min": float(model_curve_df["bitrate_mbps"].min()) if not model_curve_df.empty else float("nan"),
                    "paired_mae_quality": float(
                        np.mean(
                            np.abs(
                                gt_curve_df["quality"].to_numpy()[:paired_len]
                                - model_curve_df["quality"].to_numpy()[:paired_len]
                            )
                        )
                    )
                    if paired_len > 0
                    else float("nan"),
                    "paired_mae_bitrate": float(
                        np.mean(
                            np.abs(
                                gt_curve_df["bitrate_mbps"].to_numpy()[:paired_len]
                                - model_curve_df["bitrate_mbps"].to_numpy()[:paired_len]
                            )
                        )
                    )
                    if paired_len > 0
                    else float("nan"),
                    "view_file": str(view_file),
                    "gt_file": str(gt_file),
                    "figure_path": str(fig_path),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(pareto_dir / "pareto_rd_summary.csv", index=False)
    (pareto_dir / "pareto_rd_config.json").write_text(
        json.dumps(
            {
                "manifest_created_at": manifest.get("created_at_utc", "unknown"),
                "frame_id": frame_id,
                "poc_offset": poc_offset,
                "width": width,
                "height": height,
                "view_indices": view_indices,
                "object_feature_dirs": object_feature_dirs,
                "object_mesh_paths": object_mesh_paths,
                "view_dir": args.rd_view_dir,
                "gt_dir": args.rd_gt_dir,
                "megamanifest_json": args.rd_megamanifest_json,
            },
            indent=2,
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment_dir", type=str, default=None, help="Output directory produced by train.py")
    ap.add_argument("--quality_csv", type=str, default=None, help="Optional override for quality evaluation CSV")
    ap.add_argument("--bitrate_csv", type=str, default=None, help="Optional override for bitrate evaluation CSV")
    ap.add_argument("--out_dir", type=str, required=True)

    ap.add_argument("--csv", type=str, default=None, help="Legacy single-CSV evaluation input")
    ap.add_argument("--quality_model", type=str, default=None, help="Legacy quality model path")
    ap.add_argument("--bitrate_model", type=str, default=None, help="Legacy bitrate model path")

    ap.add_argument("--max_points", type=int, default=10000)
    ap.add_argument("--benchmark_repeats", type=int, default=20)
    ap.add_argument("--benchmark_warmup", type=int, default=5)
    ap.add_argument("--rd_enable", action="store_true", help="Generate Pareto-filtered RD figures with viewpoints/meshes.")
    ap.add_argument("--rd_megamanifest_json", type=str, default=None)
    ap.add_argument("--rd_object_feature", action="append", default=[], help="name=/path/to/features dir")
    ap.add_argument("--rd_object_mesh", action="append", default=[], help="name=/path/to/mesh.obj")
    ap.add_argument("--rd_view_dir", type=str, default=None)
    ap.add_argument("--rd_gt_dir", type=str, default=None)
    ap.add_argument("--rd_view_indices", type=str, default="0:10", help="e.g. 0:10 or 0,2,4")
    ap.add_argument("--rd_view_file_pattern", type=str, default="view_{view:02d}.json")
    ap.add_argument("--rd_gt_file_pattern", type=str, default="data_{view:02d}.json")
    ap.add_argument("--rd_frame_id", type=int, default=1)
    ap.add_argument("--rd_poc_offset", type=int, default=-1)
    ap.add_argument("--rd_width", type=int, default=1920)
    ap.add_argument("--rd_height", type=int, default=1920)
    ap.add_argument("--rd_bitrate_round", type=int, default=6)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.experiment_dir:
        experiment_dir = Path(args.experiment_dir)
        manifest = load_manifest(experiment_dir)
    else:
        experiment_dir = None
        manifest = build_legacy_manifest(args)

    quality_csv = Path(args.quality_csv) if args.quality_csv else Path(manifest["splits"]["quality_test_csv"])
    bitrate_csv = Path(args.bitrate_csv) if args.bitrate_csv else Path(manifest["splits"]["bitrate_test_csv"])
    quality_df = pd.read_csv(quality_csv)
    bitrate_df = pd.read_csv(bitrate_csv)

    batch_sizes = (None, 4096, 1024)

    quality_evaluations = []
    for variant in manifest["variants"]["quality"]:
        quality_evaluations.append(
            evaluate_variant(
                variant=variant,
                df=quality_df,
                target_name="quality",
                target_col="quality",
                out_dir=out_dir,
                benchmark_repeats=args.benchmark_repeats,
                benchmark_warmup=args.benchmark_warmup,
                batch_sizes=batch_sizes,
            )
        )

    bitrate_evaluations = []
    for variant in manifest["variants"]["bitrate"]:
        bitrate_evaluations.append(
            evaluate_variant(
                variant=variant,
                df=bitrate_df,
                target_name="bitrate",
                target_col="bitrate_mbps",
                out_dir=out_dir,
                benchmark_repeats=args.benchmark_repeats,
                benchmark_warmup=args.benchmark_warmup,
                batch_sizes=batch_sizes,
            )
        )

    quality_metrics_df = pd.DataFrame([item["metrics"] for item in quality_evaluations]).sort_values("mae")
    bitrate_metrics_df = pd.DataFrame([item["metrics"] for item in bitrate_evaluations]).sort_values("mae")
    quality_metrics_df.to_csv(out_dir / "quality_metrics.csv", index=False)
    bitrate_metrics_df.to_csv(out_dir / "bitrate_metrics.csv", index=False)

    plot_metric_bars(quality_metrics_df, "quality", out_dir / "quality_variant_comparison.png")
    plot_metric_bars(bitrate_metrics_df, "bitrate", out_dir / "bitrate_variant_comparison.png")
    plot_diagnostics(
        quality_evaluations,
        target_name="quality",
        target_col="quality",
        out_path=out_dir / "quality_variant_diagnostics.png",
        max_points=args.max_points,
    )
    plot_diagnostics(
        bitrate_evaluations,
        target_name="bitrate",
        target_col="bitrate_mbps",
        out_path=out_dir / "bitrate_variant_diagnostics.png",
        max_points=args.max_points,
    )

    primary_quality_eval = next((item for item in quality_evaluations if item["metrics"]["is_primary"]), None)
    primary_bitrate_eval = next((item for item in bitrate_evaluations if item["metrics"]["is_primary"]), None)
    if primary_quality_eval is not None:
        plot_feature_importance(
            primary_quality_eval["variant"],
            "quality",
            out_dir / "quality_primary_feature_importance.png",
        )
    if primary_bitrate_eval is not None:
        plot_feature_importance(
            primary_bitrate_eval["variant"],
            "bitrate",
            out_dir / "bitrate_primary_feature_importance.png",
        )

    if primary_quality_eval is not None and primary_bitrate_eval is not None:
        plot_joint_rd_curves(
            primary_quality_eval["payload"],
            primary_bitrate_eval["payload"],
            quality_df=quality_df,
            out_dir=out_dir,
            max_points=args.max_points,
        )

    maybe_generate_pareto_rd_figures(
        args=args,
        manifest=manifest,
        primary_quality_eval=primary_quality_eval,
        primary_bitrate_eval=primary_bitrate_eval,
        out_dir=out_dir,
    )

    build_report(
        out_dir=out_dir,
        manifest=manifest,
        quality_metrics_df=quality_metrics_df,
        bitrate_metrics_df=bitrate_metrics_df,
    )

    print(f"[Quality] best MAE={quality_metrics_df.iloc[0]['mae']:.4f} ({quality_metrics_df.iloc[0]['variant_name']})")
    print(f"[Bitrate] best MAE={bitrate_metrics_df.iloc[0]['mae']:.4f} ({bitrate_metrics_df.iloc[0]['variant_name']})")
    print(f"Saved evaluation artifacts to: {out_dir}")


if __name__ == "__main__":
    main()
