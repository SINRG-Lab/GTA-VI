import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb

    HAS_LGB = True
except Exception:
    HAS_LGB = False


NUMERIC_KNOBS = ["resolution", "crf", "qp"]

# Physical direction of each encoding knob, enforced as a LightGBM monotone
# constraint. These are not statistical hints - they are facts about the codecs:
# a higher CRF quantises the texture more coarsely, a higher Draco QP keeps more
# geometry precision, and more pixels cannot hurt. Left unconstrained the model
# predicted a non-monotonic R-D surface on 3.9% of adjacent rep pairs, and the
# DP solver will happily pick those impossible rungs.
MONOTONE_DIRECTION = {"resolution": 1, "crf": -1, "qp": 1}
GEOMETRY_FEATS = ["gcs"]
VIEWPOINT_FEATS = ["mean_dist", "portion"]


@dataclass(frozen=True)
class VariantSpec:
    name: str
    model_name: str
    feature_mode: str
    description: str
    is_primary: bool = False


def format_markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    def stringify(value: Any) -> str:
        if isinstance(value, float):
            if np.isfinite(value):
                return f"{value:.4f}"
            return "nan"
        return str(value)

    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(stringify(v) for v in row) + " |" for row in rows]
    return "\n".join([header_line, sep_line] + body)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def make_group_labels(df: pd.DataFrame) -> np.ndarray:
    if "dataset" in df.columns and "frame_id" in df.columns:
        return (df["dataset"].astype(str) + "::" + df["frame_id"].astype(str)).to_numpy()
    if "frame_id" in df.columns:
        return df["frame_id"].astype(str).to_numpy()
    if "dataset" in df.columns:
        return df["dataset"].astype(str).to_numpy()
    return np.arange(len(df)).astype(str)


def split_dataframe(
    df: pd.DataFrame,
    test_size: float,
    seed: int,
    split_mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(df) < 2 or test_size <= 0:
        return df.copy(), df.iloc[0:0].copy()

    if split_mode == "group_frame":
        groups = make_group_labels(df)
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        idx_train, idx_test = next(splitter.split(df, groups=groups))
    elif split_mode == "random":
        splitter = ShuffleSplit(n_splits=1, test_size=min(test_size, 0.5), random_state=seed)
        idx_train, idx_test = next(splitter.split(df))
    else:
        raise ValueError(f"Unknown split mode: {split_mode}")

    return df.iloc[idx_train].copy(), df.iloc[idx_test].copy()


def clean_table(df: pd.DataFrame, required_cols: list[str]) -> pd.DataFrame:
    for col in required_cols:
        if col not in df.columns:
            raise KeyError(f"Missing required column: {col}")
    clean = df.replace([np.inf, -np.inf], np.nan).dropna(subset=required_cols).copy()
    return clean


def make_linear_pipeline(feature_cols: list[str], model: str, alpha: float) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[("num", StandardScaler(), feature_cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    if model == "ridge":
        reg = Ridge(alpha=alpha, random_state=0)
    elif model == "elasticnet":
        reg = ElasticNet(alpha=alpha, l1_ratio=0.2, random_state=0, max_iter=20000)
    else:
        raise ValueError(model)
    return Pipeline([("pre", pre), ("reg", reg)])


def available_feature_groups(df: pd.DataFrame, include_viewpoint: bool) -> dict[str, list[str]]:
    encoding = [col for col in NUMERIC_KNOBS if col in df.columns]
    geometry = [col for col in GEOMETRY_FEATS if col in df.columns]
    # Guard: tex_bitrate_mbps would match this prefix and is part of the target.
    texture = sorted(col for col in df.columns
                     if col.startswith("tex_") and not col.endswith("_mbps"))
    viewpoint = [col for col in VIEWPOINT_FEATS if include_viewpoint and col in df.columns]
    return {
        "viewpoint": viewpoint,
        "encoding": encoding,
        "geometry": geometry,
        "texture": texture,
    }


def select_features(feature_groups: dict[str, list[str]], target_name: str, feature_mode: str) -> list[str]:
    encoding = feature_groups["encoding"]
    geometry = feature_groups["geometry"]
    texture = feature_groups["texture"]
    viewpoint = feature_groups["viewpoint"]

    if target_name == "quality":
        feature_map = {
            "full": viewpoint + encoding + geometry + texture,
            "no_viewpoint": encoding + geometry + texture,
            "no_texture": viewpoint + encoding + geometry,
            "controls_only": encoding + geometry,
        }
    elif target_name == "bitrate":
        feature_map = {
            "full": encoding + geometry + texture,
            "no_texture": encoding + geometry,
            "encoding_only": encoding,
        }
    else:
        raise ValueError(target_name)

    if feature_mode not in feature_map:
        raise ValueError(f"Unsupported feature mode '{feature_mode}' for target '{target_name}'")

    features = []
    seen = set()
    for feat in feature_map[feature_mode]:
        if feat not in seen:
            features.append(feat)
            seen.add(feat)
    if not features:
        raise ValueError(f"No features selected for target={target_name}, mode={feature_mode}")
    return features


def build_variant_specs(target_name: str, primary_model_name: str, variant_mode: str) -> list[VariantSpec]:
    if target_name == "quality":
        specs = [
            VariantSpec("full", primary_model_name, "full", "Primary quality model.", is_primary=True),
            VariantSpec(
                "no_viewpoint",
                primary_model_name,
                "no_viewpoint",
                "Ablation without viewpoint features.",
            ),
            VariantSpec(
                "no_texture",
                primary_model_name,
                "no_texture",
                "Ablation without texture features.",
            ),
            VariantSpec(
                "linear_ridge",
                "ridge",
                "full",
                "Linear baseline on the full quality feature set.",
            ),
        ]
        if variant_mode == "extended":
            specs.extend(
                [
                    VariantSpec(
                        "controls_only",
                        primary_model_name,
                        "controls_only",
                        "Quality model with only encoding and geometry features.",
                    ),
                    VariantSpec(
                        "elasticnet_full",
                        "elasticnet",
                        "full",
                        "ElasticNet baseline on the full quality feature set.",
                    ),
                ]
            )
    elif target_name == "bitrate":
        specs = [
            VariantSpec("full", primary_model_name, "full", "Primary bitrate model.", is_primary=True),
            VariantSpec(
                "no_texture",
                primary_model_name,
                "no_texture",
                "Ablation without texture features.",
            ),
            VariantSpec(
                "encoding_only",
                primary_model_name,
                "encoding_only",
                "Bitrate model using only encoding knobs.",
            ),
            VariantSpec(
                "linear_ridge",
                "ridge",
                "full",
                "Linear baseline on the full bitrate feature set.",
            ),
        ]
        if variant_mode == "extended":
            specs.append(
                VariantSpec(
                    "elasticnet_full",
                    "elasticnet",
                    "full",
                    "ElasticNet baseline on the full bitrate feature set.",
                )
            )
    else:
        raise ValueError(target_name)

    if variant_mode == "none":
        specs = [specs[0]]

    unique_specs = []
    seen = set()
    for spec in specs:
        key = (spec.model_name, spec.feature_mode)
        if key in seen:
            continue
        seen.add(key)
        unique_specs.append(spec)
    return unique_specs


def build_model(model_name: str, feature_cols: list[str], args: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    if model_name in {"ridge", "elasticnet"}:
        alpha = args.bitrate_alpha if args.current_target == "bitrate" else args.quality_alpha
        model = make_linear_pipeline(feature_cols, model=model_name, alpha=alpha)
        config = {"model_type": model_name, "alpha": float(alpha)}
        return model, config

    if model_name != "lgbm":
        raise ValueError(model_name)
    if not HAS_LGB:
        raise RuntimeError("lightgbm not installed. Install it or use ridge/elasticnet.")

    kwargs = dict(
        n_estimators=args.lgb_n_estimators,
        learning_rate=args.lgb_lr,
        num_leaves=args.lgb_num_leaves,
        max_depth=args.lgb_max_depth,
        subsample=args.lgb_subsample,
        colsample_bytree=args.lgb_colsample_bytree,
        random_state=args.seed,
        n_jobs=-1,
        verbose=-1,
    )
    monotone = None
    if not args.no_monotone:
        # Bitrate rises with every knob the same way quality does except that it
        # rises with resolution and falls with crf, so one table covers both.
        monotone = [MONOTONE_DIRECTION.get(c, 0) for c in feature_cols]
        if any(monotone):
            kwargs["monotone_constraints"] = monotone
        else:
            monotone = None

    model = lgb.LGBMRegressor(**kwargs)
    config = {
        "model_type": "lgbm",
        "n_estimators": int(args.lgb_n_estimators),
        "learning_rate": float(args.lgb_lr),
        "num_leaves": int(args.lgb_num_leaves),
        "max_depth": int(args.lgb_max_depth),
        "subsample": float(args.lgb_subsample),
        "colsample_bytree": float(args.lgb_colsample_bytree),
        "monotone_constraints": monotone,
    }
    return model, config


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    abs_err = np.abs(err)
    eps = 1e-8

    metrics = {
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(np.square(err)))),
        "median_ae": float(np.median(abs_err)),
        "p90_ae": float(np.quantile(abs_err, 0.90)),
        "max_ae": float(np.max(abs_err)),
        "mape_pct": float(np.mean(abs_err / np.maximum(np.abs(y_true), eps)) * 100.0),
        "smape_pct": float(
            np.mean((2.0 * abs_err) / np.maximum(np.abs(y_true) + np.abs(y_pred), eps)) * 100.0
        ),
    }
    if len(y_true) > 1:
        try:
            metrics["r2"] = float(r2_score(y_true, y_pred))
        except Exception:
            metrics["r2"] = float("nan")
        corr = np.corrcoef(y_true, y_pred)[0, 1]
        metrics["pearson_r"] = float(corr) if np.isfinite(corr) else float("nan")
    else:
        metrics["r2"] = float("nan")
        metrics["pearson_r"] = float("nan")
    return metrics


def extract_importance(payload: dict[str, Any]) -> pd.DataFrame:
    if "pipeline" in payload:
        pipeline = payload["pipeline"]
        pre = pipeline.named_steps["pre"]
        reg = pipeline.named_steps["reg"]
        if not hasattr(reg, "coef_"):
            return pd.DataFrame(columns=["feature", "importance", "signed_weight"])
        feature_names = list(pre.get_feature_names_out())
        weights = np.asarray(reg.coef_, dtype=np.float64).reshape(-1)
        imp_df = pd.DataFrame(
            {
                "feature": feature_names,
                "importance": np.abs(weights),
                "signed_weight": weights,
            }
        )
    elif "model" in payload:
        model = payload["model"]
        if not hasattr(model, "feature_importances_"):
            return pd.DataFrame(columns=["feature", "importance"])
        imp_df = pd.DataFrame(
            {
                "feature": payload["features"],
                "importance": np.asarray(model.feature_importances_, dtype=np.float64),
            }
        )
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    return imp_df.sort_values("importance", ascending=False).reset_index(drop=True)


def train_one_variant(
    *,
    args: argparse.Namespace,
    target_name: str,
    target_col: str,
    target_transform: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_groups: dict[str, list[str]],
    spec: VariantSpec,
    out_dir: Path,
) -> dict[str, Any]:
    feature_cols = select_features(feature_groups, target_name, spec.feature_mode)
    usable_cols = feature_cols + [target_col]
    train_used = clean_table(train_df, usable_cols)
    test_used = clean_table(test_df, usable_cols)
    if train_used.empty or test_used.empty:
        raise RuntimeError(
            f"Variant '{spec.name}' for target '{target_name}' has no usable rows after cleaning. "
            "Check split size and missing values."
        )

    y_train_raw = train_used[target_col].to_numpy(dtype=np.float32)
    y_test_raw = test_used[target_col].to_numpy(dtype=np.float32)

    if target_transform == "log1p":
        y_train_model = np.log1p(y_train_raw)
    elif target_transform == "identity":
        y_train_model = y_train_raw
    else:
        raise ValueError(target_transform)

    args.current_target = target_name
    estimator, model_config = build_model(spec.model_name, feature_cols, args)

    if spec.model_name in {"ridge", "elasticnet"}:
        estimator.fit(train_used, y_train_model)
        pred_model = estimator.predict(test_used)
        payload = {
            "pipeline": estimator,
            "features": feature_cols,
        }
    else:
        estimator.fit(train_used[feature_cols], y_train_model)
        pred_model = estimator.predict(test_used[feature_cols])
        payload = {
            "model": estimator,
            "features": feature_cols,
        }

    pred_model = np.asarray(pred_model, dtype=np.float64)
    if target_transform == "log1p":
        pred_raw = np.clip(np.expm1(pred_model), 0.0, None)
    else:
        pred_raw = pred_model

    metrics = compute_regression_metrics(y_test_raw, pred_raw)
    if target_transform == "log1p":
        metrics.update(
            {
                "mae_log": float(np.mean(np.abs(np.log1p(y_test_raw) - pred_model))),
                "rmse_log": float(
                    np.sqrt(np.mean(np.square(np.log1p(y_test_raw).astype(np.float64) - pred_model)))
                ),
            }
        )

    model_dir = out_dir / "variants" / f"{target_name}__{spec.name}"
    model_dir.mkdir(parents=True, exist_ok=True)

    target_label = "log1p(bitrate_mbps)" if target_transform == "log1p" else target_col
    design = {
        "variant_name": spec.name,
        "target_name": target_name,
        "description": spec.description,
        "model_name": spec.model_name,
        "feature_mode": spec.feature_mode,
        "feature_count": len(feature_cols),
        "feature_groups_used": {
            group_name: [feat for feat in feats if feat in feature_cols]
            for group_name, feats in feature_groups.items()
        },
        "features": feature_cols,
        "target": target_label,
        "model_config": model_config,
        "train_rows": int(len(train_used)),
        "test_rows": int(len(test_used)),
        "split_mode": args.split_mode,
        "seed": int(args.seed),
        "test_size": float(args.test_size),
        "is_primary": spec.is_primary,
    }

    payload.update(
        {
            "target": target_label,
            "target_name": target_name,
            "variant_name": spec.name,
            "feature_mode": spec.feature_mode,
            "model_name": spec.model_name,
            "design": design,
        }
    )

    model_path = model_dir / "model.joblib"
    joblib.dump(payload, model_path)

    pred_df = test_used.copy()
    pred_col = f"{target_name}_pred"
    pred_df[pred_col] = pred_raw
    pred_df[f"{target_name}_error"] = pred_df[pred_col] - pred_df[target_col]
    if target_transform == "log1p":
        pred_df[f"{target_name}_pred_log1p"] = pred_model
    pred_df.to_csv(model_dir / "predictions.csv", index=False)

    importance_df = extract_importance(payload)
    if not importance_df.empty:
        importance_df.to_csv(model_dir / "feature_importance.csv", index=False)

    metrics_with_meta = {
        **metrics,
        "variant_name": spec.name,
        "target_name": target_name,
        "model_name": spec.model_name,
        "feature_mode": spec.feature_mode,
        "feature_count": len(feature_cols),
        "train_rows": int(len(train_used)),
        "test_rows": int(len(test_used)),
        "is_primary": bool(spec.is_primary),
    }
    (model_dir / "metrics.json").write_text(json.dumps(to_jsonable(metrics_with_meta), indent=2))
    (model_dir / "design.json").write_text(json.dumps(to_jsonable(design), indent=2))

    return {
        "variant_name": spec.name,
        "target_name": target_name,
        "description": spec.description,
        "model_name": spec.model_name,
        "feature_mode": spec.feature_mode,
        "features": feature_cols,
        "metrics": metrics_with_meta,
        "model_path": model_path,
        "predictions_path": model_dir / "predictions.csv",
        "metrics_path": model_dir / "metrics.json",
        "design_path": model_dir / "design.json",
        "importance_path": model_dir / "feature_importance.csv",
        "is_primary": spec.is_primary,
    }


def write_report(
    out_dir: Path,
    manifest: dict[str, Any],
    quality_results: list[dict[str, Any]],
    bitrate_results: list[dict[str, Any]],
) -> None:
    quality_rows = [
        [
            item["variant_name"],
            item["model_name"],
            item["feature_mode"],
            item["metrics"]["mae"],
            item["metrics"]["rmse"],
            item["metrics"]["r2"],
            item["metrics"]["smape_pct"],
        ]
        for item in sorted(quality_results, key=lambda x: x["metrics"]["mae"])
    ]
    bitrate_rows = [
        [
            item["variant_name"],
            item["model_name"],
            item["feature_mode"],
            item["metrics"]["mae"],
            item["metrics"]["rmse"],
            item["metrics"]["r2"],
            item["metrics"]["smape_pct"],
        ]
        for item in sorted(bitrate_results, key=lambda x: x["metrics"]["mae"])
    ]

    primary_quality = next(item for item in quality_results if item["is_primary"])
    primary_bitrate = next(item for item in bitrate_results if item["is_primary"])

    lines = [
        "# Training Report",
        "",
        "## Experiment Setup",
        f"- Created at: {manifest['created_at_utc']}",
        f"- Split mode: `{manifest['split_mode']}`",
        f"- Seed: `{manifest['seed']}`",
        f"- Test size: `{manifest['test_size']}`",
        "",
        "## Primary Model Design",
        "",
        f"Quality primary model: `{primary_quality['model_name']}` with `{primary_quality['feature_mode']}` features "
        f"({len(primary_quality['features'])} inputs).",
        "",
        f"Bitrate primary model: `{primary_bitrate['model_name']}` with `{primary_bitrate['feature_mode']}` features "
        f"({len(primary_bitrate['features'])} inputs).",
        "",
        "### Quality Feature Groups",
        json.dumps(manifest["feature_groups"]["quality"], indent=2),
        "",
        "### Bitrate Feature Groups",
        json.dumps(manifest["feature_groups"]["bitrate"], indent=2),
        "",
        "## Quality Variant Performance",
        "",
        format_markdown_table(
            ["Variant", "Model", "Features", "MAE", "RMSE", "R2", "sMAPE%"],
            quality_rows,
        ),
        "",
        "## Bitrate Variant Performance",
        "",
        format_markdown_table(
            ["Variant", "Model", "Features", "MAE", "RMSE", "R2", "sMAPE%"],
            bitrate_rows,
        ),
        "",
    ]
    (out_dir / "training_report.md").write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality_csv", type=str, required=True)
    ap.add_argument("--bitrate_csv", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--split_mode", choices=["group_frame", "random"], default="group_frame")
    ap.add_argument(
        "--variant_mode",
        choices=["none", "default", "extended"],
        default="default",
        help="Which standard comparison variants to train.",
    )

    ap.add_argument("--bitrate_model", type=str, default="lgbm", choices=["ridge", "elasticnet", "lgbm"])
    ap.add_argument("--quality_model", type=str, default="lgbm", choices=["ridge", "elasticnet", "lgbm"])
    ap.add_argument("--bitrate_alpha", type=float, default=1.0)
    ap.add_argument("--quality_alpha", type=float, default=1.0)

    ap.add_argument("--lgb_num_leaves", type=int, default=15)
    ap.add_argument("--lgb_max_depth", type=int, default=5)
    ap.add_argument("--lgb_n_estimators", type=int, default=150)
    ap.add_argument("--lgb_lr", type=float, default=0.05)
    ap.add_argument("--lgb_subsample", type=float, default=0.9)
    ap.add_argument("--lgb_colsample_bytree", type=float, default=0.9)
    ap.add_argument("--no_refit_full", action="store_true",
                    help="Ship the split-fitted model instead of refitting the "
                         "primary models on every row before saving.")
    ap.add_argument("--no_monotone", action="store_true",
                    help="Disable monotone constraints on resolution/crf/qp. "
                         "Measured cost of disabling: 3.9%% of adjacent rep pairs "
                         "become non-monotonic (e.g. quality rising with crf).")

    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = out_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    df_q = pd.read_csv(args.quality_csv)
    df_b = pd.read_csv(args.bitrate_csv)

    df_q = clean_table(df_q, ["quality"])
    df_b = clean_table(df_b, ["bitrate_mbps"])

    q_feature_groups = available_feature_groups(df_q, include_viewpoint=True)
    b_feature_groups = available_feature_groups(df_b, include_viewpoint=False)

    q_train, q_test = split_dataframe(df_q, test_size=args.test_size, seed=args.seed, split_mode=args.split_mode)
    b_train, b_test = split_dataframe(df_b, test_size=args.test_size, seed=args.seed, split_mode=args.split_mode)

    q_train_path = splits_dir / "quality_train.csv"
    q_test_path = splits_dir / "quality_test.csv"
    b_train_path = splits_dir / "bitrate_train.csv"
    b_test_path = splits_dir / "bitrate_test.csv"
    q_train.to_csv(q_train_path, index=False)
    q_test.to_csv(q_test_path, index=False)
    b_train.to_csv(b_train_path, index=False)
    b_test.to_csv(b_test_path, index=False)

    quality_specs = build_variant_specs("quality", args.quality_model, args.variant_mode)
    bitrate_specs = build_variant_specs("bitrate", args.bitrate_model, args.variant_mode)

    quality_results = []
    for spec in quality_specs:
        quality_results.append(
            train_one_variant(
                args=args,
                target_name="quality",
                target_col="quality",
                target_transform="identity",
                train_df=q_train,
                test_df=q_test,
                feature_groups=q_feature_groups,
                spec=spec,
                out_dir=out_dir,
            )
        )

    bitrate_results = []
    for spec in bitrate_specs:
        bitrate_results.append(
            train_one_variant(
                args=args,
                target_name="bitrate",
                target_col="bitrate_mbps",
                target_transform="log1p",
                train_df=b_train,
                test_df=b_test,
                feature_groups=b_feature_groups,
                spec=spec,
                out_dir=out_dir,
            )
        )

    primary_quality = next(item for item in quality_results if item["is_primary"])
    primary_bitrate = next(item for item in bitrate_results if item["is_primary"])

    primary_quality_payload = joblib.load(primary_quality["model_path"])
    primary_bitrate_payload = joblib.load(primary_bitrate["model_path"])

    # The metrics above come from the held-out split, but the model that ships
    # should see every row: the ladder serves exactly these objects, so there is
    # no unseen-content case to hold data back for. Refit on the full table.
    if not args.no_refit_full:
        for payload, df, target_col, transform in (
            (primary_quality_payload, df_q, "quality", "identity"),
            (primary_bitrate_payload, df_b, "bitrate_mbps", "log1p"),
        ):
            cols = list(payload["features"])
            full = clean_table(df, cols + [target_col])
            y = full[target_col].to_numpy(dtype=np.float64)
            if transform == "log1p":
                y = np.log1p(y)
            payload["model"].fit(full[cols], y)
            payload["refit_on_full_data"] = True
            payload["refit_rows"] = int(len(full))
        print(f"[Refit] primary models refit on the full tables "
              f"(quality={primary_quality_payload['refit_rows']}, "
              f"bitrate={primary_bitrate_payload['refit_rows']} rows)")

    joblib.dump(primary_quality_payload, out_dir / "quality_model.joblib")
    joblib.dump(primary_bitrate_payload, out_dir / "bitrate_model.joblib")

    quality_metrics_df = pd.DataFrame([item["metrics"] for item in quality_results]).sort_values("mae")
    bitrate_metrics_df = pd.DataFrame([item["metrics"] for item in bitrate_results]).sort_values("mae")
    quality_metrics_df.to_csv(out_dir / "quality_variant_metrics.csv", index=False)
    bitrate_metrics_df.to_csv(out_dir / "bitrate_variant_metrics.csv", index=False)

    meta = {
        "bitrate_features": primary_bitrate["features"],
        "quality_features": primary_quality["features"],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_mode": args.split_mode,
        "seed": int(args.seed),
        "test_size": float(args.test_size),
        "variant_mode": args.variant_mode,
        "feature_groups": {
            "quality": q_feature_groups,
            "bitrate": b_feature_groups,
        },
        "splits": {
            "quality_train_csv": str(q_train_path),
            "quality_test_csv": str(q_test_path),
            "bitrate_train_csv": str(b_train_path),
            "bitrate_test_csv": str(b_test_path),
        },
        "primary_models": {
            "quality": str(out_dir / "quality_model.joblib"),
            "bitrate": str(out_dir / "bitrate_model.joblib"),
        },
        "variant_metrics": {
            "quality_csv": str(out_dir / "quality_variant_metrics.csv"),
            "bitrate_csv": str(out_dir / "bitrate_variant_metrics.csv"),
        },
        "variants": {
            "quality": [
                {
                    "variant_name": item["variant_name"],
                    "description": item["description"],
                    "model_name": item["model_name"],
                    "feature_mode": item["feature_mode"],
                    "features": item["features"],
                    "model_path": str(item["model_path"]),
                    "predictions_path": str(item["predictions_path"]),
                    "metrics_path": str(item["metrics_path"]),
                    "design_path": str(item["design_path"]),
                    "importance_path": str(item["importance_path"]),
                    "is_primary": bool(item["is_primary"]),
                }
                for item in quality_results
            ],
            "bitrate": [
                {
                    "variant_name": item["variant_name"],
                    "description": item["description"],
                    "model_name": item["model_name"],
                    "feature_mode": item["feature_mode"],
                    "features": item["features"],
                    "model_path": str(item["model_path"]),
                    "predictions_path": str(item["predictions_path"]),
                    "metrics_path": str(item["metrics_path"]),
                    "design_path": str(item["design_path"]),
                    "importance_path": str(item["importance_path"]),
                    "is_primary": bool(item["is_primary"]),
                }
                for item in bitrate_results
            ],
        },
    }
    (out_dir / "experiment_manifest.json").write_text(json.dumps(to_jsonable(manifest), indent=2))
    write_report(out_dir, manifest, quality_results, bitrate_results)

    print(f"[Quality] best MAE={quality_metrics_df.iloc[0]['mae']:.4f} with {quality_metrics_df.iloc[0]['variant_name']}")
    print(f"[Bitrate] best MAE={bitrate_metrics_df.iloc[0]['mae']:.4f} with {bitrate_metrics_df.iloc[0]['variant_name']}")
    print(f"Saved experiment artifacts to: {out_dir}")


if __name__ == "__main__":
    main()
