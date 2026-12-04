#!/usr/bin/env python3
"""Score and plot Quest 6DoF viewport-prediction traces."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


FEATURES = ("x", "y", "z", "yaw", "pitch", "roll")
POSITION = ("x", "y", "z")
ROTATION = ("yaw", "pitch", "roll")
ANGULAR = set(ROTATION)
UNIT = {name: ("m" if name in POSITION else "deg") for name in FEATURES}


@dataclass
class Trace:
    name: str
    t: np.ndarray
    actual: dict[str, np.ndarray]
    predicted: dict[str, np.ndarray]

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0]) if self.t.size else 0.0


def shortest_arc(degrees: np.ndarray) -> np.ndarray:
    return (degrees + 180.0) % 360.0 - 180.0


def prediction_error(
    name: str, actual: np.ndarray, predicted: np.ndarray
) -> np.ndarray:
    difference = actual - predicted
    return shortest_arc(difference) if name in ANGULAR else difference


def read_trace(path: Path, streaming_only: bool) -> Trace:
    times: list[float] = []
    actual: dict[str, list[float]] = {name: [] for name in FEATURES}
    predicted: dict[str, list[float]] = {name: [] for name in FEATURES}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if streaming_only and row.get("streaming") != "1":
                continue
            times.append(float(row["t_s"]))
            valid = row.get("pred_valid") == "1"
            for name in FEATURES:
                actual[name].append(float(row[name]))
                value = row.get(f"pred_{name}") or ""
                predicted[name].append(float(value) if valid and value else math.nan)
    if not times:
        raise SystemExit(f"{path}: no rows (try dropping --streaming-only)")
    return Trace(
        name=path.stem,
        t=np.asarray(times, dtype=float),
        actual={name: np.asarray(values, dtype=float) for name, values in actual.items()},
        predicted={
            name: np.asarray(values, dtype=float) for name, values in predicted.items()
        },
    )


def accuracy_rows(
    traces: list[Trace],
) -> list[tuple[str, int, float, float, float]]:
    rows = []
    for name in FEATURES:
        residuals = np.concatenate(
            [prediction_error(name, trace.actual[name], trace.predicted[name]) for trace in traces]
        )
        residuals = residuals[np.isfinite(residuals)]
        if residuals.size == 0:
            rows.append((name, 0, math.nan, math.nan, math.nan))
            continue
        rows.append(
            (
                name,
                int(residuals.size),
                float(np.mean(np.abs(residuals))),
                float(np.sqrt(np.mean(np.square(residuals)))),
                float(np.percentile(np.abs(residuals), 95)),
            )
        )
    return rows


def print_accuracy(rows, traces: list[Trace]) -> None:
    duration = sum(trace.duration for trace in traces)
    print(f"\n{len(traces)} trace(s), {duration:.1f} s of viewport data")
    print(f"{'feature':<8}{'unit':<6}{'n':>8}{'MAE':>10}{'RMSE':>10}{'P95':>10}")
    print("-" * 52)
    for name, count, mae, rmse, p95 in rows:
        print(f"{name:<8}{UNIT[name]:<6}{count:>8}{mae:>10.4f}{rmse:>10.4f}{p95:>10.4f}")
    print()


def write_summary(path: Path, rows, traces: list[Trace]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    finite = lambda value: value if math.isfinite(value) else None
    payload = {
        "traceCount": len(traces),
        "durationSec": sum(trace.duration for trace in traces),
        "features": {
            name: {
                "unit": UNIT[name],
                "n": count,
                "mae": finite(mae),
                "rmse": finite(rmse),
                "p95": finite(p95),
            }
            for name, count, mae, rmse, p95 in rows
        },
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def configure_plotting(dark: bool):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if dark:
        plt.style.use("dark_background")
    plt.rcParams.update(
        {
            "figure.dpi": 180,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )
    return plt


def display_pair(
    name: str, actual: np.ndarray, predicted: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if name not in ANGULAR:
        return actual, predicted
    continuous = np.degrees(np.unwrap(np.radians(actual)))
    residual = shortest_arc(actual - predicted)
    return continuous, continuous - residual


def save_figure(figure, path: Path) -> None:
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    figure.savefig(temporary, bbox_inches="tight")
    temporary.replace(path)


def plot_tracking(plt, trace: Trace, output: Path) -> Path:
    figure, axes = plt.subplots(3, 2, figsize=(11, 7), sharex=True)
    for index, name in enumerate(FEATURES):
        axis = axes[index % 3][index // 3]
        actual, predicted = display_pair(
            name, trace.actual[name], trace.predicted[name]
        )
        axis.plot(trace.t, actual, linewidth=2.4, alpha=0.55, label="actual")
        axis.plot(trace.t, predicted, linewidth=1.2, label="predicted")
        axis.set_ylabel(f"{name} ({UNIT[name]})")
    for axis in axes[2]:
        axis.set_xlabel("time (s)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.suptitle(f"Viewport tracking — {trace.name}", y=0.99)
    figure.legend(
        handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.96)
    )
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    path = output / "viewport_tracking.png"
    save_figure(figure, path)
    plt.close(figure)
    return path


def plot_error_cdf(plt, traces: list[Trace], output: Path) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, group, unit in ((axes[0], POSITION, "m"), (axes[1], ROTATION, "deg")):
        for name in group:
            residuals = np.concatenate(
                [
                    prediction_error(name, trace.actual[name], trace.predicted[name])
                    for trace in traces
                ]
            )
            residuals = np.abs(residuals[np.isfinite(residuals)])
            if residuals.size == 0:
                continue
            ordered = np.sort(residuals)
            axis.plot(
                ordered,
                np.arange(1, ordered.size + 1) / ordered.size,
                label=name,
            )
        axis.set_xlabel(f"absolute prediction error ({unit})")
        axis.set_ylabel("fraction of samples")
        axis.set_ylim(0, 1)
        axis.legend(loc="lower right")
    figure.suptitle("Prediction error distribution")
    figure.tight_layout()
    path = output / "viewport_error_cdf.png"
    save_figure(figure, path)
    plt.close(figure)
    return path


def plot_trajectory(plt, traces: list[Trace], output: Path) -> Path:
    figure, axis = plt.subplots(figsize=(6, 6))
    for trace in traces:
        axis.plot(trace.actual["x"], trace.actual["z"], label=trace.name)
    axis.set_xlabel("x (m)")
    axis.set_ylabel("z (m)")
    axis.set_aspect("equal", adjustable="datalim")
    if len(traces) > 1:
        axis.legend(loc="best")
    axis.set_title("Viewport trajectory (top-down)")
    figure.tight_layout()
    path = output / "viewport_trajectory.png"
    save_figure(figure, path)
    plt.close(figure)
    return path


def resolve_paths(entries: list[Path]) -> list[Path]:
    paths: list[Path] = []
    for entry in entries:
        if entry.is_dir():
            paths.extend(sorted(entry.glob("viewport_*.csv")))
        else:
            paths.append(entry)
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "traces", nargs="+", type=Path, help="trace CSVs or directories containing them"
    )
    parser.add_argument("--out", type=Path, default=Path("results/viewport"))
    parser.add_argument("--streaming-only", action="store_true")
    parser.add_argument("--dark", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--summary-json", type=Path, help="write machine-readable accuracy metrics"
    )
    args = parser.parse_args()

    paths = resolve_paths(args.traces)
    if not paths:
        raise SystemExit("no viewport_*.csv files found")
    traces = [read_trace(path, args.streaming_only) for path in paths]
    rows = accuracy_rows(traces)
    print_accuracy(rows, traces)
    if args.summary_json:
        write_summary(args.summary_json, rows, traces)
    if args.no_plots:
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    plt = configure_plotting(args.dark)
    written = (
        plot_tracking(plt, traces[0], args.out),
        plot_error_cdf(plt, traces, args.out),
        plot_trajectory(plt, traces, args.out),
    )
    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
