"""Summarize supplied 30-frame NeVo/ReRF runs without entering the user study.

The report consumes the compressed ``rerf/`` bitstream and the sibling
``render_360_rerf_30/`` RGB/depth renders.  If per-viewport importance matrices
from ``orbitnevo.importance_cdf`` are supplied, it additionally reports NeVo's
viewpoint reward under both oracle and mismatched predicted viewports.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from baselines.NeVo.nevo.cdf import PAPER_THRESHOLD
from baselines.NeVo.nevo.viewpoint_reward import summarize_reward_matrix


FRAME_LIMIT = 30
FPS = 30
DEFAULT_RUN_ROOT = Path("datasets/nevo_runs")
DEFAULT_RENDER_DIR = "render_360_rerf_30"
_OBJECT_NAME = re.compile(r"^g_(.+)$")


def _object_name(directory: Path) -> str:
    matched = _OBJECT_NAME.match(directory.name)
    if not matched:
        raise ValueError(f"NeVo run directory must be named g_<object>: {directory}")
    return matched.group(1)


def _numbered_files(directory: Path, suffix: str) -> list[Path]:
    result = []
    for index in range(FRAME_LIMIT):
        path = directory / f"{index:03d}{suffix}"
        if not path.is_file():
            raise ValueError(f"missing NeVo frame: {path}")
        result.append(path)
    return result


def _frame_payloads(rerf_dir: Path, frame: int) -> list[Path]:
    patterns = (
        f"header_{frame}.json",
        f"mask_{frame}.rerf",
        f"feature_{frame}_*.rerf*",
        f"deform_{frame}.npy",
        f"deform_mask_{frame}.rerf",
        f"pca_m_{frame}.npy",
    )
    paths: set[Path] = set()
    for pattern in patterns:
        paths.update(path for path in rerf_dir.glob(pattern) if path.is_file())
    if not any(path.name.startswith(f"feature_{frame}_") for path in paths):
        raise ValueError(f"{rerf_dir} has no encoded feature payload for frame {frame}")
    return sorted(paths)


def _last_psnr(path: Path) -> float | None:
    if not path.is_file():
        return None
    matches = re.findall(r"/PSNR:\s*([0-9]+(?:\.[0-9]+)?)", path.read_text(
        encoding="utf-8", errors="replace"))
    return float(matches[-1]) if matches else None


def _importance_paths(root: Path | None, name: str) -> list[Path]:
    if root is None:
        return []
    candidates = (root / name, root / f"g_{name}", root)
    for directory in candidates:
        paths = sorted(directory.glob("scores_*.npy"))
        if paths:
            return paths[:FRAME_LIMIT]
    return []


def _viewpoint_summary(paths: list[Path], threshold: float) -> dict | None:
    if not paths:
        return None
    rows = [summarize_reward_matrix(np.load(path, allow_pickle=False),
                                    threshold=threshold) for path in paths]
    keys = (
        "mean_selected_fraction",
        "oracle_mean_reward",
        "cross_view_mean_reward",
        "cross_view_p05_reward",
        "cross_view_worst_reward",
    )
    return {
        "frames": len(rows),
        "threshold": float(threshold),
        "policy": "predicted-viewport blocks rewarded by actual-viewport neural visibility",
        **{key: float(np.mean([row[key] for row in rows])) for key in keys},
    }


def summarize_object(run_dir: Path, *, render_subdir: str = DEFAULT_RENDER_DIR,
                     importance_root: Path | None = None,
                     threshold: float = PAPER_THRESHOLD) -> dict:
    run_dir = Path(run_dir)
    name = _object_name(run_dir)
    render_dir = run_dir / render_subdir
    rgb = _numbered_files(render_dir, ".jpg")
    depth = _numbered_files(render_dir, "_depth.jpg")
    rerf_dir = run_dir / "rerf"
    if not rerf_dir.is_dir():
        raise ValueError(f"missing compressed ReRF stream: {rerf_dir}")

    frame_bytes = [sum(path.stat().st_size for path in _frame_payloads(rerf_dir, frame))
                   for frame in range(FRAME_LIMIT)]
    startup_paths = [rerf_dir / name for name in ("model_kwargs.json", "rgb_net.tar")]
    missing_startup = [path for path in startup_paths if not path.is_file()]
    if missing_startup:
        raise ValueError(f"missing ReRF startup payload: {missing_startup[0]}")
    startup_bytes = sum(path.stat().st_size for path in startup_paths)
    psnr = [_last_psnr(run_dir / f"log_fine_{frame}.txt")
            for frame in range(FRAME_LIMIT)]
    known_psnr = [value for value in psnr if value is not None]
    encoded_bytes = startup_bytes + sum(frame_bytes)
    return {
        "object": name,
        "frames": FRAME_LIMIT,
        "encodedBytes": encoded_bytes,
        "encodedMbps": encoded_bytes * 8 / 1_000_000,
        "startupBytes": startup_bytes,
        "meanFrameBytes": float(np.mean(frame_bytes)),
        "frameBytes": frame_bytes,
        "renderRgbBytes": sum(path.stat().st_size for path in rgb),
        "renderDepthBytes": sum(path.stat().st_size for path in depth),
        "meanTrainingPsnrDb": float(np.mean(known_psnr)) if known_psnr else None,
        "viewpointReward": _viewpoint_summary(
            _importance_paths(importance_root, name), threshold),
    }


def summarize(run_root: Path, objects: set[str] | None = None, *,
              render_subdir: str = DEFAULT_RENDER_DIR,
              importance_root: Path | None = None,
              threshold: float = PAPER_THRESHOLD) -> dict:
    run_root = Path(run_root)
    runs = sorted(path for path in run_root.glob("g_*") if path.is_dir())
    available = {_object_name(path): path for path in runs}
    requested = objects or set(available)
    missing = requested - set(available)
    if missing:
        raise ValueError(f"unknown NeVo objects: {', '.join(sorted(missing))}")
    selected = [summarize_object(available[name], render_subdir=render_subdir,
                                 importance_root=importance_root, threshold=threshold)
                for name in sorted(requested)]
    if not selected:
        raise ValueError(f"no g_<object> NeVo runs under {run_root}")
    encoded_bytes = sum(row["encodedBytes"] for row in selected)
    rewards = [row["viewpointReward"] for row in selected if row["viewpointReward"]]
    return {
        "schemaVersion": 1,
        "baseline": "NeVo",
        "representation": "ReRF neural feature voxels",
        "evaluation": "offline-only",
        "frames": FRAME_LIMIT,
        "fps": FPS,
        "durationSeconds": FRAME_LIMIT / FPS,
        "runRoot": str(run_root),
        "objects": selected,
        "scene": {
            "objectCount": len(selected),
            "encodedBytes": encoded_bytes,
            "encodedMbps": encoded_bytes * 8 / 1_000_000,
        },
        "viewpointAware": {
            "implemented": True,
            "threshold": float(threshold),
            "objectsWithImportanceScores": len(rewards),
            "reward": "actual neural-visibility importance retained by predicted selection",
            "meanCrossViewReward": (float(np.mean([
                row["cross_view_mean_reward"] for row in rewards])) if rewards else None),
        },
    }


def write_report(report: dict, output_dir: Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "nevo_offline_30frames.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    fields = (
        "object", "frames", "encodedBytes", "encodedMbps", "startupBytes",
        "meanFrameBytes", "renderRgbBytes", "renderDepthBytes", "meanTrainingPsnrDb",
    )
    with (output_dir / "nevo_offline_30frames.csv").open(
            "w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in report["objects"])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--render-subdir", default=DEFAULT_RENDER_DIR)
    parser.add_argument("--importance-root", type=Path,
                        help="optional object directories containing scores_<frame>.npy")
    parser.add_argument("--threshold", type=float, default=PAPER_THRESHOLD)
    parser.add_argument("--objects", nargs="+")
    parser.add_argument("--output-dir", type=Path, default=Path("results/nevo-offline"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = summarize(args.run_root, set(args.objects) if args.objects else None,
                       render_subdir=args.render_subdir,
                       importance_root=args.importance_root,
                       threshold=args.threshold)
    write_report(report, args.output_dir)
    print(f"wrote {args.output_dir / 'nevo_offline_30frames.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
