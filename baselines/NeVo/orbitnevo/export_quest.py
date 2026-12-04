"""Export the supplied ReRF renders to NeVo's basic Quest playback format.

Quest cannot execute ReRF's CUDA ray marcher or its Python 3.8 entropy decoder.
For the bounded offline path, this exporter turns evenly spaced ReRF yaw renders
into cropped transparent sprites and retains the real ReRF bitstream byte count
in the catalog. Unity streams the yaw nearest the predicted headset position
and billboards that view toward the live stereo camera. This preserves scene
placement and removes the single-view front/back error, but is explicitly a
multi-view 2.5D approximation rather than a mobile NeRF implementation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from baselines.NeVo.orbitnevo.offline_evaluation import (
    DEFAULT_RUN_ROOT,
    FPS,
    FRAME_LIMIT,
    _frame_payloads,
    _object_name,
)


QUEST_FORMAT_VERSION = 2
DEFAULT_VIEW_COUNT = 8
DEFAULT_MULTIVIEW_RENDER_DIR = "render_views_rerf_30x8"
BACKGROUND_DEPTH = 250
SOURCE_FINGERPRINT_ALGORITHM = "sha256-tree-v1"


def source_fingerprint(run_dir: Path) -> dict:
    """Return a portable content identity for a trained compressed ReRF run."""
    run_dir = Path(run_dir)
    candidates = [run_dir / "config.py"]
    candidates.extend(sorted(path for path in (run_dir / "rerf").rglob("*")
                             if path.is_file()))
    files = [path for path in candidates if path.is_file()]
    if not (run_dir / "config.py").is_file() or not (run_dir / "rerf").is_dir():
        raise FileNotFoundError(f"incomplete compressed NeVo run: {run_dir}")
    digest = hashlib.sha256()
    total_bytes = 0
    for path in files:
        relative = path.relative_to(run_dir).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        size = path.stat().st_size
        total_bytes += size
        digest.update(size.to_bytes(8, "big"))
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return {
        "algorithm": SOURCE_FINGERPRINT_ALGORITHM,
        "sha256": digest.hexdigest(),
        "files": len(files),
        "bytes": total_bytes,
    }


def _load_corpus(corpus_root: Path, name: str) -> dict:
    path = Path(corpus_root) / name / "nevo_corpus.json"
    if not path.is_file():
        raise ValueError(f"missing NeVo corpus placement metadata: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("object") != name:
        raise ValueError(f"{path} describes {payload.get('object')!r}, expected {name!r}")
    return payload


def _render_index(frame: int, view: int, view_count: int) -> int:
    return frame * view_count + view


def _union_crop(render_dir: Path, pad_fraction: float,
                view_count: int) -> tuple[int, int, int, int]:
    top = left = None
    bottom = right = None
    width = height = 0
    for index in range(FRAME_LIMIT * view_count):
        depth = np.asarray(Image.open(render_dir / f"{index:03d}_depth.jpg").convert("L"))
        height, width = depth.shape
        rows, columns = np.nonzero(depth < BACKGROUND_DEPTH)
        if rows.size == 0:
            continue
        top = int(rows.min()) if top is None else min(top, int(rows.min()))
        bottom = int(rows.max()) if bottom is None else max(bottom, int(rows.max()))
        left = int(columns.min()) if left is None else min(left, int(columns.min()))
        right = int(columns.max()) if right is None else max(right, int(columns.max()))
    if top is None:
        raise ValueError(f"no foreground depth pixels in {render_dir}")
    margin_y = max(2, round((bottom - top + 1) * pad_fraction))
    margin_x = max(2, round((right - left + 1) * pad_fraction))
    return (max(0, left - margin_x), max(0, top - margin_y),
            min(width, right + margin_x + 1), min(height, bottom + margin_y + 1))


def _export_sprite(rgb_path: Path, depth_path: Path, target: Path,
                   crop: tuple[int, int, int, int], max_height: int) -> tuple[int, int]:
    rgb = np.asarray(Image.open(rgb_path).convert("RGB").crop(crop))
    depth = np.asarray(Image.open(depth_path).convert("L").crop(crop))
    # JPEG depth has a small ringing halo around the subject. A short ramp
    # retains anti-aliased edges without keying white clothing out of the RGB.
    alpha = np.clip((BACKGROUND_DEPTH - depth.astype(np.int16)) * 32, 0, 255).astype(np.uint8)
    rgba = Image.fromarray(np.dstack((rgb, alpha)), "RGBA")
    if max_height > 0 and rgba.height > max_height:
        width = max(1, round(rgba.width * max_height / rgba.height))
        rgba = rgba.resize((width, max_height), Image.Resampling.LANCZOS)
    target.parent.mkdir(parents=True, exist_ok=True)
    rgba.save(target, optimize=True)
    return rgba.size


def _object_id(name: str, fallback: int) -> int:
    try:
        from vstream.config import OBJ_TO_IDX
        return int(OBJ_TO_IDX.get(name, fallback))
    except Exception:
        return fallback


def export(run_root: Path, corpus_root: Path, output_dir: Path,
           objects: set[str] | None = None, *,
           render_root: Path | None = None,
           render_subdir: str = DEFAULT_MULTIVIEW_RENDER_DIR,
           view_count: int = DEFAULT_VIEW_COUNT,
           max_height: int = 512, crop_pad: float = 0.06) -> dict:
    if max_height < 64:
        raise ValueError("max_height must be at least 64 pixels")
    if not 0 <= crop_pad <= 0.5:
        raise ValueError("crop_pad must be between 0 and 0.5")
    if view_count < 2:
        raise ValueError("view_count must be at least 2 for viewpoint-correct Quest playback")
    run_root, output_dir = Path(run_root), Path(output_dir)
    render_root = Path(render_root) if render_root is not None else run_root
    runs = sorted(path for path in run_root.glob("g_*") if path.is_dir())
    available = {_object_name(path): path for path in runs}
    requested = objects or set(available)
    missing = requested - set(available)
    if missing:
        raise ValueError(f"unknown NeVo objects: {', '.join(sorted(missing))}")
    output_dir.mkdir(parents=True, exist_ok=True)
    exported = []
    for fallback, name in enumerate(sorted(requested)):
        run_dir = available[name]
        fingerprint = source_fingerprint(run_dir)
        render_dir = render_root / f"g_{name}" / render_subdir
        corpus = _load_corpus(corpus_root, name)
        lower = np.asarray(corpus["world_bounds_min"], dtype=np.float64)
        upper = np.asarray(corpus["world_bounds_max"], dtype=np.float64)
        centre = (lower + upper) * 0.5
        height_metres = float(upper[1] - lower[1])
        crop = _union_crop(render_dir, crop_pad, view_count)
        rerf_dir = run_dir / "rerf"
        startup = sum((rerf_dir / filename).stat().st_size
                      for filename in ("model_kwargs.json", "rgb_net.tar"))
        frames = []
        aspect = None
        for frame in range(FRAME_LIMIT):
            views = []
            for view in range(view_count):
                index = _render_index(frame, view, view_count)
                relative = (Path(name) / f"view_{view:02d}"
                            / f"frame_{frame:04d}.png")
                size = _export_sprite(render_dir / f"{index:03d}.jpg",
                                      render_dir / f"{index:03d}_depth.jpg",
                                      output_dir / relative, crop, max_height)
                aspect = size[0] / size[1]
                views.append({
                    "view": view,
                    "yawDegrees": 360.0 * view / view_count,
                    "file": relative.as_posix(),
                    "width": size[0],
                    "height": size[1],
                    "exportBytes": (output_dir / relative).stat().st_size,
                })
            encoded = sum(path.stat().st_size for path in _frame_payloads(rerf_dir, frame))
            if frame == 0:
                encoded += startup
            frames.append({"frame": frame, "encodedBytes": encoded, "views": views})
        exported.append({
            "objectId": _object_id(name, fallback),
            "name": name,
            "position": centre.tolist(),
            "size": [height_metres * float(aspect), height_metres],
            "worldBoundsMin": lower.tolist(),
            "worldBoundsMax": upper.tolist(),
            "sourceFingerprint": fingerprint,
            "frames": frames,
        })
    if not exported:
        raise ValueError(f"no g_<object> NeVo runs under {run_root}")
    catalog = {
        "format": "vs4d-nevo-quest",
        "version": QUEST_FORMAT_VERSION,
        "baseline": "NeVo",
        "offlineOnly": True,
        "fps": FPS,
        "frameCount": FRAME_LIMIT,
        "evaluationFrameLimit": FRAME_LIMIT,
        "viewCount": view_count,
        "renderingApproximation": "nearest-yaw camera-facing 2.5D ReRF sprites",
        "viewpointPolicy": "predicted-position nearest yaw per one-second segment",
        "sourceRunRoot": str(run_root),
        "sourceCorpusRoot": str(corpus_root),
        "sourceFingerprintAlgorithm": SOURCE_FINGERPRINT_ALGORITHM,
        "objects": exported,
    }
    (output_dir / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n",
                                               encoding="utf-8")
    return catalog


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--corpus-root", type=Path, default=Path("datasets/nevo_data_g"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/nevo-quest"))
    parser.add_argument("--render-root", type=Path,
                        help="optional root containing g_<object>/<render-subdir>")
    parser.add_argument("--objects", nargs="+")
    parser.add_argument("--render-subdir", default=DEFAULT_MULTIVIEW_RENDER_DIR)
    parser.add_argument("--view-count", type=int, default=DEFAULT_VIEW_COUNT)
    parser.add_argument("--max-height", type=int, default=512)
    parser.add_argument("--crop-pad", type=float, default=0.06)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    export(args.run_root, args.corpus_root, args.output_dir,
           set(args.objects) if args.objects else None,
           render_root=args.render_root, render_subdir=args.render_subdir,
           view_count=args.view_count,
           max_height=args.max_height,
           crop_pad=args.crop_pad)
    print(f"wrote {args.output_dir / 'catalog.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
