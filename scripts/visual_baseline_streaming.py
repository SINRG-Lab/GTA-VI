#!/usr/bin/env python3
"""Run the isolated Vega/NeVo fixed-quality Quest streaming experiment.

This is deliberately a thin mode over the study harness: it reuses the same
three scenes, two 20-second network traces, launch gate, trace shaper, telemetry
archive, and common-view trajectory replay without changing the normal study's
four default conditions. Each 30-frame asset is one one-second segment and the
Quest loops source time for 20 seconds. Vega defaults to original neural GOV
decode on Quest; NeVo remains a multi-view ReRF sprite approximation there.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import user_study


DEFAULT_ROOT = REPO_ROOT / "results/visual_baseline_streaming"
DEFAULT_TRAJECTORY_STUDY_ROOT = REPO_ROOT / "results/user_study"
DEFAULT_TRAJECTORY_PARTICIPANT = "p00-offline"
DEFAULT_NEVO_RUN_ROOT = Path("datasets/nevo_runs")
DEFAULT_NEVO_CORPUS_ROOT = Path("datasets/nevo_data_g")
DEFAULT_NEVO_RENDER_ROOT = REPO_ROOT / "results/nevo-renders"
DEFAULT_NEVO_QUEST_DIR = REPO_ROOT / "results/nevo-quest-multiview"
DEFAULT_VEGA_PREPARED_DIR = Path(
    "results/vega-gaussian/prepared-final")
DEFAULT_VEGA_QUEST_DIR = REPO_ROOT / "results/vega-neural-quest"
NEVO_FRAME_COUNT = 30
NEVO_VIEW_COUNT = 8
NEVO_RENDER_PROVENANCE = "render_provenance.json"


def _option_path(arguments: list[str], option: str, default: Path) -> Path:
    values = [Path(arguments[index + 1]) for index, value in enumerate(arguments[:-1])
              if value == option]
    return values[-1] if values else default


def _required_objects() -> set[str]:
    return {name for scene in user_study.SCENES for name in scene.objects}


def _complete_vega_catalog(root: Path, required: set[str]) -> bool:
    catalog_path = root / "catalog.json"
    if not catalog_path.is_file():
        return False
    try:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if (catalog.get("format") != "vs4d-vega-neural-quest"
            or int(catalog.get("version", 0)) not in (2, 3)
            or int(catalog.get("frameCount", 0)) != 30
            or int(catalog.get("recordHalfValues", 0)) != 12
            or catalog.get("positionEncoding") != "bbox-relative-unorm16"):
        return False
    indexed = {str(value.get("name")): value
               for value in catalog.get("objects") or []}
    if not required <= set(indexed):
        return False
    for name in required:
        entry = indexed[name]
        if not (root / str(entry.get("model", ""))).is_file():
            return False
        frames = entry.get("frames") or []
        if len(frames) != 30 or any(
                not (root / str(frame.get("file", ""))).is_file()
                for frame in frames):
            return False
    return True


def ensure_vega_assets(root: Path = DEFAULT_VEGA_QUEST_DIR) -> None:
    """Export trained tensors only; no workstation image rendering is done."""
    required = _required_objects()
    if _complete_vega_catalog(root, required):
        return
    from baselines.Vega.orbitvega.export_quest_neural import export
    print(f"[visual-study] exporting original neural Vega GOV assets to {root}")
    export(DEFAULT_VEGA_PREPARED_DIR, root, required)
    if not _complete_vega_catalog(root, required):
        raise RuntimeError(f"Vega neural Quest asset preparation did not complete: {root}")


@lru_cache(maxsize=None)
def _nevo_source_fingerprint(name: str) -> dict:
    from baselines.NeVo.orbitnevo.export_quest import source_fingerprint
    return source_fingerprint(DEFAULT_NEVO_RUN_ROOT / f"g_{name}")


def _render_provenance(name: str) -> dict:
    return {
        "format": "vs4d-nevo-render-provenance",
        "version": 1,
        "sourceFingerprint": _nevo_source_fingerprint(name),
        "frameCount": NEVO_FRAME_COUNT,
        "viewCount": NEVO_VIEW_COUNT,
        "pca": True,
        "pcaChannels": [7, 13],
    }


def _complete_render(name: str) -> bool:
    directory = (DEFAULT_NEVO_RENDER_ROOT / f"g_{name}"
                 / f"render_views_rerf_{NEVO_FRAME_COUNT}x{NEVO_VIEW_COUNT}")
    try:
        recorded = json.loads(
            (directory / NEVO_RENDER_PROVENANCE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if recorded != _render_provenance(name):
        return False
    return all((directory / f"{index:03d}.jpg").is_file()
               and (directory / f"{index:03d}_depth.jpg").is_file()
               for index in range(NEVO_FRAME_COUNT * NEVO_VIEW_COUNT))


def _complete_catalog(root: Path, required: set[str]) -> bool:
    catalog_path = root / "catalog.json"
    if not catalog_path.is_file():
        return False
    try:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if (catalog.get("format") != "vs4d-nevo-quest"
            or int(catalog.get("version", 0)) != 2
            or int(catalog.get("frameCount", 0)) != NEVO_FRAME_COUNT
            or int(catalog.get("viewCount", 0)) != NEVO_VIEW_COUNT):
        return False
    indexed = {str(value.get("name")): value
               for value in catalog.get("objects") or []}
    if not required <= set(indexed):
        return False
    for name in required:
        entry = indexed[name]
        if entry.get("sourceFingerprint") != _nevo_source_fingerprint(name):
            return False
        if not _complete_render(name):
            return False
        frames = entry.get("frames") or []
        if len(frames) != NEVO_FRAME_COUNT:
            return False
        for frame in frames:
            views = frame.get("views") or []
            if len(views) != NEVO_VIEW_COUNT:
                return False
            if any(not (root / str(view.get("file", ""))).is_file() for view in views):
                return False
    return True


def _render_object(name: str, gpu: int) -> None:
    run = DEFAULT_NEVO_RUN_ROOT / f"g_{name}"
    config = run / "config.py"
    stream = run / "rerf"
    if not config.is_file() or not stream.is_dir():
        raise FileNotFoundError(f"NeVo run is incomplete for {name}: {run}")
    output = (DEFAULT_NEVO_RENDER_ROOT / f"g_{name}"
              / f"render_views_rerf_{NEVO_FRAME_COUNT}x{NEVO_VIEW_COUNT}")
    output.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    environment.setdefault("MPLCONFIGDIR", "/tmp/vs4d-nevo-matplotlib")
    command = [
        "conda", "run", "-n", "nevo", "python", "-m",
        "baselines.NeVo.orbitnevo.rerf_cli", "rerf_render.py",
        "--config", str(config),
        "--compression_path", str(stream),
        "--render_360", str(NEVO_FRAME_COUNT),
        "--render_views", str(NEVO_VIEW_COUNT),
        "--output_dir", str(output),
        "--pca", "--pca_chs", "7,13",
    ]
    print(f"[visual-study] preparing NeVo {name} on GPU {gpu} (one time)",
          flush=True)
    subprocess.run(command, cwd=REPO_ROOT, env=environment, check=True)
    expected = [path for index in range(NEVO_FRAME_COUNT * NEVO_VIEW_COUNT)
                for path in (output / f"{index:03d}.jpg",
                              output / f"{index:03d}_depth.jpg")]
    if not all(path.is_file() for path in expected):
        raise RuntimeError(f"NeVo render did not produce every image in {output}")
    (output / NEVO_RENDER_PROVENANCE).write_text(
        json.dumps(_render_provenance(name), indent=2) + "\n",
        encoding="utf-8")


def ensure_nevo_assets(root: Path = DEFAULT_NEVO_QUEST_DIR) -> None:
    """Build missing or stale eight-yaw assets, then refresh the catalog."""
    required = _required_objects()
    if _complete_catalog(root, required):
        return
    missing = sorted(name for name in required if not _complete_render(name))
    if missing:
        print("[visual-study] NeVo views are missing or stale for: "
              + ", ".join(missing))
        # The workstation used by this experiment has two GPUs. Assign jobs in
        # pairs; CUDA_VISIBLE_DEVICES makes each ReRF process see one device.
        def render_queue(gpu: int, names: list[str]) -> None:
            for name in names:
                _render_object(name, gpu)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(render_queue, gpu, missing[gpu::2])
                       for gpu in range(2) if missing[gpu::2]]
            for future in futures:
                future.result()
    from baselines.NeVo.orbitnevo.export_quest import export
    print(f"[visual-study] exporting corrected NeVo Quest catalog to {root}")
    export(DEFAULT_NEVO_RUN_ROOT, DEFAULT_NEVO_CORPUS_ROOT, root, required,
           render_root=DEFAULT_NEVO_RENDER_ROOT,
           view_count=NEVO_VIEW_COUNT)
    if not _complete_catalog(root, required):
        raise RuntimeError(f"NeVo Quest asset preparation did not complete: {root}")


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--gtavi" in arguments or any(arg.startswith("--gtavi=") for arg in arguments):
        return user_study.main(["--conditions", "vega", "nevo", "--offline-benchmark",
                                "--study-root", str(user_study.GTAVI_EXPORT / "trials"), *arguments])
    nevo_root = _option_path(arguments, "--nevo-quest-dir",
                             DEFAULT_NEVO_QUEST_DIR)
    vega_root = _option_path(arguments, "--vega-quest-dir",
                             DEFAULT_VEGA_QUEST_DIR)
    if not ({"--dry-run", "--help", "-h"} & set(arguments)):
        ensure_vega_assets(vega_root)
        ensure_nevo_assets(nevo_root)
    fixed = [
        "--conditions", "vega", "nevo",
        "--offline-benchmark",
        "--offline-trajectory-participant", DEFAULT_TRAJECTORY_PARTICIPANT,
        "--offline-trajectory-study-root", str(DEFAULT_TRAJECTORY_STUDY_ROOT),
        "--study-root", str(DEFAULT_ROOT),
        "--vega-quest-dir", str(vega_root),
        "--nevo-quest-dir", str(nevo_root),
        "--seconds", "20",
        "--fps", "30",
    ]
    return user_study.main(fixed + arguments)


if __name__ == "__main__":
    raise SystemExit(main())
