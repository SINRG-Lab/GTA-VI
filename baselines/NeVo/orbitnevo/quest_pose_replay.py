"""Render compressed ReRF from recorded Quest poses for offline evaluation.

This module is the quality-reconstruction path: it passes the exact recorded
Open3D center-eye cameras to ReRF on the workstation and caches RGBA neural
renders. It intentionally runs after a trial and may be slower than real time.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from baselines.NeVo.orbitnevo.export_quest import source_fingerprint


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUN_ROOT = Path("datasets/nevo_runs")
FORMAT = "vs4d-nevo-quest-pose-replay"


def _payload(requests: list[dict], width: int, height: int) -> dict:
    ordered = sorted(requests, key=lambda value: (int(value["sourceFrame"]),
                                                   int(value["slot"])))
    return {
        "format": FORMAT,
        "version": 1,
        "width": int(width),
        "height": int(height),
        "worldUnitsPerExtrinsicUnit": 0.001,
        "clipToVolume": True,
        "requests": ordered,
    }


def _run_directory(root: Path, name: str) -> Path:
    direct = root / name
    return direct if (direct / "rerf").is_dir() else root / f"g_{name}"


def _cache_key(name: str, payload: dict, run_root: Path) -> str:
    renderer = REPO_ROOT / "baselines/NeVo/rerf/rerf_render.py"
    renderer_digest = hashlib.sha256(renderer.read_bytes()).hexdigest()
    fingerprint = source_fingerprint(_run_directory(run_root, name))
    value = json.dumps({"payload": payload, "stream": fingerprint,
                        "renderer": renderer_digest},
                       sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(value).hexdigest()[:20]


def _render(name: str, payload: dict, output: Path, run_root: Path,
            conda_env: str, gpu: int) -> None:
    run = _run_directory(run_root, name)
    config = run / "config.py"
    stream = run / "rerf"
    if not config.is_file() or not stream.is_dir():
        raise FileNotFoundError(f"compressed NeVo run is incomplete: {run}")
    output.mkdir(parents=True, exist_ok=True)
    request_path = output / "request.json"
    request_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    expected = [output / f"{index:05d}.png"
                for index in range(len(payload["requests"]))]
    complete = output / "complete.json"
    if complete.is_file() and all(path.is_file() for path in expected):
        return
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    environment.setdefault("MPLCONFIGDIR", "/tmp/vs4d-nevo-matplotlib")
    command = [
        "conda", "run", "-n", conda_env, "python", "-m",
        "baselines.NeVo.orbitnevo.rerf_cli", "rerf_render.py",
        "--config", str(config),
        "--compression_path", str(stream),
        "--pose_file", str(request_path),
        "--output_dir", str(output),
        "--pca", "--pca_chs", "7,13",
    ]
    print(f"[NeVo replay] {name}: {len(expected)} recorded Quest poses on GPU {gpu}",
          flush=True)
    subprocess.run(command, cwd=REPO_ROOT, env=environment, check=True)
    if not all(path.is_file() for path in expected):
        raise RuntimeError(f"ReRF pose replay did not produce every image in {output}")
    complete.write_text(json.dumps({
        "format": FORMAT,
        "requests": len(expected),
        "object": name,
        "sourceFingerprint": source_fingerprint(run),
    }, indent=2) + "\n", encoding="utf-8")


def render_pose_replay(requests_by_object: dict[str, list[dict]], output_root: Path,
                       width: int, height: int, *,
                       run_root: Path = DEFAULT_RUN_ROOT,
                       conda_env: str = "nevo", gpus: tuple[int, ...] = (0, 1),
                       placements: dict | None = None
                       ) -> dict[tuple[str, int], Path]:
    """Return cached ``(object, presentation slot) -> RGBA`` neural renders."""
    if width <= 0 or height <= 0 or not gpus:
        raise ValueError("pose replay needs positive dimensions and at least one GPU")
    jobs = []
    result: dict[tuple[str, int], Path] = {}
    for name in sorted(requests_by_object):
        requests = requests_by_object[name]
        if not requests:
            continue
        payload = _payload(requests, width, height)
        subject = name
        if placements:
            import numpy as np
            place = placements[name]
            subject = place["subject"]
            # Recorded Open3D camera translations are millimetres. ReRF's
            # pose loader expects capture-world metres before normalization.
            converted = []
            for query in payload["requests"]:
                view = dict(query["viewpoint"])
                camera = np.linalg.inv(np.array(view["extrinsic"]).reshape((4, 4), order="F"))
                camera[:3, 3] *= payload["worldUnitsPerExtrinsicUnit"]
                camera = np.linalg.solve(place["captureToWorld"], camera)
                view["extrinsic"] = np.linalg.inv(camera).flatten(order="F").tolist()
                converted.append(dict(query, viewpoint=view))
            payload.update(requests=converted, worldUnitsPerExtrinsicUnit=1.0)
        output = (Path(output_root) / name
                  / _cache_key(subject, payload, Path(run_root)))
        jobs.append((subject, payload, output))
        for index, request in enumerate(payload["requests"]):
            result[(name, int(request["slot"]))] = output / f"{index:05d}.png"

    def render_queue(gpu: int, queue: list[tuple[str, dict, Path]]) -> None:
        for name, payload, output in queue:
            _render(name, payload, output, Path(run_root), conda_env, gpu)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(render_queue, gpu, jobs[index::len(gpus)])
                   for index, gpu in enumerate(gpus) if jobs[index::len(gpus)]]
        for future in futures:
            future.result()
    return result
