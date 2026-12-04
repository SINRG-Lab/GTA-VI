"""Render the original Vega GOV bitstream from recorded Quest poses.

The interactive Quest path consumes the portable ``.vgs`` approximation.  This
module is the faithful offline quality path: it reconstructs the non-colour
Gaussian state from the downloaded GOV frame, evaluates Vega's big/tiny hash
grids and shared MLP at the recorded view direction, and rasterizes all visible
scene objects together.  Presentation timing, displayed frame, and object
availability still come from the Quest download/presentation log.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PREPARED_DIR = Path(
    "results/vega-gaussian/prepared-final"
)
FORMAT = "vs4d-vega-gov-quest-pose-replay"


def _payload(requests: list[dict], width: int, height: int) -> dict:
    ordered = sorted(requests, key=lambda value: int(value["slot"]))
    return {
        "format": FORMAT,
        "version": 1,
        "width": int(width),
        "height": int(height),
        "worldUnitsPerExtrinsicUnit": 0.001,
        "requests": ordered,
    }


def _dependencies(payload: dict, prepared_dir: Path) -> list[Path]:
    names = sorted({str(name) for request in payload["requests"]
                    for name in request["objects"]})
    frames = sorted({int(request["sourceFrame"]) for request in payload["requests"]})
    paths = [
        prepared_dir / "catalog.json",
        Path(__file__),
        REPO_ROOT / "baselines/Vega/vega/player.py",
        REPO_ROOT / "baselines/Vega/vega/color_encoding.py",
        REPO_ROOT / "baselines/Vega/vega/rasterize.py",
    ]
    for name in names:
        directory = prepared_dir / name
        paths.extend((directory / "color_model.pt", directory / "manifest.json",
                      directory / "frame_0000.pt"))
        paths.extend(directory / f"frame_{frame:04d}.pt" for frame in frames)
    return sorted(set(paths))


def _cache_key(payload: dict, prepared_dir: Path) -> str:
    fingerprint = []
    for path in _dependencies(payload, prepared_dir):
        if not path.is_file():
            raise FileNotFoundError(f"original Vega GOV asset is missing: {path}")
        stat = path.stat()
        fingerprint.append((str(path), int(stat.st_size), int(stat.st_mtime_ns)))
    value = json.dumps(
        {"payload": payload, "stream": fingerprint},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(value).hexdigest()[:20]


def _run_worker(request_file: Path, output: Path, prepared_dir: Path,
                python: str, gpu: int) -> None:
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    environment.setdefault("MPLCONFIGDIR", "/tmp/vs4d-vega-matplotlib")
    command = [
        python,
        "-m",
        "baselines.Vega.orbitvega.quest_pose_replay",
        "--worker",
        "--request-file",
        str(request_file),
        "--output-dir",
        str(output),
        "--prepared-dir",
        str(prepared_dir),
    ]
    subprocess.run(command, cwd=REPO_ROOT, env=environment, check=True)


def render_pose_replay(
    requests: list[dict],
    output_root: Path,
    width: int,
    height: int,
    *,
    prepared_dir: Path = DEFAULT_PREPARED_DIR,
    python: str = sys.executable,
    gpus: tuple[int, ...] = (0, 1),
) -> dict[int, Path]:
    """Return cached ``presentation slot -> neural GOV render`` images."""
    if width <= 0 or height <= 0 or not gpus:
        raise ValueError("Vega pose replay needs positive dimensions and a GPU")
    if not requests:
        return {}
    payload = _payload(requests, width, height)
    prepared_dir = Path(prepared_dir)
    output = Path(output_root) / _cache_key(payload, prepared_dir)
    output.mkdir(parents=True, exist_ok=True)
    expected = [output / f"{index:05d}.png"
                for index in range(len(payload["requests"]))]
    result = {
        int(request["slot"]): expected[index]
        for index, request in enumerate(payload["requests"])
    }
    complete = output / "complete.json"
    if complete.is_file() and all(path.is_file() for path in expected):
        return result

    indexed = [dict(request, outputIndex=index)
               for index, request in enumerate(payload["requests"])]
    jobs = []
    for worker_index, gpu in enumerate(gpus):
        selected = indexed[worker_index::len(gpus)]
        if not selected:
            continue
        shard = {**payload, "requests": selected}
        request_file = output / f"requests_gpu{gpu}.json"
        request_file.write_text(json.dumps(shard, indent=2) + "\n", encoding="utf-8")
        jobs.append((request_file, int(gpu), len(selected)))

    print(
        f"[Vega GOV replay] {len(expected)} recorded Quest poses across "
        f"{len(jobs)} GPU(s)",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [
            pool.submit(_run_worker, request_file, output, prepared_dir, python, gpu)
            for request_file, gpu, _count in jobs
        ]
        for future in futures:
            future.result()
    if not all(path.is_file() for path in expected):
        raise RuntimeError(f"Vega GOV replay did not produce every image in {output}")
    complete.write_text(json.dumps({
        "format": FORMAT,
        "requests": len(expected),
        "preparedDir": str(prepared_dir.resolve()),
        "decoder": "original GOV big/tiny hash grids plus shared MLP",
    }, indent=2) + "\n", encoding="utf-8")
    return result


def _camera(value: dict, width: int, height: int, device: str):
    import numpy as np

    from baselines.Vega.vega.cameras import Camera

    intrinsic = value["intrinsic"]
    matrix = np.asarray(intrinsic["intrinsic_matrix"], np.float64).reshape(
        (3, 3), order="F"
    )
    world_to_camera = np.asarray(value["extrinsic"], np.float64).reshape(
        (4, 4), order="F"
    )
    camera_to_world = np.linalg.inv(world_to_camera)
    camera_to_world[:3, 3] *= 0.001
    sx = width / int(intrinsic["width"])
    sy = height / int(intrinsic["height"])
    fx, fy = float(matrix[0, 0]) * sx, float(matrix[1, 1]) * sy
    rotation = camera_to_world[:3, :3].astype(np.float32)
    centre = camera_to_world[:3, 3].astype(np.float32)
    translation = (-rotation.T @ centre).astype(np.float32)
    return Camera(
        R=rotation,
        T=translation,
        fovx=2 * math.atan(width / (2 * fx)),
        fovy=2 * math.atan(height / (2 * fy)),
        width=width,
        height=height,
        znear=0.01,
        zfar=100.0,
        device=device,
    )


class _ObjectDecoder:
    def __init__(self, prepared_dir: Path, name: str, device: str):
        import torch

        from baselines.Vega.vega.color_encoding import HierarchicalColorModel

        self.name = name
        self.directory = prepared_dir / name
        self.device = device
        state = torch.load(
            self.directory / "color_model.pt", map_location="cpu", weights_only=False
        )
        self.model = HierarchicalColorModel(state["config"]).to(device)
        self.model.load_state_dict(state["state_dict"])
        self.model._key_trained = True
        self._chunks: dict[int, dict] = {}
        self._geometry = {}
        self._tiny_loaded: set[int] = set()

    def chunk(self, frame: int) -> dict:
        import torch

        if frame not in self._chunks:
            self._chunks[frame] = torch.load(
                self.directory / f"frame_{frame:04d}.pt",
                map_location="cpu",
                weights_only=False,
            )
        return self._chunks[frame]

    def geometry(self, frame: int):
        import torch

        from baselines.Vega.vega.gaussians import GaussianSet

        if frame in self._geometry:
            return self._geometry[frame]
        chunk = self.chunk(frame)
        nc = chunk["non_color"]
        if not len(nc["xyz"]):
            nc = self.chunk(0)["non_color"]
        count = len(nc["xyz"])
        move = lambda key: nc[key].to(self.device, non_blocking=True).contiguous()
        result = GaussianSet(
            xyz=move("xyz"),
            scale_raw=move("scale_raw"),
            rot_raw=move("rot_raw"),
            opacity_raw=move("opacity_raw"),
            sh_dc=torch.zeros((count, 1, 3), device=self.device),
            sh_rest=torch.zeros((count, 0, 3), device=self.device),
            object_id=torch.zeros(count, dtype=torch.long, device=self.device),
            sh_degree=0,
        )
        self._geometry[frame] = result
        return result

    def colors(self, frame: int, camera, geometry):
        from baselines.Vega.vega.rasterize import view_directions

        directions = view_directions(camera, geometry.get_xyz)
        chunk = self.chunk(frame)
        if chunk["frame_type"] == "key":
            return self.model.forward_key(geometry.get_xyz, directions)
        if frame not in self._tiny_loaded:
            tiny = self.model.new_tiny_hash(frame)
            tiny.load_state_dict(chunk["tiny_hash_state"])
            self._tiny_loaded.add(frame)
        return self.model.forward_residual(geometry.get_xyz, directions, frame)


def _worker(request_file: Path, output_dir: Path, prepared_dir: Path) -> None:
    import numpy as np
    import torch
    from PIL import Image

    from baselines.Vega.vega.gaussians import GaussianSet
    from baselines.Vega.vega.rasterize import render

    payload = json.loads(request_file.read_text(encoding="utf-8"))
    if payload.get("format") != FORMAT:
        raise ValueError(f"unsupported Vega pose replay request: {request_file}")
    device = "cuda:0"
    torch.cuda.set_device(0)
    names = sorted({str(name) for request in payload["requests"]
                    for name in request["objects"]})
    decoders = {name: _ObjectDecoder(prepared_dir, name, device) for name in names}
    background = torch.zeros(3, device=device)
    output_dir.mkdir(parents=True, exist_ok=True)

    for request in payload["requests"]:
        frame = int(request["sourceFrame"])
        camera = _camera(
            request["viewpoint"], int(payload["width"]), int(payload["height"]), device
        )
        geometries, colors = [], []
        with torch.inference_mode():
            for name in request["objects"]:
                geometry = decoders[str(name)].geometry(frame)
                geometries.append(geometry)
                colors.append(decoders[str(name)].colors(frame, camera, geometry))
            if geometries:
                scene = GaussianSet.cat(geometries)
                color = torch.cat(colors, dim=0)
                rendered = render(
                    camera, scene, background, sh_degree=0, colors_override=color
                )["render"]
                rgb = (
                    rendered.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0
                ).round().astype(np.uint8)
            else:
                rgb = np.zeros(
                    (int(payload["height"]), int(payload["width"]), 3), np.uint8
                )
        Image.fromarray(rgb, "RGB").save(
            output_dir / f"{int(request['outputIndex']):05d}.png",
            optimize=False,
            compress_level=1,
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--request-file", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.worker or args.request_file is None or args.output_dir is None:
        raise SystemExit("worker mode requires --request-file and --output-dir")
    _worker(args.request_file, args.output_dir, args.prepared_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
