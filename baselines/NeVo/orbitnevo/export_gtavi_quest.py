"""Render nearest-yaw Quest sprites from GTAVI's verified ReRF streams."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from .export_quest import source_fingerprint
from .offline_evaluation import _frame_payloads

VIEWS = 8
PIXELS = 320


def view_request(centre, extent, radial):
    distance = 3.0
    focal = PIXELS * distance / extent
    forward = -radial
    right = np.cross(forward, [0.0, 1.0, 0.0])
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, np.cross(forward, right), forward])
    pose[:3, 3] = centre + distance * radial
    intrinsic = [[focal, 0, PIXELS / 2], [0, focal, PIXELS / 2], [0, 0, 1]]
    return dict(
        intrinsic=dict(
            width=PIXELS,
            height=PIXELS,
            intrinsic_matrix=np.array(intrinsic).flatten(order="F").tolist(),
        ),
        extrinsic=np.linalg.inv(pose).flatten(order="F").tolist(),
    )


def render_subject(dataset, root, target, subject, python, gpu):
    name = subject["subject"]
    run = root / subject["training_directory"]
    corpus = json.loads((root / subject["corpus"] / "nevo_corpus.json").read_text())
    count = subject["frames"]
    if (
        json.loads((root / subject["stream_verification"]).read_text())["frames"]
        != count
    ):
        raise ValueError(f"Incomplete verified stream for {name}")
    lower, upper = np.array(corpus["world_bounds_min"]), np.array(
        corpus["world_bounds_max"]
    )
    centre = (lower + upper) / 2
    extent = 1.35 * max(upper[1] - lower[1], np.linalg.norm((upper - lower)[[0, 2]]))
    corners = np.array(list(itertools.product(*zip(lower, upper))))
    places = [p for p in dataset["placements"] if p["subject"] == name]
    cameras, objects = [], []
    fingerprint = source_fingerprint(run)
    for place in places:
        transform = np.array(place["capture_to_world"])
        rotation, shift = transform[:3, :3], transform[:3, 3]
        bounds = corners @ rotation.T + shift
        objects.append(
            dict(
                name=place["name"],
                objectId=place["object_id"],
                position=(rotation @ centre + shift).tolist(),
                size=[extent, extent],
                worldBoundsMin=bounds.min(0).tolist(),
                worldBoundsMax=bounds.max(0).tolist(),
                sourceFingerprint=fingerprint,
                frames=[],
            )
        )
        for yaw in range(VIEWS):
            angle = 2 * np.pi * yaw / VIEWS
            # Quest indexes world-space yaw as atan2(-x, z).
            radial = rotation.T @ np.array([-np.sin(angle), 0.0, np.cos(angle)])
            cameras.append(view_request(centre, extent, radial))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1")
    with TemporaryDirectory(dir=target) as directory:
        tmp = Path(directory)
        poses = tmp / "poses.json"
        poses.write_text(
            json.dumps(
                dict(
                    format="vs4d-nevo-quest-pose-replay",
                    width=PIXELS,
                    height=PIXELS,
                    worldUnitsPerExtrinsicUnit=1,
                    requests=[
                        dict(sourceFrame=f, viewpoint=c)
                        for f in range(count)
                        for c in cameras
                    ],
                )
            )
        )
        with (target / (name + ".log")).open("w") as log:
            subprocess.run(
                [
                    str(python),
                    "-m",
                    "baselines.NeVo.orbitnevo.rerf_cli",
                    "rerf_render.py",
                    "--config",
                    str(run / "config.py"),
                    "--compression_path",
                    str(run / "rerf"),
                    "--pose_file",
                    str(poses),
                    "--output_dir",
                    str(tmp),
                    "--frame_num",
                    str(count),
                    "--group_size",
                    str(count),
                    "--pca",
                    "--pca_chs",
                    "7,13",
                ],
                check=True,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        for index, obj in enumerate(objects):
            (target / obj["name"]).mkdir(exist_ok=True)
            for f in range(count):
                views = []
                for v in range(VIEWS):
                    source = tmp / f"{f*len(cameras)+index*VIEWS+v:05d}.png"
                    with Image.open(source) as image:
                        if (
                            image.mode != "RGBA"
                            or image.size != (PIXELS, PIXELS)
                            or image.getextrema()[3][1] < 128
                        ):
                            raise ValueError(f"Missing ReRF foreground in {source}")
                    path = Path(obj["name"]) / f"f{f:02d}-v{v}.png"
                    source.replace(target / path)
                    views.append(
                        dict(
                            view=v,
                            yawDegrees=360 * v / VIEWS,
                            file=path.as_posix(),
                            width=PIXELS,
                            height=PIXELS,
                            exportBytes=(target / path).stat().st_size,
                        )
                    )
                size = sum(p.stat().st_size for p in _frame_payloads(run / "rerf", f))
                if f == 0:
                    size += sum(
                        (run / "rerf" / p).stat().st_size
                        for p in ("model_kwargs.json", "rgb_net.tar")
                    )
                obj["frames"].append(dict(frame=f, encodedBytes=size, views=views))
    return objects


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--rerf-python", type=Path, required=True)
    p.add_argument("--gpus", type=int, nargs="+", default=[0])
    args = p.parse_args()
    root, target = args.dataset.resolve(), args.output_dir.resolve()
    dataset = json.loads((root / "dataset.json").read_text())
    target.mkdir(parents=True, exist_ok=True)

    def queue(i, gpu):
        return [
            obj
            for s in dataset["subjects"][i :: len(args.gpus)]
            for obj in render_subject(dataset, root, target, s, args.rerf_python, gpu)
        ]

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        jobs = [pool.submit(queue, i, gpu) for i, gpu in enumerate(args.gpus)]
        objects = [o for j in jobs for o in j.result()]
    result = dict(
        format="vs4d-nevo-quest",
        version=2,
        baseline="NeVo",
        offlineOnly=True,
        fps=dataset["fps"],
        frameCount=dataset["frames_per_subject"],
        evaluationFrameLimit=dataset["frames_per_subject"],
        viewCount=VIEWS,
        renderingApproximation="nearest-yaw camera-facing 2.5D ReRF sprites",
        viewpointPolicy="predicted-position nearest yaw per one-second segment",
        sourceRunRoot=str(root / "trained"),
        sourceCorpusRoot=str(root / "corpus"),
        sourceFingerprintAlgorithm="sha256-tree-v1",
        objects=sorted(objects, key=lambda o: o["objectId"]),
    )
    index = target / "catalog.partial.json"
    index.write_text(json.dumps(result, indent=2) + "\n")
    index.replace(target / "catalog.json")


if __name__ == "__main__":
    main()
