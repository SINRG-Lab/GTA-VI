"""Measure scene RD candidates and RGB-D features from the baked mesh corpus."""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import open3d as o3d
from scipy.fft import dctn

from baselines.DeltaStream.orbitstream.converter import camera_ring, load_textured_mesh
from vstream import config
from .catalog import media, save


def settings(candidates):
    rows = json.loads(config.MEGAMANIFEST_JSON.read_text())
    catalog = {
        (r["resolution"], r["crf"], r["qp"])
        for r in rows
        if (
            not config.LADDER_MAX_TEXTURE_RESOLUTION
            or r["resolution"] <= config.LADDER_MAX_TEXTURE_RESOLUTION
        )
        and r["qp"] >= config.LADDER_MIN_GEOMETRY_QP
    }
    wanted = (
        {tuple(map(int, item.split(","))) for item in candidates}
        if candidates
        else catalog
    )
    if not wanted or not wanted <= catalog:
        raise ValueError(f"Empty or unsupported candidate set: {wanted - catalog}")
    return sorted(wanted)


def block_energy(images):
    """Frequency-weighted AC energy over non-overlapping 8x8 blocks (§4.1)."""
    h, w = images.shape[-2:]
    blocks = images[..., : h // 8 * 8, : w // 8 * 8].reshape(
        *images.shape[:-2], h // 8, 8, w // 8, 8
    )
    coeff = abs(dctn(blocks, axes=(-3, -1), norm="ortho"))
    u, v = np.indices((8, 8))
    weights = np.exp(((u + 1) * (v + 1) / 64.0) ** 2 - 1)
    weights[0, 0] = 0
    return (coeff * weights[:, None, :]).sum(axis=(-3, -1)).mean(axis=(-2, -1))


def features(rgb, depth):
    # Time x fixed cameras x pixels. Keep temporal differences within each view.
    signals = [np.einsum("...c,c->...", rgb, [0.299, 0.587, 0.114]) / 255.0, depth]
    values = []
    for signal in signals:
        spatial = block_energy(signal)
        temporal = block_energy(np.diff(signal, axis=0))
        values.extend(
            [
                spatial.mean(),
                spatial.std(),
                temporal.mean(),
                temporal.var(),
                np.abs(np.diff(temporal, axis=0)).mean(),
            ]
        )
    return list(map(float, values))


def camera_rays(meshes, size, views):
    bounds = np.array([[m.vertices.min(0), m.vertices.max(0)] for m in meshes])
    cameras = camera_ring(
        bounds[:, 0].min(0), bounds[:, 1].max(0), size, size, viewpoints=views
    )
    rays = []
    for cam in cameras:
        intrinsics = np.array([[cam.fx, 0, cam.cx], [0, cam.fy, cam.cy], [0, 0, 1]])
        rays.append(
            o3d.t.geometry.RaycastingScene.create_rays_pinhole(
                intrinsics, np.linalg.inv(cam.camera_to_world), size, size
            ).numpy()
        )
    return o3d.core.Tensor(np.stack(rays))


def surface_maps(meshes, rays):
    """Raycast once per geometry setting; reuse visible UVs for all its textures."""
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    for mesh in meshes:
        if mesh.uv is None:
            raise ValueError("Textured reference and decoded geometry must carry UVs")
        scene.add_triangles(
            o3d.core.Tensor(mesh.vertices.astype("float32")),
            o3d.core.Tensor(mesh.faces.astype("uint32")),
        )
    hits = scene.cast_rays(rays, nthreads=2)
    objects = hits["geometry_ids"].numpy()
    depth = hits["t_hit"].numpy()
    sampling = []
    for i, mesh in enumerate(meshes):
        mask = objects == i
        triangle = hits["primitive_ids"].numpy()[mask]
        uv = hits["primitive_uvs"].numpy()[mask]
        bary = np.column_stack([1 - uv.sum(1), uv])
        tex = np.einsum("ni,nij->nj", bary, mesh.uv[mesh.faces[triangle]])
        sampling.append((np.flatnonzero(mask), tex.clip(0, 1)))
    return np.where(np.isfinite(depth), depth, 0), sampling


def paint(shape, sampling, textures):
    rgb = np.zeros((*shape, 3), np.uint8)
    for (pixels, uv), texture in zip(sampling, textures):
        if texture is None:
            raise ValueError("Missing reference texture")
        h, w = texture.shape[:2]
        rgb.reshape(-1, 3)[pixels] = texture[
            np.rint((1 - uv[:, 1]) * (h - 1)).astype(int),
            np.rint(uv[:, 0] * (w - 1)).astype(int),
        ]
    return rgb


def read_texture(path, frame):
    if hasattr(cv2, "CAP_PROP_N_THREADS"):
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    else:
        cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = cap.read()
        if not ok:
            raise ValueError(f"Cannot decode frame {frame} from {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


class FixedReferenceSSIM:
    """Mean skimage-style RGB SSIM, skipping windows that see only background."""

    def __init__(self, ref, sampling):
        views, height, width, _ = ref.shape
        # Include the silhouette of every geometry candidate, even black texels.
        occupied = np.any(ref != 0, axis=-1)
        for maps in sampling:
            for pixels, _ in maps:
                occupied.flat[pixels] = True
        self.count = views * (height - 6) * (width - 6) * 3
        self.regions = []
        for v, mask in enumerate(occupied):
            ys, xs = np.nonzero(mask)
            if not len(xs):
                continue
            # A changed pixel affects centers within 3 px. Each center needs
            # another 3 px of input. Border centers are excluded by skimage.
            rect = (
                v,
                slice(max(0, ys.min() - 6), min(height, ys.max() + 7)),
                slice(max(0, xs.min() - 6), min(width, xs.max() + 7)),
            )
            source = ref[rect].astype(np.float64)
            mean = cv2.blur(source, (7, 7))
            var = (cv2.blur(source * source, (7, 7)) - mean * mean) * (49 / 48)
            self.regions.append((rect, source, mean, var))

    def score(self, image):
        loss = 0.0
        for rect, source, mu, var in self.regions:
            y = image[rect].astype(np.float64)
            my = cv2.blur(y, (7, 7))
            vy = (cv2.blur(y * y, (7, 7)) - my * my) * (49 / 48)
            cov = (cv2.blur(source * y, (7, 7)) - mu * my) * (49 / 48)
            score = (
                (2 * mu * my + 6.5025)
                * (2 * cov + 58.5225)
                / ((mu * mu + my * my + 6.5025) * (var + vy + 58.5225))
            )
            loss += (1 - score[3:-3, 3:-3]).sum()
        return 1 - loss / self.count


def measure(specs, segment, candidates, offsets, size, views, decoder, tmp, rays):
    starts = [s.segment_start_frame(segment) for s in specs]
    frames, depths = [], []
    texture_settings = sorted({(width, crf) for width, crf, _ in candidates})
    scores = {c: [] for c in candidates}
    for offset in offsets:
        sources = [
            load_textured_mesh(Path(s.obj_template % (n + offset)))
            for s, n in zip(specs, starts)
        ]
        depth, maps = surface_maps(sources, rays)
        ref = paint(depth.shape, maps, [m.texture for m in sources])
        if not depth.any():
            raise ValueError("Source geometry is outside all fixed views")
        frames.append(ref)
        depths.append(depth)
        maps_by_qp = {}
        for qp in sorted({q for _, _, q in candidates}):
            meshes = []
            for spec, start in zip(specs, starts):
                obj = tmp / "decoded.obj"
                subprocess.run(
                    [
                        decoder,
                        "-i",
                        str(spec.corpus_drc(start + offset, qp)),
                        "-o",
                        str(obj),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                meshes.append(load_textured_mesh(obj))
            _, maps_by_qp[qp] = surface_maps(meshes, rays)
        scorer = FixedReferenceSSIM(ref, maps_by_qp.values())
        # A texture clip is identical across geometry settings. Decode it once.
        for width, crf in texture_settings:
            textures = [
                read_texture(
                    s.corpus_texture_mp4(n + offset, width, crf, config.FPS),
                    offset % config.FPS,
                )
                for s, n in zip(specs, starts)
            ]
            for setting in (c for c in candidates if c[:2] == (width, crf)):
                img = paint(depth.shape, maps_by_qp[setting[2]], textures)
                scores[setting].append(scorer.score(img))
    rows = []
    sizes_by_file = {}
    for setting, quality in scores.items():
        sizes = []
        for spec, start in zip(specs, starts):
            geometry, textures = media(spec, start, setting)
            # Include the 12-byte geometry bundle header and 4-byte frame sizes.
            for path in geometry + textures:
                if path not in sizes_by_file:
                    sizes_by_file[path] = path.stat().st_size
            sizes.append(
                12
                + 4 * len(geometry)
                + sum(sizes_by_file[p] for p in geometry + textures)
            )
        rows.append(dict(setting=setting, bytes=sizes, ssim=float(np.mean(quality))))
    return dict(
        starts=starts,
        features=features(np.asarray(frames), np.asarray(depths)),
        rows=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--objects", nargs="+", required=True)
    p.add_argument("--candidate", action="append", default=[], metavar="WIDTH,CRF,QP")
    p.add_argument(
        "--frames",
        type=int,
        default=5,
        help="evenly spaced frames per segment for scoring",
    )
    p.add_argument(
        "--sample-offsets",
        type=int,
        nargs="+",
        help="score these zero-based frames instead of evenly spaced samples",
    )
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--views", type=int, default=4)
    p.add_argument(
        "--decoder", default=shutil.which("draco_decoder") or config.DRACO_DECODER
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cv2.setNumThreads(1)
    if (
        len(set(args.objects)) != len(args.objects)
        or not 3 <= args.frames <= config.N_FRAMES
    ):
        p.error("use distinct scene objects and at least three distinct sample frames")
    if args.size < 8 or args.views < 1:
        p.error("views must be positive and size at least 8")
    specs = [config.OBJECT_SPECS[n] for n in sorted(args.objects)]
    candidates = settings(args.candidate)
    offsets = (
        args.sample_offsets
        or np.linspace(0, config.N_FRAMES - 1, args.frames, dtype=int).tolist()
    )
    if (
        len(offsets) < 3
        or sorted(set(offsets)) != offsets
        or offsets[0] < 0
        or offsets[-1] >= config.N_FRAMES
    ):
        p.error(
            "sample offsets must be at least three increasing frames within the segment"
        )
    rays = camera_rays(
        [load_textured_mesh(Path(s.first_frame_mesh)) for s in specs],
        args.size,
        args.views,
    )
    profile = dict(
        version=1,
        objects=[s.name for s in specs],
        offsets=offsets,
        size=args.size,
        views=args.views,
        fps=config.FPS,
        frames=config.N_FRAMES,
        segments=[],
    )
    with TemporaryDirectory() as directory:
        for i in range(math.lcm(*(s.segments_per_loop for s in specs))):
            profile["segments"].append(
                measure(
                    specs,
                    i,
                    candidates,
                    offsets,
                    args.size,
                    args.views,
                    args.decoder,
                    Path(directory),
                    rays,
                )
            )
    save(args.output, profile)


if __name__ == "__main__":
    main()
