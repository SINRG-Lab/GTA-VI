#!/usr/bin/env python3
"""Raycast accuracy/timing bench: full-res legacy path vs persistent low-res scenes.

Compares compose_object_id_and_tri_id at RENDER_W/H (1920^2, scene rebuilt per
call — the old per-request path) against object_view_stats on persistent
scenes at low resolutions, over all recorded viewpoints. Reports per-object
portion / mean_dist deviations, normalized-weight deviation, weight-rank
inversions, and timing.

Run: python scripts/bench_raycast.py [--resolutions 128 192 256]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import open3d as o3d

from vstream import config
from vstream.ladder.create_ladder import compute_object_weight, normalize_weights
from vstream.rendering import build_raycast_scenes, compose_object_id_and_tri_id, object_view_stats


def weights_from(mean_dists, portions, objects):
    raw = {o: compute_object_weight(float(portions[i]), float(mean_dists[i]))
           for i, o in enumerate(objects)}
    return normalize_weights(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view_dir", default=str(config.SERVER_VIEWPOINTS_DIR))
    ap.add_argument("--resolutions", type=int, nargs="+", default=[128, 192, 256])
    args = ap.parse_args()

    objects = [s.name for s in config.OBJECTS]
    view_dir = Path(args.view_dir)
    cams = [(p.name, o3d.io.read_pinhole_camera_parameters(str(p)))
            for p in sorted(view_dir.glob("segment_*.json"))]
    if not cams:
        raise SystemExit(f"No viewpoints in {view_dir}")

    print("Loading meshes + building persistent scenes...")
    meshes = []
    for mesh_path in config.GT_FIRST_FRAME_MESHES:
        m = o3d.io.read_triangle_mesh(mesh_path, enable_post_processing=True)
        m.compute_vertex_normals()
        meshes.append(m)
    scenes = build_raycast_scenes(meshes)

    # ---- reference: full-res legacy path ----
    ref = {}
    t_full = []
    for name, cam in cams:
        t0 = time.perf_counter()
        *_, mean_dists, portions = compose_object_id_and_tri_id(
            meshes, cam, config.RENDER_W, config.RENDER_H)
        t_full.append((time.perf_counter() - t0) * 1000)
        ref[name] = (list(mean_dists), np.asarray(portions), weights_from(mean_dists, portions, objects))
    print(f"\nfull-res {config.RENDER_W}x{config.RENDER_H} (legacy, scene rebuilt/call): "
          f"mean {np.mean(t_full):.0f} ms/request")

    for R in args.resolutions:
        max_dp, max_dd, max_dw, inversions = 0.0, 0.0, 0.0, 0
        times = []
        for name, cam in cams:
            t0 = time.perf_counter()
            md, po = object_view_stats(scenes, cam, R, R)
            times.append((time.perf_counter() - t0) * 1000)

            md_ref, po_ref, w_ref = ref[name]
            w = weights_from(md, po, objects)
            max_dp = max(max_dp, float(np.max(np.abs(po - po_ref))))
            for a, b in zip(md, md_ref):
                if np.isfinite(a) and np.isfinite(b):
                    max_dd = max(max_dd, abs(a - b) / max(1e-9, abs(b)))
            max_dw = max(max_dw, max(abs(w[o] - w_ref[o]) for o in objects))
            rank = sorted(objects, key=lambda o: -w[o])
            rank_ref = sorted(objects, key=lambda o: -w_ref[o])
            inversions += sum(1 for a, b in zip(rank, rank_ref) if a != b)
        print(f"{R:4d}x{R:<4d} persistent scenes: mean {np.mean(times):6.1f} ms/request | "
              f"max |dportion|={max_dp:.5f} max rel dmean_dist={max_dd:.4%} "
              f"max |dweight|={max_dw:.5f} rank mismatches={inversions}/{len(cams) * len(objects)}")


if __name__ == "__main__":
    main()
