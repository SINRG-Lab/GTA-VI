#!/usr/bin/env python
"""Bake each sequence's placement transform into every frame, sequence by sequence.

The sequences stay separate - each one is written to its own output directory, already in
world coordinates - so they can still be compressed and streamed individually. Nothing is
merged; the shared world frame is what lines them up at playback.

For every object in scene_layout.json this applies ONE constant matrix to ALL frames:

    world = R_y(yaw - native_facing) @ ((v_native - anchor) * mm_to_world) + [x, surface_y, z]

The matrix is constant per sequence on purpose. Baking a per-frame transform (e.g. recentring
each frame independently) would cancel out the subject's own motion and leave it sliding in
place; a single matrix moves the whole performance into position and keeps the motion intact.

Formats are edited surgically rather than re-meshed, so topology, UVs and materials survive:
  *.obj  only `v` lines are rewritten; `vt`/`f`/`usemtl`/`mtllib` pass through verbatim.
         (These datasets carry no `vn` lines - verified - so no normals need rotating.)
  *.ply  x/y/z (and nx/ny/nz when present) are transformed in the binary payload; vertex
         colours and every other property are preserved bit-for-bit.
Sidecars (.mtl and the textures its map_* lines reference) are symlinked by default - they are
over half the bytes and the transform does not touch them. The data drive here is exFAT, which
supports no symlinks, so the script probes the output filesystem and falls back to copying.

Re-running is cheap: each output directory carries a stamp of the matrix that produced it.
An unchanged matrix skips the sequence, a changed one re-bakes it, so tuning one object's
position never leaves the others stale.

Typical loop for dialling positions in:
    python scripts/bake_scene_transforms.py --limit 2 --preview      # eyeball placement
    python scripts/bake_scene_transforms.py --set Dancer.x=-1.8 --set Dancer.yaw_deg=15 --dry-run
    python scripts/bake_scene_transforms.py                          # bake all frames
    python scripts/bake_scene_transforms.py --verify                 # confirm the output
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import shutil
import sys
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compose_scene import (CAMERAS, LAYOUT_JSON, ORBIT_ROOT, _o3d_material, _o3d_mesh,  # noqa: E402
                           frames, load_layout, surface_height, transform)

REPO_ROOT = Path(__file__).resolve().parent.parent
# Defaults to a sibling of the source datasets: the baked copy is tens of GB, so it belongs on
# the data drive rather than under the repo, and it must not land on top of the originals.
BAKE_ROOT = Path(os.environ.get("VS4D_BAKE_ROOT", str(ORBIT_ROOT) + "_baked"))
STAMP_NAME = "_bake_stamp.json"
# Layout fields --set may create rather than only overwrite.
OPTIONAL_FIELDS = {"y_offset"}


# ---------------------------------------------------------------------------
# per-format bakers
# ---------------------------------------------------------------------------
def bake_obj(src: Path, dst: Path, matrix: np.ndarray) -> None:
    """Rewrite `v` lines; pass every other line through untouched."""
    rot, off = matrix[:3, :3], matrix[:3, 3]
    (r0, r1, r2), (t0, t1, t2) = rot, off
    out = []
    with open(src, "r") as handle:
        for line in handle:
            if line.startswith("v "):
                part = line.split()
                x, y, z = float(part[1]), float(part[2]), float(part[3])
                # Trailing fields (some exporters append vertex colour) are kept as-is.
                tail = (" " + " ".join(part[4:])) if len(part) > 4 else ""
                out.append(
                    f"v {r0[0] * x + r0[1] * y + r0[2] * z + t0:.6f} "
                    f"{r1[0] * x + r1[1] * y + r1[2] * z + t1:.6f} "
                    f"{r2[0] * x + r2[1] * y + r2[2] * z + t2:.6f}{tail}\n"
                )
            else:
                out.append(line)
    dst.write_text("".join(out))


def bake_ply(src: Path, dst: Path, matrix: np.ndarray) -> None:
    """Transform x/y/z (and normals if present) in place, keeping all other properties."""
    from plyfile import PlyData

    ply = PlyData.read(str(src))
    vertex = ply["vertex"].data
    pts = np.column_stack([vertex["x"], vertex["y"], vertex["z"]]).astype(np.float64)
    pts = pts @ matrix[:3, :3].T + matrix[:3, 3]
    vertex["x"], vertex["y"], vertex["z"] = pts[:, 0], pts[:, 1], pts[:, 2]

    if {"nx", "ny", "nz"} <= set(vertex.dtype.names or ()):
        # Rotation only. The scale is uniform and positive, so directions are unaffected.
        rotation = matrix[:3, :3] / np.cbrt(abs(np.linalg.det(matrix[:3, :3])))
        nrm = np.column_stack([vertex["nx"], vertex["ny"], vertex["nz"]]).astype(np.float64)
        nrm = nrm @ rotation.T
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        vertex["nx"], vertex["ny"], vertex["nz"] = nrm[:, 0], nrm[:, 1], nrm[:, 2]

    PlyData(ply.elements, text=False, byte_order="<").write(str(dst))


def sidecars(src: Path) -> list[Path]:
    """The .mtl beside an OBJ plus every texture its map_* lines name."""
    if src.suffix.lower() != ".obj":
        return []
    mtl = src.with_suffix(".mtl")
    if not mtl.exists():
        return []
    found = [mtl]
    for line in mtl.read_text(errors="ignore").splitlines():
        token = line.split()
        if token and token[0].lower().startswith("map_") and len(token) > 1:
            texture = src.parent / token[-1]
            if texture.exists():
                found.append(texture)
    return found


def link_sidecar(src: Path, dst: Path, mode: str) -> None:
    if mode == "none":
        return
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    else:
        # copyfile, not copy2: exFAT cannot hold the full stat metadata copy2 tries to write.
        shutil.copyfile(src, dst)


def resolve_texture_mode(out: Path, requested: str) -> str:
    """Downgrade symlink -> copy when the output filesystem cannot hold symlinks.

    The datasets sit on exFAT, which supports neither symlinks nor hardlinks, so the cheap
    option is simply unavailable there and copying is the only way to keep textures beside
    the meshes where the .mtl expects them.
    """
    if requested != "symlink":
        return requested
    out.mkdir(parents=True, exist_ok=True)
    probe = out / ".symlink_probe"
    try:
        if probe.is_symlink() or probe.exists():
            probe.unlink()
        probe.symlink_to(out.resolve())
        probe.unlink()
        return "symlink"
    except OSError:
        print(f"note: {out} does not support symlinks (exFAT or similar) - copying textures instead")
        return "copy"


def bake_frame(src_str: str, out_dir: Path, matrix: np.ndarray, textures: str) -> None:
    src = Path(src_str)
    dst = out_dir / src.name
    if src.suffix.lower() == ".ply":
        bake_ply(src, dst, matrix)
    else:
        bake_obj(src, dst, matrix)
    for extra in sidecars(src):
        link_sidecar(extra, out_dir / extra.name, textures)


# ---------------------------------------------------------------------------
# layout editing
# ---------------------------------------------------------------------------
def apply_sets(layout: dict, assignments: list[str], layout_path: Path, save: bool) -> None:
    """Apply `--set Name.key=value` edits, reporting each change."""
    by_name = {obj["name"]: obj for obj in layout["objects"]}
    for assignment in assignments:
        target, _, raw = assignment.partition("=")
        name, _, key = target.partition(".")
        if name not in by_name:
            raise SystemExit(f"--set {assignment}: unknown object {name!r}. "
                             f"Known: {', '.join(by_name)}")
        obj = by_name[name]
        # y_offset is optional and often absent, so --set is allowed to introduce it.
        if key not in obj and key not in OPTIONAL_FIELDS:
            raise SystemExit(f"--set {assignment}: {name} has no field {key!r}. "
                             f"Fields: {', '.join(k for k in obj if not k.startswith('_'))}")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        print(f"  {name}.{key}: {obj.get(key, '<unset>')!r} -> {value!r}")
        obj[key] = value
    if save:
        layout_path.write_text(json.dumps(layout, indent=2) + "\n")
        print(f"  saved {layout_path}")


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def selected(layout: dict, only: list[str] | None) -> list[dict]:
    objects = layout["objects"]
    if not only:
        return objects
    known = {obj["name"] for obj in objects}
    unknown = set(only) - known
    if unknown:
        raise SystemExit(f"unknown object(s): {', '.join(sorted(unknown))}. "
                         f"Known: {', '.join(sorted(known))}")
    return [obj for obj in objects if obj["name"] in only]


def stamp_for(obj: dict, layout: dict, matrix: np.ndarray, files: list[str], textures: str,
              partial_bake: bool = False) -> dict:
    return {
        "matrix": [round(v, 12) for v in matrix.flatten().tolist()],
        "n_frames": len(files),
        "glob": obj["glob"],
        # Recorded so a --limit run can never be mistaken for a complete bake.
        "partial": partial_bake,
        "textures": textures,
        "world_units": layout["world_units"],
        "placement": {k: obj[k] for k in
                      ("surface", "x", "z", "yaw_deg", "native_facing_deg", "y_offset",
                       "anchor_floor_y_mm", "anchor_center_x_mm", "anchor_center_z_mm")
                      if k in obj},
        "surface_y": surface_height(obj, layout),
    }


def check_out_dir(out: Path) -> None:
    """Refuse to bake into the source tree - that would overwrite the originals in place."""
    out = out.resolve()
    source = ORBIT_ROOT.resolve()
    if out == source or source in out.parents or out in source.parents:
        raise SystemExit(
            f"refusing to bake into {out}: it overlaps the source datasets at {source}.\n"
            f"Pick a separate --out (default is {str(source) + '_baked'})."
        )


def cmd_bake(args) -> None:
    check_out_dir(args.out)
    if not args.dry_run:
        args.textures = resolve_texture_mode(args.out, args.textures)
    layout = load_layout(args.layout)
    if args.set:
        print("layout edits:")
        apply_sets(layout, args.set, args.layout, save=not args.dry_run)

    total_written = 0
    for obj in selected(layout, args.only):
        name = obj["name"]
        matrix = transform(obj, layout)
        files = frames(obj)
        if args.limit:
            files = files[: args.limit]
        out_dir = args.out / name
        stamp = stamp_for(obj, layout, matrix, files, args.textures, bool(args.limit))
        stamp_path = out_dir / STAMP_NAME

        # A --limit run over a directory that already holds more frames leaves those extra
        # frames on the OLD matrix, so the sequence would silently mix two placements.
        if args.limit:
            existing = len([p for p in out_dir.glob("*") if p.suffix.lower() in (".obj", ".ply")])
            if existing > len(files):
                print(f"  warning: {out_dir.name} already holds {existing} frames; --limit rewrites "
                      f"only the first {len(files)}, leaving the rest on the previous placement.\n"
                      f"           re-run without --limit before using this sequence.")

        surface_y = surface_height(obj, layout)
        print(f"\n{name}: {len(files)} frames -> {out_dir}")
        print(f"  surface {obj['surface']} y={surface_y}  pos=({obj['x']}, {surface_y}, {obj['z']})  "
              f"rot={obj['yaw_deg'] - obj['native_facing_deg']:.1f} deg  scale={layout['mm_to_world']}")

        # If the source now has fewer frames than the existing bake, the source tree lost data
        # (or the glob changed). Re-baking would overwrite a complete bake with a partial one,
        # and the bake may be the only remaining full copy - so refuse without --force.
        if not args.limit:
            existing = len([p for p in out_dir.glob("*") if p.suffix.lower() in (".obj", ".ply")])
            if existing > len(files):
                print(f"  REFUSING: source matches {len(files)} frames but {out_dir.name} already "
                      f"holds {existing}. The source may have lost frames; this bake could be the\n"
                      f"           only complete copy. Check the source, then pass --force to overwrite.")
                if not args.force:
                    continue

        if stamp_path.exists() and not args.force:
            previous = json.loads(stamp_path.read_text())
            if previous == stamp:
                print("  unchanged (matrix and frame count match) - skipping; use --force to re-bake")
                continue
            print("  placement changed since last bake - re-baking")

        if args.dry_run:
            print("  dry run - nothing written")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        worker = partial(bake_frame, out_dir=out_dir, matrix=matrix, textures=args.textures)
        if args.jobs == 1:
            for i, path in enumerate(files, 1):
                worker(path)
                if i % 50 == 0 or i == len(files):
                    print(f"\r  {i}/{len(files)}", end="", flush=True)
            print()
        else:
            with multiprocessing.Pool(args.jobs) as pool:
                for i, _ in enumerate(pool.imap_unordered(worker, files, chunksize=4), 1):
                    if i % 50 == 0 or i == len(files):
                        print(f"\r  {i}/{len(files)}", end="", flush=True)
            print()
        stamp_path.write_text(json.dumps(stamp, indent=2) + "\n")
        total_written += len(files)

    print(f"\nbaked {total_written} frames into {args.out}")
    if args.preview:
        cmd_verify(args, preview_only=True)


def cmd_verify(args, preview_only: bool = False) -> None:
    """Re-measure the baked output and compare it against the layout's intent."""
    import trimesh

    layout = load_layout(args.layout)
    hdr = (f"{'object':11} {'frames':>6} {'surface':7} {'want_y':>7} {'got_min_y':>10} "
           f"{'dy_mm':>7} {'height_m':>9} {'got xz':>16} {'want xz':>14}")
    print(hdr + "\n" + "-" * len(hdr))
    ok = True
    for obj in selected(layout, args.only):
        out_dir = args.out / obj["name"]
        found = sorted(p for p in out_dir.glob("*") if p.suffix.lower() in (".obj", ".ply"))
        if not found:
            print(f"{obj['name']:11} {'-':>6} not baked yet")
            ok = False
            continue
        sample = found[:: max(1, len(found) // 5)][:5]
        lo = np.full(3, np.inf)
        hi = np.full(3, -np.inf)
        for path in sample:
            v = np.asarray(trimesh.load(path, process=False, force="mesh").vertices)
            lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
        want_y = surface_height(obj, layout)
        dy = (lo[1] - want_y) * 1000.0
        flag = "" if abs(dy) < 20.0 else "  <-- off surface"
        stamp_path = out_dir / STAMP_NAME
        if stamp_path.exists():
            stamp = json.loads(stamp_path.read_text())
            if stamp.get("partial") or stamp.get("n_frames") != len(found):
                flag += (f"  <-- stamp says {stamp.get('n_frames')} frames"
                         f"{' (partial)' if stamp.get('partial') else ''} but {len(found)} present:"
                         f" may mix placements, re-bake in full")
        if flag:
            ok = False
        print(f"{obj['name']:11} {len(found):6d} {obj['surface']:7} {want_y:7.2f} {lo[1]:10.3f} "
              f"{dy:7.1f} {hi[1] - lo[1]:9.2f} "
              f"({(lo[0] + hi[0]) / 2:6.2f},{(lo[2] + hi[2]) / 2:6.2f}) "
              f"({obj['x']:6.2f},{obj['z']:6.2f}){flag}")
    print("\ndy_mm is over sampled frames, so a subject that jumps reads high; got-xz drifts from"
          "\nwant-xz by however far the subject travels from its anchor. Both are expected.")
    if not ok and not preview_only:
        raise SystemExit(1)


def cmd_render(args) -> None:
    """Render the BAKED frames at identity, i.e. exactly as a player would consume them.

    Nothing here reads the layout's transform, so if the subjects land on the stage in this
    image the baked sequences are self-sufficient and need no transform at playback.
    """
    import open3d as o3d

    layout = load_layout(args.layout)
    meshes = {"background": _o3d_mesh(str(ORBIT_ROOT / layout["background"]["path"]), np.eye(4))}
    for obj in selected(layout, args.only):
        found = sorted(p for p in (args.out / obj["name"]).glob("*")
                       if p.suffix.lower() in (".obj", ".ply"))
        if not found:
            print(f"  {obj['name']}: not baked yet - skipping")
            continue
        meshes[obj["name"]] = _o3d_mesh(str(found[args.frame % len(found)]), np.eye(4))

    view = args.view or "audience"
    eye, target, up = CAMERAS[view]
    renderer = o3d.visualization.rendering.OffscreenRenderer(1280, 800)
    renderer.scene.set_background([0.72, 0.80, 0.92, 1.0])
    for name, mesh in meshes.items():
        renderer.scene.add_geometry(name, mesh, _o3d_material(mesh, lit=True))
    renderer.scene.scene.set_sun_light([-0.3, -0.9, -0.4], [1.0, 1.0, 1.0], 75000)
    renderer.setup_camera(55.0, target, eye, up)

    out = args.render_out or (REPO_ROOT / "results/scene")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"baked_f{args.frame:04d}_{view}.png"
    o3d.io.write_image(str(path), renderer.render_to_image())
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", type=Path, default=LAYOUT_JSON)
    parser.add_argument("--out", type=Path, default=BAKE_ROOT)
    parser.add_argument("--only", nargs="+", metavar="NAME", help="bake only these objects")
    parser.add_argument("--limit", type=int, help="only the first N frames (quick check)")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    parser.add_argument("--textures", choices=["symlink", "copy", "none"], default="symlink",
                        help="how to place .mtl/texture sidecars (default symlink)")
    parser.add_argument("--set", action="append", metavar="NAME.key=value", default=[],
                        help="edit the layout before baking, e.g. --set Dancer.x=-1.8")
    parser.add_argument("--force", action="store_true", help="re-bake even if the stamp matches")
    parser.add_argument("--dry-run", action="store_true", help="report only; write nothing")
    parser.add_argument("--preview", action="store_true", help="verify after baking")
    parser.add_argument("--verify", action="store_true", help="only check existing output")
    parser.add_argument("--render", action="store_true",
                        help="render the baked frames at identity to confirm they line up")
    parser.add_argument("--frame", type=int, default=0, help="frame index for --render")
    parser.add_argument("--view", choices=list(CAMERAS), help="camera for --render")
    parser.add_argument("--render-out", type=Path, help="directory for --render output")
    args = parser.parse_args()

    if args.render:
        cmd_render(args)
    elif args.verify:
        cmd_verify(args)
    else:
        cmd_bake(args)


if __name__ == "__main__":
    main()
