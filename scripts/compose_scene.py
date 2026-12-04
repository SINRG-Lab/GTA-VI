#!/usr/bin/env python
"""Place the ORBIT human sequences into the stage venue at a common metric scale.

The human datasets are all native millimetre with their own floor level and horizontal
offset; the background GLB is already metric with its ground plane at y=0. This composes
them into one world frame (metres, Y-up) using scene_layout.json:

    world = R_y(yaw - native_facing) @ ((v_native - anchor) * 0.001) + [x, surface_y, z]

where anchor = (center_x_mm, floor_y_mm, center_z_mm) puts the subject's floor-contact
point at its own origin while preserving the motion it has relative to that anchor.

Usage:
    python scripts/compose_scene.py table                  # print the resolved transforms
    python scripts/compose_scene.py preview --frame 0      # render preview PNGs
    python scripts/compose_scene.py export  --frame 0      # write a combined .glb
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
# Layout lives at the repo root, not under files/, because files/ is gitignored and the
# placement is hand-tuned config worth version-controlling.
LAYOUT_JSON = Path(os.environ.get("VS4D_SCENE_LAYOUT", REPO_ROOT / "scene_layout.json"))
ORBIT_ROOT = Path(os.environ.get("VS4D_ORBIT_ROOT", "datasets/ORBIT_datasets"))
OUT_ROOT = Path(os.environ.get("VS4D_SCENE_OUT", REPO_ROOT / "results/scene"))

# Preview cameras: (eye, target, up). The stage faces +Z, so the audience looks toward -Z.
CAMERAS = {
    "audience": ([0.0, 1.7, 13.0], [0.0, 2.2, 0.0], [0, 1, 0]),
    "audience_close": ([0.0, 1.7, 7.5], [0.0, 2.1, 1.5], [0, 1, 0]),
    "side": ([13.0, 4.5, 9.0], [0.0, 1.8, 1.5], [0, 1, 0]),
    "top": ([0.0, 24.0, 0.01], [0.0, 0.0, 0.0], [0, 0, -1]),
    # Looks back at the crowd from the stage edge: everyone on the ground should show a face,
    # which is how the yaw_deg / native_facing_deg pairs get checked.
    "crowd_check": ([0.0, 2.6, 3.5], [0.0, 1.2, 8.0], [0, 1, 0]),
}


def load_layout(path: Path = LAYOUT_JSON) -> dict:
    return json.loads(path.read_text())


def frames(obj: dict) -> list[str]:
    """Sorted frame files for one object. Globbing (not printf) keeps this working across
    the datasets' different numbering bases and frame counts."""
    found = sorted(glob.glob(str(ORBIT_ROOT / obj["glob"])))
    if not found:
        raise FileNotFoundError(f"{obj['name']}: no frames match {ORBIT_ROOT / obj['glob']}")
    return found


def rot_y(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def surface_height(obj: dict, layout: dict) -> float:
    """Height the subject's feet sit at: the named surface, plus an optional free offset.

    y_offset exists for placements a named surface cannot express - standing on the access
    stairs, sunk slightly into a soft floor, or fine-tuning a subject whose own floor contact
    is not perfectly flat across the sequence.
    """
    return layout["surfaces"][obj["surface"]]["y"] + float(obj.get("y_offset", 0.0))


def transform(obj: dict, layout: dict) -> np.ndarray:
    """4x4 native-millimetre -> world-metre matrix for one object."""
    scale = layout["mm_to_world"]
    anchor = np.array([obj["anchor_center_x_mm"], obj["anchor_floor_y_mm"], obj["anchor_center_z_mm"]])
    r = rot_y(obj["yaw_deg"] - obj["native_facing_deg"])
    position = np.array([obj["x"], surface_height(obj, layout), obj["z"]])

    m = np.eye(4)
    m[:3, :3] = r * scale
    m[:3, 3] = position - (r * scale) @ anchor
    return m


def cmd_table(args) -> None:
    layout = load_layout()
    print(f"world units: {layout['world_units']}   mm->world: {layout['mm_to_world']}")
    print(f"background:  {layout['background']['path']}  (identity, front={layout['background']['front_axis']})\n")
    hdr = f"{'object':11} {'surface':7} {'pos (x,y,z) m':>22} {'yaw':>6} {'native':>7} {'rot':>7} {'frames':>7}"
    print(hdr + "\n" + "-" * len(hdr))
    for obj in layout["objects"]:
        y = surface_height(obj, layout)
        n = len(frames(obj))
        rot = obj["yaw_deg"] - obj["native_facing_deg"]
        offset = f" +{obj['y_offset']}" if obj.get("y_offset") else ""
        print(f"{obj['name']:11} {obj['surface']:7} "
              f"({obj['x']:6.2f},{y:5.2f},{obj['z']:6.2f}) "
              f"{obj['yaw_deg']:6.1f} {obj['native_facing_deg']:7.1f} {rot:7.1f} {n:7d}{offset}")


def _o3d_mesh(path: str, matrix: np.ndarray):
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(path, enable_post_processing=True)
    mesh.transform(matrix)
    mesh.compute_vertex_normals()
    return mesh


def _o3d_material(mesh, lit: bool):
    import open3d as o3d

    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit" if lit else "defaultUnlit"
    mat.base_color = [1.0, 1.0, 1.0, 1.0]
    if len(mesh.textures) and mesh.has_triangle_uvs():
        tex = np.asarray(mesh.textures[0])
        if tex.size:
            mat.albedo_img = o3d.geometry.Image(np.ascontiguousarray(tex))
    return mat


def cmd_preview(args) -> None:
    import open3d as o3d

    layout = load_layout()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    meshes = {"background": _o3d_mesh(str(ORBIT_ROOT / layout["background"]["path"]), np.eye(4))}
    for obj in layout["objects"]:
        files = frames(obj)
        meshes[obj["name"]] = _o3d_mesh(files[args.frame % len(files)], transform(obj, layout))

    views = [args.view] if args.view else list(CAMERAS)
    for view in views:
        eye, target, up = CAMERAS[view]
        renderer = o3d.visualization.rendering.OffscreenRenderer(args.width, args.height)
        renderer.scene.set_background([0.72, 0.80, 0.92, 1.0])
        for name, mesh in meshes.items():
            renderer.scene.add_geometry(name, mesh, _o3d_material(mesh, lit=args.lit))
        renderer.scene.scene.set_sun_light([-0.3, -0.9, -0.4], [1.0, 1.0, 1.0], 75000)
        renderer.setup_camera(args.fov, target, eye, up)
        out = OUT_ROOT / f"scene_f{args.frame:04d}_{view}.png"
        o3d.io.write_image(str(out), renderer.render_to_image())
        del renderer
        print(f"wrote {out}")


def cmd_orbit(args) -> None:
    """Render one subject in its NATIVE orientation from several azimuths.

    Read native_facing_deg straight off the result: each camera sits at that many degrees from
    +Z, so whichever panel shows the subject's face is the angle the subject faces in its own
    raw coordinates. This beats computing it - these subjects turn while they move, so a torso
    PCA gives a 50-90 deg spread and the 180 deg ambiguity still needs an eye on it.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import open3d as o3d

    layout = load_layout()
    scale = layout["mm_to_world"]

    if args.name:
        obj = next((o for o in layout["objects"] if o["name"] == args.name), None)
        if obj is None:
            raise SystemExit(f"unknown object {args.name!r}. Known: "
                             f"{', '.join(o['name'] for o in layout['objects'])}")
        files, label = frames(obj), args.name
        anchor = np.array([obj["anchor_center_x_mm"], obj["anchor_floor_y_mm"],
                           obj["anchor_center_z_mm"]])
    elif args.glob:
        files = sorted(glob.glob(str(ORBIT_ROOT / args.glob)))
        if not files:
            raise SystemExit(f"no frames match {ORBIT_ROOT / args.glob}")
        label = args.glob
        v = np.asarray(o3d.io.read_triangle_mesh(files[0]).vertices)
        anchor = np.array([(v[:, 0].min() + v[:, 0].max()) / 2, v[:, 1].min(),
                           (v[:, 2].min() + v[:, 2].max()) / 2])
    else:
        raise SystemExit("give either --name (already in the layout) or --glob (a new sequence)")

    matrix = np.eye(4)
    matrix[:3, :3] = np.eye(3) * scale
    matrix[:3, 3] = -scale * anchor
    mesh = _o3d_mesh(files[args.frame % len(files)], matrix)
    mid = float(np.asarray(mesh.vertices)[:, 1].max()) / 2.0

    azimuths = list(range(0, 360, 360 // args.views))
    fig, axes = plt.subplots(1, len(azimuths), figsize=(2.9 * len(azimuths), 4.4))
    for ax, azimuth in zip(np.atleast_1d(axes), azimuths):
        rad = np.radians(azimuth)
        renderer = o3d.visualization.rendering.OffscreenRenderer(380, 580)
        renderer.scene.set_background([1.0, 1.0, 1.0, 1.0])
        renderer.scene.add_geometry("subject", mesh, _o3d_material(mesh, lit=False))
        renderer.setup_camera(38.0, [0, mid, 0],
                             [2.7 * np.sin(rad), mid + 0.2, 2.7 * np.cos(rad)], [0, 1, 0])
        ax.imshow(np.asarray(renderer.render_to_image()))
        ax.set_title(f"{azimuth}", fontsize=13)
        ax.axis("off")
        del renderer
    fig.suptitle(f"{label} frame {args.frame} in native orientation - the panel showing the FACE "
                 f"is its native_facing_deg", fontsize=13)
    plt.tight_layout()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out = OUT_ROOT / f"orbit_{(args.name or 'new').replace('/', '_')}_f{args.frame:04d}.png"
    plt.savefig(out, dpi=72)
    print(f"wrote {out}")


def cmd_export(args) -> None:
    import trimesh

    layout = load_layout()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    scene = trimesh.Scene()
    background = trimesh.load(str(ORBIT_ROOT / layout["background"]["path"]))
    for name, geom in background.geometry.items():
        node = background.graph.geometry_nodes[name][0]
        scene.add_geometry(geom, node_name=f"bg_{name}", transform=background.graph.get(node)[0])
    for obj in layout["objects"]:
        files = frames(obj)
        mesh = trimesh.load(files[args.frame % len(files)], process=False, force="mesh")
        scene.add_geometry(mesh, node_name=obj["name"], transform=transform(obj, layout))

    out = OUT_ROOT / f"scene_f{args.frame:04d}.glb"
    out.write_bytes(scene.export(file_type="glb"))
    print(f"wrote {out}  ({out.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("table", help="print the resolved transforms").set_defaults(func=cmd_table)

    p = sub.add_parser("preview", help="render preview PNGs")
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--view", choices=list(CAMERAS))
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=800)
    p.add_argument("--fov", type=float, default=55.0)
    p.add_argument("--lit", action="store_true", default=True)
    p.add_argument("--unlit", dest="lit", action="store_false")
    p.set_defaults(func=cmd_preview)

    p = sub.add_parser("orbit", help="render one subject from several azimuths to read its facing")
    p.add_argument("--name", help="object already in the layout")
    p.add_argument("--glob", help="glob for a sequence not yet in the layout, e.g. 'NewGuy/*.obj'")
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--views", type=int, default=8, choices=[4, 8, 12])
    p.set_defaults(func=cmd_orbit)

    p = sub.add_parser("export", help="write a combined GLB of one frame")
    p.add_argument("--frame", type=int, default=0)
    p.set_defaults(func=cmd_export)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
