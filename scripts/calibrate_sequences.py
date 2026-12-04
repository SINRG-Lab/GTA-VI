#!/usr/bin/env python
"""Measure the per-sequence anchor values that scene_layout.json needs.

For each human sequence this samples frames across the whole sequence and reports:

  floor_y_mm   10th percentile of per-frame min-Y. The subject's floor-contact level, which
               is NOT 0 for every dataset (Owlii's origin sits ~480 mm above the feet) and is
               taken as a low percentile rather than a min so one airborne frame cannot
               define the floor.
  center_x/z   mean horizontal bbox centre over the sequence. Subtracting this recentres the
               subject without flattening the motion it has about that centre.
  stature_mm   10th percentile of per-frame max-Y minus the floor, i.e. height in a frame
               where the arms happen to be low. This is a sanity check only: it should land
               in a human range, confirming the sequence really is native millimetre and
               needs no per-sequence height normalisation.

`native_facing_deg` is deliberately NOT measured here. These subjects turn as they move, so
a single facing angle is an authoring choice; set it in the layout and check it with
`compose_scene.py preview --view crowd_check`.

Usage:
    python scripts/calibrate_sequences.py [--samples 30]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parent.parent
ORBIT_ROOT = Path(os.environ.get("VS4D_ORBIT_ROOT", "datasets/ORBIT_datasets"))

# Sequence -> glob of one mesh per frame.
SEQUENCES = {
    "Basketball": "Basketball/basketball_player_fr*.obj",
    "Dancer": "Dancer/dancer_fr*.obj",
    "Mitch": "Mitch/mitch_fr*.obj",
    "Thomas": "Thomas/thomas_fr*.obj",
    "UMA_0": "UMA_0/*.ply",
    "UMA_1": "UMA_1/*.ply",
    "UMA_2": "UMA_2/*.ply",
    "UMA_3": "UMA_3/*.ply",
    "UMA_4": "UMA_4/*.ply",
}


def calibrate(pattern: str, samples: int) -> dict:
    files = sorted(glob.glob(str(ORBIT_ROOT / pattern)))
    if not files:
        raise FileNotFoundError(ORBIT_ROOT / pattern)
    chosen = files[:: max(1, len(files) // samples)][:samples]

    lo, hi = [], []
    for path in chosen:
        v = np.asarray(trimesh.load(path, process=False, force="mesh").vertices)
        lo.append(v.min(0))
        hi.append(v.max(0))
    lo, hi = np.array(lo), np.array(hi)

    floor = float(np.percentile(lo[:, 1], 10))
    return {
        "n_frames": len(files),
        "n_sampled": len(chosen),
        "floor_y_mm": round(floor, 1),
        "center_x_mm": round(float(np.mean((lo[:, 0] + hi[:, 0]) / 2)), 1),
        "center_z_mm": round(float(np.mean((lo[:, 2] + hi[:, 2]) / 2)), 1),
        "stature_mm": round(float(np.percentile(hi[:, 1], 10) - floor), 1),
    }


def add_to_layout(name: str, pattern: str, measured: dict, args) -> None:
    """Append a calibrated sequence to the layout as a ready-to-tune object entry."""
    layout_path = args.layout
    layout = json.loads(layout_path.read_text())
    if any(obj["name"] == name for obj in layout["objects"]):
        raise SystemExit(f"{name!r} is already in {layout_path}; edit it there or pick another --name")
    if args.surface not in layout["surfaces"]:
        raise SystemExit(f"unknown surface {args.surface!r}. Known: {', '.join(layout['surfaces'])}")

    entry = {
        "name": name,
        "glob": pattern,
        "anchor_floor_y_mm": measured["floor_y_mm"],
        "anchor_center_x_mm": measured["center_x_mm"],
        "anchor_center_z_mm": measured["center_z_mm"],
        "native_facing_deg": args.native_facing,
        "surface": args.surface,
        "x": args.x,
        "z": args.z,
        "yaw_deg": args.yaw,
    }
    layout["objects"].append(entry)
    layout_path.write_text(json.dumps(layout, indent=2) + "\n")
    print(f"\nappended to {layout_path}:\n" + json.dumps(entry, indent=2))
    print(f"\nnative_facing_deg is a placeholder ({args.native_facing}). Confirm it with:"
          f"\n  python scripts/compose_scene.py orbit --name {name}"
          f"\nthen bake:"
          f"\n  python scripts/bake_scene_transforms.py --only {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=int, default=30, help="frames to sample per sequence")
    parser.add_argument("--json", type=Path, help="also write the results here")
    parser.add_argument("--glob", help="calibrate an arbitrary sequence instead of the known set, "
                                       "e.g. --glob 'NewGuy/*.obj'")
    parser.add_argument("--name", help="name for --glob (default: its first path component)")
    parser.add_argument("--add-to-layout", action="store_true",
                        help="append the calibrated --glob sequence to the layout")
    parser.add_argument("--layout", type=Path, default=REPO_ROOT / "scene_layout.json")
    parser.add_argument("--surface", default="ground", help="surface for --add-to-layout")
    parser.add_argument("--x", type=float, default=0.0, help="x for --add-to-layout")
    parser.add_argument("--z", type=float, default=0.0, help="z for --add-to-layout")
    parser.add_argument("--yaw", type=float, default=180.0, help="yaw_deg for --add-to-layout")
    parser.add_argument("--native-facing", type=float, default=0.0,
                        help="native_facing_deg placeholder for --add-to-layout")
    args = parser.parse_args()

    if args.glob:
        name = args.name or Path(args.glob).parts[0]
        measured = calibrate(args.glob, args.samples)
        print(f"{name}  ({args.glob})")
        for key, value in measured.items():
            print(f"  {key:12} {value}")
        if args.add_to_layout:
            add_to_layout(name, args.glob, measured, args)
        elif args.json:
            args.json.write_text(json.dumps({name: measured}, indent=2))
            print(f"wrote {args.json}")
        return

    if args.add_to_layout:
        raise SystemExit("--add-to-layout needs --glob")

    hdr = f"{'sequence':11} {'frames':>7} {'floor_y_mm':>11} {'center_x_mm':>12} {'center_z_mm':>12} {'stature_m':>10}"
    print(hdr + "\n" + "-" * len(hdr))
    out = {}
    for name, pattern in SEQUENCES.items():
        c = out[name] = calibrate(pattern, args.samples)
        print(f"{name:11} {c['n_frames']:7d} {c['floor_y_mm']:11.1f} "
              f"{c['center_x_mm']:12.1f} {c['center_z_mm']:12.1f} {c['stature_mm'] / 1000:10.2f}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
