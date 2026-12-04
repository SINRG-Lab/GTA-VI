import argparse
import re
import json
import shutil
from pathlib import Path

import open3d as o3d

from vstream import config
from vstream.util import run, get_size_bytes, ensure_mtllib


parser = argparse.ArgumentParser(description="Draco encode/decode sweep over first N meshes in a folder")
parser.add_argument("--input-meshes", type=str, required=True, help="Folder containing mesh frames (.obj)")
parser.add_argument("--out-root", type=str, required=True, help="Output root directory for compressed results")
parser.add_argument("--dataset-name", type=str, required=True, help="Dataset name prefix for output files")
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--n-meshes", type=int, default=1, help="Process first N meshes (sorted by filename index)")
parser.add_argument("--cl", type=int, default=7, help="Draco compression level (cl)")
parser.add_argument("--do-decode", action="store_true", help="Also decode drc -> mesh")
args = parser.parse_args()

INPUT_DIR = Path(args.input_meshes)
if not INPUT_DIR.exists():
    raise FileNotFoundError(f"--input-meshes folder not found: {INPUT_DIR}")

OUT_ROOT = Path(args.out_root)
OUT_ROOT.mkdir(parents=True, exist_ok=True)

DATASET_NAME = args.dataset_name
FPS = args.fps
cl = args.cl
DO_DECODE = args.do_decode

# Sweep settings
compression_levels = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
OUT_EXT = "obj"

# Draco tools
DRACO_ENCODER = config.DRACO_ENCODER
DRACO_DECODER = config.DRACO_DECODER

def frame_token(stem: str) -> str | None:
    """Frame number as it appears in the filename, or None.

    The *last* digit run, not the first: names like UMA0_000900 carry a digit
    in the object name itself, and matching the first run would collapse every
    frame onto the same id.
    """
    runs = re.findall(r"\d+", stem)
    return runs[-1] if runs else None


# Load ALL meshes, then sort by frame number in filename (if any)
mesh_list = list(INPUT_DIR.glob("*.obj"))
mesh_list.sort(
    key=lambda p: int(frame_token(p.stem)) if frame_token(p.stem) else 10**18
)

if not mesh_list:
    raise RuntimeError(f"No .obj meshes found in: {INPUT_DIR}")

n = min(args.n_meshes, len(mesh_list))
mesh_list = mesh_list[:n]
print(f"Found {len(mesh_list)} meshes to process (n={n}).")

# Put everything under: out-root/<dataset-name>/geometry/
BASE_GEOM_ROOT = OUT_ROOT / "geometry" / DATASET_NAME
BASE_GEOM_ROOT.mkdir(parents=True, exist_ok=True)

for mesh_path in mesh_list:
    stem = mesh_path.stem
    frame_id = frame_token(stem) or stem

    OUT_ROOT_GEOMETRY = BASE_GEOM_ROOT / f"{DATASET_NAME}_{frame_id}"
    OUT_ROOT_GEOMETRY.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Processing frame {frame_id}: {mesh_path.name} ===")

    mesh_gt = o3d.io.read_triangle_mesh(str(mesh_path))
    if mesh_gt.is_empty():
        print(f"[WARN] Failed to load mesh: {mesh_path}, skipping.")
        continue

    num_triangles_gt = len(mesh_gt.triangles)
    num_vertices_gt = len(mesh_gt.vertices)
    print(f"GT mesh: {num_vertices_gt} vertices, {num_triangles_gt} triangles")

    # Material sidecar of the source mesh (some writers emit xxx.obj.mtl).
    mtl_src = mesh_path.with_suffix(".mtl")
    if not mtl_src.is_file():
        mtl_src = Path(str(mesh_path) + ".mtl")

    # Decoded OBJs reference the mtl by basename, so it has to sit beside them.
    # The decimation export used to drop one here as a side effect; copy it now.
    mtl_path = None
    if mtl_src.is_file():
        mtl_path = OUT_ROOT_GEOMETRY / mtl_src.name
        shutil.copyfile(mtl_src, mtl_path)
    else:
        print(f"[WARN] No .mtl beside {mesh_path.name}; decoded OBJs will be untextured.")

    stats_path = OUT_ROOT_GEOMETRY / "stats.jsonl"
    with stats_path.open("a") as fstats:
        for QP in compression_levels:
            tag = f"qp_{QP}"
            out_drc = OUT_ROOT_GEOMETRY / f"{DATASET_NAME}_{tag}.drc"
            out_decoded = OUT_ROOT_GEOMETRY / f"{DATASET_NAME}_{tag}_decoded.{OUT_EXT}"

            if out_drc.exists() and out_drc.stat().st_size > 0:
                print(f"[SKIP] {out_drc.name} exists ({out_drc.stat().st_size/1e6:.2f} MB)")
                continue

            # Draco encode
            encode_cmd = [
                DRACO_ENCODER,
                "-i", str(mesh_path),
                "-o", str(out_drc),
                "-qp", str(QP),
                "-cl", str(cl),
            ]
            run(encode_cmd)

            if DO_DECODE:
                decode_cmd = [
                    DRACO_DECODER,
                    "-i", str(out_drc),
                    "-o", str(out_decoded),
                ]
                run(decode_cmd)

                # Point the decoded OBJ at the mtl copied into this folder
                if mtl_path is not None:
                    ensure_mtllib(out_decoded, mtl_path.name)

            # Stats
            drc_bytes = get_size_bytes(out_drc)
            bpt = (drc_bytes * 8) / num_triangles_gt if num_triangles_gt > 0 else None
            bpv = (drc_bytes * 8) / num_vertices_gt if num_vertices_gt > 0 else None

            duration_sec = 1 / FPS
            bitrate_mbps = (drc_bytes * 8) / duration_sec / 1e6 if duration_sec > 0 else 0.0

            rec = {
                "frame_id": frame_id,
                #"mesh_path": str(mesh_path),
                "tag": tag,
                "tris": num_triangles_gt,
                "verts": num_vertices_gt,
                "qp": QP,
                "cl": cl,
                "bitrate_mbps": bitrate_mbps,
                "drc_size_bytes": drc_bytes,
                "bits_per_triangle": bpt,
                "bits_per_vertex": bpv,
            }
            fstats.write(json.dumps(rec) + "\n")
            fstats.flush()

    print(f"Stats appended to: {stats_path}")

print("\nDone.")
