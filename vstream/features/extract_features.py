from vstream import config
from vstream.features.measure_mesh_complexity import mesh_metrics
import argparse
import open3d as o3d
import numpy as np
import os
import re
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--compressed-path", type=Path, required=True)
ap.add_argument("--gt-path", type=Path, required=True)
ap.add_argument("--dataset", type=str, required=True)
# %% escapes for argparse's %-formatting of help strings
ap.add_argument("--png-pattern", type=str, default=None,
                help="Source PNG basename pattern, e.g. UMA0_%%06d.png. "
                     "Defaults to <dataset>_fr%%04d.png.")

args = ap.parse_args()

def compute_gcs_from_mesh(mesh, label=""):
    m = mesh_metrics(mesh)

    # A zero denominator means the mesh carries no usable area or adjacency
    # (empty, fully degenerate, or every triangle isolated). Skip it rather than
    # dividing by zero partway through a 600-frame sequence.
    if m["surface_area_m2"] <= 0 or m["tri_area_mean_m2"] <= 0 or m["dihedral_mean_deg"] <= 0:
        print(f"[WARN] degenerate mesh, GCS undefined{f' for {label}' if label else ''}: "
              f"area={m['surface_area_m2']:.6g} tri_area_mean={m['tri_area_mean_m2']:.6g} "
              f"dihedral_mean={m['dihedral_mean_deg']:.6g} "
              f"(verts={m['vertex_count']} tris={m['triangle_count']})")
        return float("nan")

    triangle_density = m["triangle_count"]/m["surface_area_m2"]
    irregularity = 1 + 0.5* m["tri_area_std_m2"]/m["tri_area_mean_m2"] + 0.5* m["dihedral_std_deg"]/m["dihedral_mean_deg"]
    global_scale = np.log(1 + m["surface_area_m2"])
    GCS = triangle_density * irregularity * global_scale
    print("Geometry Complexity Score (GCS):", GCS)
    return GCS


def load_mesh_sequence(mesh_dir):
    # Trailing digit run: covers both dancer_fr0001.obj and UMA0_000900.obj
    pattern = re.compile(r"(\d+)\.obj$")

    files = []
    for f in os.listdir(mesh_dir):
        if not f.endswith(".obj"):
            continue

        m = pattern.search(f)
        if m:
            files.append((int(m.group(1)), f))

    files.sort()
    return [os.path.join(mesh_dir, f[1]) for f in files]


def compute_gcs_dataset(mesh_dir, group_size=30):
    mesh_files = load_mesh_sequence(mesh_dir)
    print(f"Found {len(mesh_files)} mesh files in {mesh_dir}")

    gcs_values = []
    for path in mesh_files:
        mesh = o3d.io.read_triangle_mesh(path, enable_post_processing=True)
        gcs_values.append(compute_gcs_from_mesh(mesh, label=os.path.basename(path)))

    gcs_values = np.array(gcs_values)

    grouped = []
    for i in range(0, len(gcs_values), group_size):
        chunk = gcs_values[i:i + group_size]
        # nanmean: one skipped frame must not void the whole group's average
        grouped.append(np.nanmean(chunk) if not np.all(np.isnan(chunk)) else np.nan)

    return gcs_values, grouped

compressed_path = args.compressed_path
dataset = args.dataset
mesh_dir = args.gt_path / dataset
per_frame_gcs, group_gcs = compute_gcs_dataset(mesh_dir)

# Save GCS results
work_dir = compressed_path / "features" / dataset
os.makedirs(work_dir, exist_ok=True)


def save_gcs_to_json(
        per_frame_gcs,
        group_gcs,
        work_dir,
        dataset_name,
        group_size=30
):
    os.makedirs(work_dir, exist_ok=True)

    per_frame_gcs = np.asarray(per_frame_gcs)
    group_gcs = np.asarray(group_gcs)

    gcs_data = {
        "dataset": dataset_name,
        "group_size": group_size,
        "num_frames": int(len(per_frame_gcs)),

        "per_frame_gcs": [
            {
                "frame": int(i + 1),
                "gcs": float(per_frame_gcs[i])
            }
            for i in range(len(per_frame_gcs))
            if not np.isnan(per_frame_gcs[i])
        ],

    }

    out_path = os.path.join(work_dir, "gcs_results.json")
    with open(out_path, "w") as f:
        json.dump(gcs_data, f, indent=2)

    print(f"[OK] GCS saved to {out_path}")


print("Per-frame GCS:", per_frame_gcs)
print("30-frame average GCS:", group_gcs)
save_gcs_to_json(
    per_frame_gcs,
    group_gcs,
    work_dir=work_dir,
    dataset_name=os.path.basename(mesh_dir),
    group_size=30
)

# VCA computation
import subprocess

VCA_BIN = config.VCA_BIN


def load_texture_indices(png_dir):
    """
    Return sorted frame indices like [1,2,3,...]
    """
    pattern = re.compile(r"(\d+)\.png$")
    indices = []

    for f in os.listdir(png_dir):
        m = pattern.search(f)
        if m:
            indices.append(int(m.group(1)))

    indices.sort()
    return indices


def pngs_to_y4m(png_dir, start_idx, num_frames, out_y4m, fps=30):
    """
    Convert consecutive PNGs to Y4M
    """
    if args.png_pattern:
        pattern = os.path.join(png_dir, args.png_pattern)
    elif dataset == "basketball":
        pattern = os.path.join(png_dir, f"{dataset}_player_fr%04d.png")
    else:
        pattern = os.path.join(png_dir, f"{dataset}_fr%04d.png")
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate", str(fps),
        "-start_number", str(start_idx),
        "-i", pattern,
        "-frames:v", str(num_frames),
        "-pix_fmt", "yuv420p",
        out_y4m
    ]

    subprocess.run(cmd, check=True)


def run_vca(y4m_path, csv_out):
    cmd = [
        VCA_BIN,
        "--input", y4m_path,
        "--complexity-csv", csv_out
    ]
    subprocess.run(cmd, check=True)


def compute_vca_dataset(png_dir, work_dir, group_size=60):
    os.makedirs(work_dir, exist_ok=True)

    frame_indices = load_texture_indices(png_dir)
    print(frame_indices)
    print(f"Found {len(frame_indices)} frames")

    results = []

    for i in range(0, len(frame_indices), group_size):
        group = frame_indices[i:i + group_size]
        if len(group) < group_size:
            break

        group_id = i // group_size
        print(f"Group {group_id}")
        y4m_path = os.path.join(work_dir, f"group_{group_id:02d}.y4m")
        csv_path = os.path.join(work_dir, f"group_{group_id:02d}.csv")

        pngs_to_y4m(
            png_dir,
            start_idx=group[0],
            num_frames=group_size,
            out_y4m=y4m_path
        )

        run_vca(y4m_path, csv_path)
        os.remove(y4m_path)
        results.append(csv_path)

    return results


png_dir = mesh_dir

csvs = compute_vca_dataset(png_dir, work_dir, group_size=30)
print("Generated CSVs:", csvs)
