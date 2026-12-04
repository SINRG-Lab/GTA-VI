import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def load_json(path: Path):
    with open(path, "r") as f:
        return json.load(f)


def safe_scalar(x):
    if isinstance(x, list):
        return float(x[0]) if len(x) else float("nan")
    return float(x)


def parse_frame_id(s: str) -> int | None:
    """
    Parse frame index from a string.
    Supports: dancer_0001, fr0001, frame_001, etc.
    """
    patterns = [
        r"(?:^|_)(\d{4,6})(?:$|_|\.)",  # _0001.
        r"fr(\d{1,6})",                 # fr0001
        r"frame[_-]?(\d{1,6})",         # frame_1
    ]
    for pat in patterns:
        m = re.search(pat, s)
        if m:
            return int(m.group(1))
    return None


def extract_frame_id(j: dict, rd_path: Path, frame_from: str) -> int:
    """
    frame_from:
      - json: expects j["frame"] or j["frame_id"]
      - view_file: parses from j["view_file"]
      - rd_filename: parses from rd_path.name
      - auto: try json -> view_file -> rd_filename
    """
    def from_json():
        if "frame_id" in j:
            return int(j["frame_id"])
        if "frame" in j:
            return int(j["frame"])
        return None

    def from_view_file():
        vf = str(j.get("view_file", ""))
        return parse_frame_id(vf) if vf else None

    def from_rd_filename():
        return parse_frame_id(rd_path.name)

    if frame_from == "json":
        fid = from_json()
    elif frame_from == "view_file":
        fid = from_view_file()
    elif frame_from == "rd_filename":
        fid = from_rd_filename()
    elif frame_from == "auto":
        fid = from_json() or from_view_file() or from_rd_filename()
    else:
        raise ValueError(frame_from)

    if fid is None:
        raise ValueError(
            f"Cannot infer frame_id for {rd_path}. "
            f"Add frame_id to json or make view_file/filename contain frame number."
        )
    return fid


def extract_view_id(j: dict, rd_path: Path) -> str:
    vf = j.get("view_file", "")
    if vf:
        return Path(vf).stem  # e.g., view_00
    # fallback: parse from rd filename
    m = re.search(r"(view[_-]?\d+)", rd_path.stem)
    return m.group(1) if m else "unknown_view"


def build_gcs_map(gcs_json: dict) -> dict[int, float]:
    m = {}
    for item in gcs_json.get("per_frame_gcs", []):
        m[int(item["frame"])] = float(item["gcs"])
    return m


def load_vca_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rd_dir", type=str, required=True, help="Folder containing RD jsons (recursive)")
    ap.add_argument("--gcs_json", type=str, required=True, help="Geometry feature json with per_frame_gcs")
    ap.add_argument("--vca_csv", type=str, required=True, help="Texture VCA csv with POC column")
    ap.add_argument("--out_quality_csv", type=str, required=True)
    ap.add_argument("--out_bitrate_csv", type=str, required=True)
    ap.add_argument("--start_idx", type=int, required=True)

    ap.add_argument("--dataset", type=str, default=None)
    ap.add_argument("--use_avail_only", action="store_true")

    ap.add_argument("--frame_from", type=str, default="auto",
                    choices=["auto", "json", "view_file", "rd_filename"],
                    help="Where to infer frame_id from")

    ap.add_argument("--poc_offset", type=int, default=-1,
                    help="POC = frame_id + poc_offset. If frame starts at 1 and POC at 0, use -1.")
    ap.add_argument("--tex_cols", type=str, default="ALL",
                    help="Texture feature columns: ALL or comma-separated list (excluding POC).")
    args = ap.parse_args()

    rd_dir = Path(args.rd_dir)
    rd_paths = sorted(rd_dir.rglob("*.json"))
    if not rd_paths:
        raise FileNotFoundError(f"No .json under {rd_dir}")

    gcs_map = build_gcs_map(load_json(Path(args.gcs_json)))

    vca_df = load_vca_csv(Path(args.vca_csv))
    if "POC" not in vca_df.columns:
        raise ValueError("VCA CSV must include 'POC' column.")
    vca_by_poc = vca_df.set_index("POC")

    if args.tex_cols.strip().upper() == "ALL":
        tex_cols = []
        for c in vca_df.columns:
            if c == "POC":
                continue
            if pd.api.types.is_numeric_dtype(vca_df[c]):
                tex_cols.append(c)
    else:
        tex_cols = [c.strip() for c in args.tex_cols.split(",") if c.strip()]
        missing = [c for c in tex_cols if c not in vca_df.columns]
        if missing:
            raise ValueError(f"Missing tex_cols in VCA CSV: {missing}")

    all_rows = []
    dropped = {"no_frame": 0, "no_gcs": 0, "no_vca": 0, "avail": 0}

    for rd_path in rd_paths:
        j = load_json(rd_path)
        # 1 json = one viewpoint, one frame, multiple reps
        try:
            frame_id = extract_frame_id(j, rd_path, args.frame_from)
        except Exception:
            dropped["no_frame"] += 1
            continue

        view_id = extract_view_id(j, rd_path)

        gcs = gcs_map.get(frame_id - args.start_idx + 1, None)
        #print(gcs)
        if gcs is None:
            dropped["no_gcs"] += 1
            continue

        poc = frame_id - args.start_idx + 1 + args.poc_offset
        if poc not in vca_by_poc.index:
            dropped["no_vca"] += 1
            continue

        tex_feat = vca_by_poc.loc[poc, tex_cols]
        tex_feat_dict = {f"tex_{k}": float(tex_feat[k]) for k in tex_cols}

        mean_dist = safe_scalar(j.get("mean_dist", np.nan))
        portion = safe_scalar(j.get("portion", np.nan))

        for rep in j.get("reps", []):

            if args.use_avail_only and int(rep.get("avail", 1)) != 1:
                dropped["avail"] += 1
                continue

            row = {
                "dataset": args.dataset if args.dataset is not None else j.get("dataset", ""),
                #"rd_file": str(rd_path),

                "frame_id": int(frame_id),
                "poc": int(poc),
                "view_id": str(view_id),
                #"view_file": j.get("view_file", ""),

                # viewpoint
                "mean_dist": float(mean_dist),
                "portion": float(portion),

                # settings
                "resolution": float(rep["resolution"]),
                "crf": float(rep["crf"]),
                "qp": float(rep["qp"]),

                # geometry feature
                "gcs": float(gcs),

                # targets
                "quality": float(rep.get("quality", np.nan)),
                "bitrate_mbps": float(rep.get("bitrate_mbps", np.nan)),
                # Deliberately NOT emitted: tex_/geo_bitrate_mbps are components
                # of the bitrate target, and the tex_ prefix is how texture
                # FEATURES are selected downstream - keeping them leaks the
                # target into the feature set. Splitting the prediction into a
                # texture head and a geometry head was measured and was worse
                # (LODO MAE 2.16 vs 1.18), so there is no reason to carry them.
                #"tex_bitrate_mbps": float(rep.get("tex_bitrate_mbps", np.nan)),
                #"geo_bitrate_mbps": float(rep.get("geo_bitrate_mbps", np.nan)),

                "rep_id": rep.get("rep_id", ""),
                #"avail": int(rep.get("avail", 1)),
            }
            row.update(tex_feat_dict)
            all_rows.append(row)
    df_all = pd.DataFrame(all_rows).replace([np.inf, -np.inf], np.nan)
    #print(df_all)
    # ---------------------------
    # QUALITY table: per-(frame, view, rep)
    # ---------------------------
    df_q = df_all.dropna(subset=["quality"]).copy()
    df_q = df_q.drop(columns=["rep_id", "tex_bitrate_mbps", "geo_bitrate_mbps"], errors="ignore")
    out_q = Path(args.out_quality_csv)
    out_q.parent.mkdir(parents=True, exist_ok=True)
    df_q.to_csv(out_q, index=False)

    # ---------------------------
    # BITRATE table: per-(frame, rep) (dedup across views)
    # ---------------------------
    df_b = df_all.dropna(subset=["bitrate_mbps"]).copy()
    # Sort so "first" is stable
    df_b = df_b.sort_values(["frame_id", "rep_id", "view_id"])
    df_b = df_b.drop_duplicates(subset=["frame_id", "rep_id"], keep="first").copy()
    # Remove viewpoint info to avoid leakage / spurious learning
    df_b = df_b.drop(columns=["mean_dist", "portion", "rep_id", "view_id", "quality"], errors="ignore")

    out_b = Path(args.out_bitrate_csv)
    out_b.parent.mkdir(parents=True, exist_ok=True)
    df_b.to_csv(out_b, index=False)

    print(f"Saved quality table: {out_q} rows={len(df_q)}")
    print(f"Saved bitrate table: {out_b} rows={len(df_b)}")
    print(f"tex_cols={len(tex_cols)} gcs=yes")
    print("Dropped:", dropped)


if __name__ == "__main__":
    main()
