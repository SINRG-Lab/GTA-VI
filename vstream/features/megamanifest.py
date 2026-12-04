#!/usr/bin/env python3
import argparse
import json
from itertools import product
from pathlib import Path


def parse_list(s):
    """
    Parse comma-separated CLI argument into a list of int / float.
    """
    vals = []
    for x in s.split(","):
        x = x.strip()
        try:
            vals.append(int(x))
        except ValueError:
            vals.append(float(x))
    return vals


def make_tag(resolution, crf, qp):
    """
    Create a stable representation tag.
    Example: w720_crf25_qp8
    """
    return f"w{resolution}_crf{crf}_qp{qp}"


def build_megamanifest(args):
    resolutions = parse_list(args.resolutions)
    crfs = parse_list(args.crfs)
    qps = parse_list(args.qps)

    entries = []
    for res, crf, qp in product(resolutions, crfs, qps):
        entry = {
            "resolution": res,
            "crf": crf,
            "qp": qp,
            "tag": make_tag(res, crf, qp),
        }
        entries.append(entry)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "megamanifest.json"
    out_path.write_text(json.dumps(entries, indent=2))

    print(f"[MegaManifest] Saved {len(entries)} representations to {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Generate mega-manifest for volumetric streaming")

    ap.add_argument("--out_dir", type=str, required=True,
                    help="Output directory for megamanifest.json")

    # Defaults mirror the encoder sweeps exactly (compress_texture's
    # resolution/crf levels and compress_geometry's qp levels) so every rep the
    # ladder may choose is one the packager can actually produce.
    ap.add_argument("--resolutions", type=str,
                    default="240,360,480,720,960,1440,1920",
                    help="Comma-separated resolutions (e.g. 240,360,720)")

    ap.add_argument("--crfs", type=str,
                    default="20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36",
                    help="Comma-separated CRF values")

    ap.add_argument("--qps", type=str,
                    default="4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15",
                    help="Comma-separated geometry QP values")

    args = ap.parse_args()
    build_megamanifest(args)


if __name__ == "__main__":
    main()
