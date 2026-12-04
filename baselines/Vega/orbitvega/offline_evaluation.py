"""Create the representation-side report for Vega's 30-frame evaluation.

Runtime/viewpoint metrics come from the Quest run. This companion report is
computed from the trained catalog and therefore uses the real Vega bitstream
sizes rather than the larger portable Quest export.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from baselines.Vega.orbitvega.export_quest import QUEST_FRAME_LIMIT


def summarize(prepared_dir: Path, objects: set[str] | None = None) -> dict:
    prepared_dir = Path(prepared_dir)
    catalog = json.loads((prepared_dir / "catalog.json").read_text(encoding="utf-8"))
    selected = [value for value in catalog["objects"]
                if not objects or value["name"] in objects]
    missing = (objects or set()) - {value["name"] for value in selected}
    if missing:
        raise ValueError(f"unknown objects: {', '.join(sorted(missing))}")
    if not selected:
        raise ValueError("no Vega objects selected")
    rows = []
    for value in selected:
        if int(value["frame_count"]) < QUEST_FRAME_LIMIT:
            raise ValueError(f"{value['name']} has fewer than 30 trained frames")
        sizes = [int(item) for item in value["frame_bytes"][:QUEST_FRAME_LIMIT]]
        points = [int(item) for item in value["gaussians_per_frame"][:QUEST_FRAME_LIMIT]]
        rows.append({
            "object": value["name"],
            "frames": QUEST_FRAME_LIMIT,
            "encoded_bytes": sum(sizes),
            "encoded_mbps": sum(sizes) * 8 / 1_000_000,
            "mean_gaussians": sum(points) / len(points),
            "mean_encoder_psnr_db": float(value["mean_psnr_db"]),
        })
    total = sum(row["encoded_bytes"] for row in rows)
    return {
        "schemaVersion": 1,
        "baseline": "Vega",
        "evaluation": "offline-only",
        "frames": QUEST_FRAME_LIMIT,
        "fps": 30,
        "durationSeconds": 1.0,
        "objects": rows,
        "scene": {
            "objectCount": len(rows),
            "encodedBytes": total,
            "encodedMbps": total * 8 / 1_000_000,
        },
    }


def write_report(report: dict, output_dir: Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "vega_offline_30frames.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "vega_offline_30frames.csv").open("w", newline="",
                                                           encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(report["objects"][0]))
        writer.writeheader()
        writer.writerows(report["objects"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize Vega's fixed 30-frame offline run")
    parser.add_argument("--prepared-dir", type=Path,
                        default=Path("results/vega-gaussian/prepared-final"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/vega-offline"))
    parser.add_argument("--objects", nargs="+")
    args = parser.parse_args(argv)
    report = summarize(args.prepared_dir,
                       set(args.objects) if args.objects else None)
    write_report(report, args.output_dir)
    print(f"wrote {args.output_dir / 'vega_offline_30frames.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
