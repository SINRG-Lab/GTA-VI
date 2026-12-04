from __future__ import annotations

import argparse
import json
from pathlib import Path

from baselines.ViVo.orbitvivo.ladder import DEFAULT_DATASET_ROOT, OrbitPointCloudLadder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate NAVA's reused ORBIT/ViVo assets")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    ladder = OrbitPointCloudLadder(args.dataset_root)
    catalog_path = args.prepared_dir.expanduser().resolve() / "catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    level_names = [value.name for value in ladder.representations]
    prepared_levels = [value["name"] for value in catalog.get("representations", [])]
    if prepared_levels != level_names:
        raise ValueError(
            f"prepared representations {prepared_levels} do not match ladder {level_names}"
        )
    object_names = {obj.name for obj in ladder.objects}
    prepared_objects = {value["name"] for value in catalog.get("objects", [])}
    if not prepared_objects or not prepared_objects <= object_names:
        raise ValueError("prepared catalog objects do not match the ORBIT ladder")
    print(json.dumps({
        "dataset": ladder.describe(),
        "prepared_catalog": str(catalog_path),
        "grid": int(catalog["grid"]),
        "objects": sorted(prepared_objects),
        "reuse_only": True,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
