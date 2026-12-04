from __future__ import annotations

import argparse
import json
from pathlib import Path

from .ladder import DEFAULT_DATASET_ROOT, OrbitPointCloudLadder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and describe the ORBIT point-cloud ladder")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    args = parser.parse_args(argv)
    print(json.dumps(OrbitPointCloudLadder(args.dataset_root).describe(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

