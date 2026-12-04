from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator

import numpy as np

from .manifest import DatasetManifest
from .protocol import decode_connection, decode_frame, iter_messages
from .reconstruction import PointCloud, ReconstructionState
from .server import DracoCodec


def replay_packets(
    packet_path: Path,
    *,
    manifest_path: Path | None = None,
    decoder: DracoCodec | None = None,
) -> Iterator[tuple[int, dict[int, PointCloud]]]:
    decoder = decoder or DracoCodec()
    with Path(packet_path).open("rb") as stream:
        messages = iter(iter_messages(stream))
        try:
            header = decode_connection(next(messages))
        except StopIteration as error:
            raise ValueError("packet capture has no connection header") from error
        if manifest_path is not None:
            manifest = DatasetManifest.load(manifest_path)
            if manifest.calibration_hash != header.calibration_hash:
                raise ValueError(
                    "packet calibration does not match dataset manifest: "
                    f"{header.calibration_hash} != {manifest.calibration_hash}"
                )
        state = ReconstructionState(header)
        for payload in messages:
            frame = decode_frame(payload)
            yield frame.frame_id, state.apply(frame, decoder.decode)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministically replay a captured ORBIT point stream")
    parser.add_argument("--packets", type=Path, required=True)
    parser.add_argument("--dataset-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--draco-decoder", default="draco_decoder")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    summary_path = args.output_dir / "replay_frames.jsonl"
    codec = DracoCodec(decoder=args.draco_decoder)
    with summary_path.open("w", encoding="utf-8") as summary:
        for frame_id, objects in replay_packets(
            args.packets, manifest_path=args.dataset_manifest, decoder=codec
        ):
            np.savez_compressed(
                args.output_dir / f"frame_{frame_id:06d}.npz",
                **{
                    f"object_{object_id}_{kind}": data
                    for object_id, cloud in objects.items()
                    for kind, data in (("positions", cloud.positions), ("colors", cloud.colors))
                },
            )
            summary.write(json.dumps({
                "frame_id": frame_id,
                "point_count": sum(cloud.point_count for cloud in objects.values()),
                "objects": {str(key): value.point_count for key, value in objects.items()},
            }, separators=(",", ":")) + "\n")
            count += 1
            if args.frames is not None and count >= args.frames:
                break
    print(f"replayed {count} dependency-complete frames into {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
