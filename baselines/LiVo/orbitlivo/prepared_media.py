"""Bake and serve full-view LiVo color and depth clips."""
import math
import json
from pathlib import Path

import numpy as np

from baselines.DeltaStream.orbitstream.protocol import (
    LivoObjectSegment, LivoSegment, encode_livo_segment, frame_message,
)
from .depth_silhouette import LIVE_HEADER


def encoding_settings(server):
    return dict(color_encoder=server.encoder, preset=server.preset, nvenc_preset=server.nvenc_preset,
                cpu_threads=server.cpu_threads_per_encode, fps=server.package["fps"],
                depth_encoder=server.package.get("gst_depth_encoder", "nvcudah265enc"),
                split_mode=server.split_mode)


def source_key(obj):
    # The onstage and offstage rigs may use different extrinsics but must
    # resolve to the same captured camera frames for byte reuse.
    return (obj.source_start_frame, obj.source_frame_count, obj.master_loop_frames,
            tuple((c.camera_id, *obj.image_paths(Path(), 0, c.camera_id)) for c in obj.cameras))


class PreparedMedia:
    def __init__(self, root, representation_objects, calibrations, fps):
        self.root = root
        index = json.loads((root / "index.json").read_text())
        if index["encoding_settings"]["fps"] != fps:
            raise ValueError("Prepared LiVo frame rate differs from the package")
        self.entries = {}
        self.keys = {level: {oid: source_key(obj) for oid, obj in objects.items()}
                     for level, objects in representation_objects.items()}
        for entry in index["segments"]:
            level = entry["representation_id"]
            if index["calibrations"][str(level)] != calibrations[level].calibration_hash:
                raise ValueError("Prepared LiVo media and source calibration differ")
            obj = next((obj for obj in calibrations[level].objects if obj.name == entry["subject"]), None)
            if obj is None:
                raise ValueError("Unknown prepared LiVo capture")
            key = source_key(obj)
            if key not in self.keys[level].values():
                continue
            for field in ("color", "depth"):
                path = root / entry[field]
                size = path.stat().st_size
                if size <= 0 or size != entry["metrics"][field + "_bytes"]:
                    raise ValueError(f"Prepared LiVo clip size differs from index: {path}")
            self.entries[level, entry["start"], entry["frames"], key] = entry

        empty = LivoSegment(0, 0, 0, 0, 1, ())
        self.segment_header_bytes = len(frame_message(encode_livo_segment(empty)))
        record = LivoObjectSegment(0, 0, 1, b"x", b"x", 0)
        single = frame_message(encode_livo_segment(LivoSegment(0, 0, 0, 0, 1, (record,))))
        self.record_header_bytes = len(single) - self.segment_header_bytes - 2
        self.fps = fps

    def entry(self, level, start, count, key):
        try:
            return self.entries[level, start, count, key]
        except KeyError:
            raise ValueError(f"Missing prepared LiVo clip at level {level + 1}, "
                             f"source frame {start}, length {count}") from None

    def scene_costs(self, start, count, object_ids=None):
        """Exact framed packet rates for the placements in this segment."""
        ids = tuple(self.keys[0] if object_ids is None else object_ids)
        costs = []
        for level in sorted(self.keys):
            size = self.segment_header_bytes + len(ids) * self.record_header_bytes
            for oid in ids:
                metrics = self.entry(level, start, count, self.keys[level][oid])["metrics"]
                size += metrics["color_bytes"] + metrics["depth_bytes"]
            costs.append(math.ceil(size * 8 * self.fps / (count * 1000)))
        return tuple(costs)

    def read_scene(self, objects, level, start, count, master_start):
        records, metrics = [], []
        for obj in objects:
            entry = self.entry(level, start, count, self.keys[level][obj.object_id])
            color = (self.root / entry["color"]).read_bytes()
            depth = (self.root / entry["depth"]).read_bytes()
            records.append(LivoObjectSegment(obj.object_id, master_start, count, color, depth, level))
            metrics.append(dict(entry["metrics"], object=obj.name, object_id=obj.object_id,
                                prepared_media_hit=True, color_encode_ns=0, depth_encode_ns=0,
                                source_prepare_ns=0))
        return records, metrics


def index_segments(root, server):
    segments = []
    for path in sorted(root.glob("level_*/*/metrics.json")):
        for m in json.loads(path.read_text())["objects"]:
            if m["kept_valid_pixels"] != m["source_valid_pixels"]:
                continue
            name = m["object"]
            depth = path.parent / (name + ".lds")
            color = path.parent / (name + ".mp4")
            with depth.open("rb") as stream:
                magic, _, _, views, count = LIVE_HEADER.unpack(stream.read(LIVE_HEADER.size))
                if magic != b"LDS1":
                    raise ValueError(f"Invalid depth payload {depth}")
                ranges = np.frombuffer(stream.read(4*views), "<u2").reshape(views, 2)
            segments.append(dict(subject=name, representation_id=m["representation_id"],
                                 start=int(path.parent.name), frames=count, ranges=ranges.tolist(),
                                 color=str(color.relative_to(root)), depth=str(depth.relative_to(root)), metrics=m))
    index = dict(encoding_settings=encoding_settings(server), calibrations={i: m.calibration_hash for i, m in server.representation_manifests.items()},
                 segments=segments)
    (root / "index.json").write_text(json.dumps(index, separators=(",", ":")) + "\n")


def bake(package, output):
    """Bake one complete-view segment per source, sharing it across placements."""
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    from .pipeline import DepthSplitController
    from .server import LivoOnDemandServer, _scene_split_updates

    server = LivoOnDemandServer(package, prepared_only=False)
    if not server.silhouette:
        raise ValueError("Select lossy depth and silhouette in the package first")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging, ThreadPoolExecutor(server.encode_workers) as pool:
        root = Path(staging) / "media"
        for level, rep in enumerate(server.representations):
            controller = DepthSplitController(split=server.package["depth_split"])
            unique = {}
            for obj in server.representation_objects[level].values():
                unique.setdefault(source_key(obj), obj)
            for start in range(server.start_frame, server.start_frame + server.frame_count, server.segment_frames):
                stop = min(server.start_frame + server.frame_count, start + server.segment_frames)
                folder = root / rep["name"] / f"{start:02d}"
                folder.mkdir(parents=True)
                metrics = {}
                with tempfile.TemporaryDirectory() as work:
                    for key, obj in unique.items():
                        rec, stat = server._encode_object(obj.object_id, level, tuple(range(start, stop)),
                                                          None, Path(work), 0, pool, controller.split,
                                                          server.level_costs_kbps[level])
                        (folder / (obj.name + ".lds")).write_bytes(rec.depth)
                        (folder / (obj.name + ".mp4")).write_bytes(rec.color)
                        metrics[key] = stat
                stats = [metrics[source_key(obj)] for obj in server.representation_objects[level].values()]
                updates = _scene_split_updates(controller, stats)
                (folder / "metrics.json").write_text(json.dumps(dict(objects=list(metrics.values()),
                                                                     split_updates=updates)) + "\n")
        index_segments(root, server)
        root.rename(output)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=bake.__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bake(args.package, args.output)
