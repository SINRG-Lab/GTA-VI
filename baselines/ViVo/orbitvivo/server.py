from __future__ import annotations

import argparse
import contextlib
import json
import socket
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np

from baselines.DeltaStream.orbitstream.manifest import CameraCalibration
from baselines.DeltaStream.orbitstream.protocol import (
    ConnectionHeader,
    Frame,
    FrameRecord,
    FrameType,
    HeaderObject,
    StreamMode,
    TileAbrCatalog,
    TileAbrObject,
    TileAbrTile,
    decode_feedback,
    encode_connection,
    encode_frame,
    frame_message,
    read_message,
)
from baselines.objects import select_objects

from .ladder import DEFAULT_DATASET_ROOT, OrbitPointCloudLadder
from .tile_ladder import TileCatalogLadder
from .selector import ViewState, ViVoSelector


def _identity_camera(camera_id: int, width: int, height: int) -> CameraCalibration:
    return CameraCalibration(
        camera_id,
        width,
        height,
        1.0,
        1.0,
        0.0,
        0.0,
        tuple(tuple(float(value) for value in row) for row in np.eye(4)),
    )


class ViVoServer:
    """Streams prepared ORBIT tiles with ViVo's DV/VV/OV/throughput policy."""

    def __init__(
        self,
        dataset_root: Path,
        prepared_dir: Path,
        output_dir: Path,
        *,
        fps: float = 30.0,
        bandwidth_mbps: float = 100.0,
        save_packets: bool = False,
        objects: Sequence[str] | None = None,
        tile_catalog_ladder: bool = False,
    ):
        self.prepared_dir = Path(prepared_dir).resolve()
        # Two metadata sources, chosen explicitly rather than by fallback. A
        # silent fallback would let a run change where its object and level
        # metadata came from without saying so, and that is exactly the kind
        # of difference that must never be invisible in a comparison.
        if tile_catalog_ladder:
            self.ladder = TileCatalogLadder(self.prepared_dir, fps=fps)
        else:
            self.ladder = OrbitPointCloudLadder(dataset_root)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.catalog = json.loads((self.prepared_dir / "catalog.json").read_text(encoding="utf-8"))
        self.grid = int(self.catalog["grid"])
        if self.grid != 4:
            raise ValueError("the Quest ViVo client currently requires a 4x4x4 grid")
        prepared_names = {str(value["name"]) for value in self.catalog["objects"]}
        self.objects = select_objects(
            tuple(obj for obj in self.ladder.objects if obj.name in prepared_names),
            objects,
            source=str(self.prepared_dir / "catalog.json"),
        )
        self.fps = float(fps)
        self.default_bandwidth_mbps = float(bandwidth_mbps)
        self.save_packets = bool(save_packets)
        self.selector = ViVoSelector(self.grid)
        self._feedback_lock = threading.Lock()
        self._stop = threading.Event()
        self._view: ViewState | None = None
        self._bandwidth_mbps = self.default_bandwidth_mbps
        self._client_selection: dict[int, dict[int, int]] | None = None
        self._feedback_count = 0
        # Each object is independent for metadata lookup, selection, and tile
        # reads. A persistent pool overlaps those disk operations and avoids
        # serially opening hundreds of small files for every frame.
        self._workers = ThreadPoolExecutor(
            max_workers=min(len(self.objects), 9),
            thread_name_prefix="vivo-frame",
        )
        self._sequence_tiles = self._load_sequence_tiles()

    def _load_sequence_tiles(self) -> dict[int, tuple[dict, ...]]:
        """Return sequence-wide occupancy and sizes for every spatial cell.

        New catalogues contain these values directly. Existing prepared data
        remains usable: scan its already-generated frame metadata at startup,
        without re-encoding or rewriting any Draco tile.
        """
        catalog_objects = {
            int(value["object_id"]): value for value in self.catalog["objects"]
        }
        cached: dict[int, tuple[dict, ...]] = {}
        valid = True
        for obj in self.objects:
            values = catalog_objects[obj.object_id].get("sequence_tiles")
            if (not isinstance(values, list) or len(values) != self.grid**3
                    or any(
                        len(value.get("representation_max_bytes", ()))
                        != len(self.ladder.representations)
                        for value in values
                    )):
                valid = False
                break
            cached[obj.object_id] = tuple(values)
        if valid:
            return cached

        print(
            "prepared catalog has frame-zero occupancy only; scanning metadata "
            "for sequence-wide tile occupancy (no Draco regeneration)",
            flush=True,
        )

        def scan_object(obj):
            stats = [
                {
                    "tile_id": tile_id,
                    "max_point_count": 0,
                    "representation_max_bytes": [0] * len(self.ladder.representations),
                }
                for tile_id in range(self.grid**3)
            ]
            for level in range(len(self.ladder.representations)):
                for offset in range(obj.source_frame_count):
                    metadata = self._frame_metadata(level, obj, offset)
                    for tile in metadata["tiles"]:
                        tile_id = int(tile["tile_id"])
                        stats[tile_id]["representation_max_bytes"][level] = max(
                            stats[tile_id]["representation_max_bytes"][level],
                            int(tile["bytes"]),
                        )
                        if level == 0:
                            stats[tile_id]["max_point_count"] = max(
                                stats[tile_id]["max_point_count"],
                                int(tile["point_count"]),
                            )
            return obj.object_id, tuple(stats)

        result = dict(self._workers.map(scan_object, self.objects))
        active = sum(
            value["max_point_count"] > 0
            for values in result.values()
            for value in values
        )
        print(
            f"sequence-wide tile catalog ready: {active}/"
            f"{len(self.objects) * self.grid**3} cells can become occupied",
            flush=True,
        )
        return result

    def _header(self) -> ConnectionHeader:
        manifest = self.ladder.highest.manifest
        cameras = tuple(_identity_camera(tile, manifest.width, manifest.height) for tile in range(self.grid**3))
        abr_objects = []
        for obj in self.objects:
            sequence_tiles = self._sequence_tiles[obj.object_id]
            abr_objects.append(TileAbrObject(
                obj.object_id,
                obj.bounds_min,
                obj.bounds_max,
                tuple(
                    TileAbrTile(
                        tile_id,
                        int(sequence_tiles[tile_id]["max_point_count"]),
                        tuple(int(value) for value in
                              sequence_tiles[tile_id]["representation_max_bytes"]),
                    )
                    for tile_id in range(self.grid**3)
                ),
            ))
        return ConnectionHeader(
            StreamMode.VIVO,
            manifest.width,
            manifest.height,
            int(round(self.fps * 1000)),
            1000,
            manifest.block_size,
            tuple(HeaderObject(obj.object_id, obj.name, obj.source_frame_count, cameras) for obj in self.objects),
            manifest.calibration_hash,
            TileAbrCatalog(
                self.grid,
                tuple(value.point_ratio for value in self.ladder.representations),
                tuple(abr_objects),
            ),
        )

    def _frame_metadata(self, representation: int, obj, master_frame: int) -> dict:
        source_frame = obj.source_frame(master_frame)
        level_name = self.ladder.representation(representation).name
        path = self.prepared_dir / level_name / obj.name / f"frame_{source_frame:06d}.json"
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _default_view(obj) -> ViewState:
        lower, upper = np.asarray(obj.bounds_min), np.asarray(obj.bounds_max)
        center = (lower + upper) * 0.5
        scale = float(np.max(upper - lower))
        position = center + np.asarray((0.0, 0.0, max(scale * 2.5, 1.0)))
        forward = center - position
        forward /= np.linalg.norm(forward)
        return ViewState(tuple(position), tuple(forward))

    @staticmethod
    def _quality_histogram(quality_maps) -> dict[str, int]:
        counts = Counter(
            int(level)
            for quality in quality_maps
            for level in quality.values()
        )
        return {str(level): counts[level] for level in sorted(counts)}

    def _feedback_loop(self, connection: socket.socket) -> None:
        stream = connection.makefile("rb", buffering=0)
        last_printed = 0.0
        feedback_path = self.output_dir / "client_feedback.jsonl"
        try:
            with feedback_path.open("w", encoding="utf-8") as feedback_log:
                while not self._stop.is_set():
                    feedback = decode_feedback(read_message(stream))
                    selection = None
                    valid = True
                    if feedback.selections_present:
                        valid_objects = {obj.object_id for obj in self.objects}
                        selection = {object_id: {} for object_id in valid_objects}
                        for value in feedback.selections:
                            if (
                                value.object_id not in valid_objects
                                or value.tile_id >= self.grid**3
                                or value.representation_id >= len(self.ladder.representations)
                                or value.tile_id in selection[value.object_id]
                            ):
                                valid = False
                                break
                            selection[value.object_id][value.tile_id] = value.representation_id
                    now = time.monotonic()
                    with self._feedback_lock:
                        self._feedback_count += 1
                        feedback_count = self._feedback_count
                        if feedback.view_position is not None:
                            self._view = ViewState(feedback.view_position, feedback.view_forward)
                            self._bandwidth_mbps = max(0.001, float(feedback.bandwidth_mbps))
                        if selection is not None and valid:
                            self._client_selection = selection
                    quality_histogram = self._quality_histogram(
                        selection.values() if selection is not None and valid else ()
                    )
                    event = {
                        "feedback_index": feedback_count,
                        "received_ns": time.time_ns(),
                        "displayed_frame_id": feedback.displayed_frame_id,
                        "measured_fps": feedback.measured_fps,
                        "repeated_frames": feedback.repeated_frames,
                        "bandwidth_mbps": feedback.bandwidth_mbps,
                        "view_position": feedback.view_position,
                        "view_forward": feedback.view_forward,
                        "selection_count": len(feedback.selections),
                        "quality_histogram": quality_histogram,
                        "selection_valid": valid,
                    }
                    feedback_log.write(json.dumps(event, separators=(",", ":")) + "\n")
                    feedback_log.flush()
                    if feedback_count == 1 or now - last_printed >= 1.0:
                        bandwidth = (
                            f"{feedback.bandwidth_mbps:.1f} Mbps"
                            if feedback.bandwidth_mbps is not None else "not supplied"
                        )
                        position = (
                            "(" + ",".join(f"{value:.2f}" for value in feedback.view_position) + ")"
                            if feedback.view_position is not None else "none"
                        )
                        print(
                            f"[vivo][feedback] displayed={feedback.displayed_frame_id} "
                            f"render={feedback.measured_fps:.1f} fps bandwidth={bandwidth} "
                            f"view={position} selections={len(feedback.selections)} "
                            f"qualities={quality_histogram} valid={valid}",
                            flush=True,
                        )
                        last_printed = now
        except (EOFError, OSError, ValueError) as error:
            print(f"[vivo][feedback] reader ended: {error}", flush=True)
            self._stop.set()

    @staticmethod
    def _fit_exact_frame_budget(plans: list[dict], budget_bytes: int) -> tuple[int, int]:
        """Fit raw DV/VV/OV priorities against exact current-frame sizes.

        Lower-priority tiles (larger initial representation IDs) are degraded
        first. Only one tile changes per step, preserving viewpoint quality
        differences instead of globally shifting every visible tile to the
        lowest representation.
        """
        def tile_bytes(plan, tile_id, level):
            return int(plan["metadata"][level]["tiles"][tile_id]["bytes"])

        selected_bytes = sum(
            tile_bytes(plan, tile_id, level)
            for plan in plans
            for tile_id, level in plan["quality"].items()
        )
        downgrade_steps = 0
        while selected_bytes > budget_bytes:
            victim = None
            victim_key = None
            for plan_index, plan in enumerate(plans):
                max_level = len(plan["metadata"]) - 1
                for tile_id, level in plan["quality"].items():
                    if level >= max_level:
                        continue
                    saving = tile_bytes(plan, tile_id, level) - tile_bytes(
                        plan, tile_id, level + 1
                    )
                    if saving <= 0:
                        continue
                    key = (plan["initial_quality"][tile_id], level, saving)
                    if victim_key is None or key > victim_key:
                        victim = (plan_index, tile_id, saving)
                        victim_key = key
            if victim is None:
                break
            plan_index, tile_id, saving = victim
            plans[plan_index]["quality"][tile_id] += 1
            selected_bytes -= saving
            downgrade_steps += 1
        return selected_bytes, downgrade_steps

    def _records(self, frame_id: int) -> tuple[tuple[FrameRecord, ...], list[dict], dict]:
        with self._feedback_lock:
            current_view = self._view
            bandwidth_mbps = self._bandwidth_mbps
            client_selection = self._client_selection
        frame_budget = int(bandwidth_mbps * 1_000_000 / 8 / self.fps)
        ratios = tuple(value.point_ratio for value in self.ladder.representations)

        def plan_object(obj):
            representation_count = len(self.ladder.representations)
            metadata = [
                self._frame_metadata(level, obj, frame_id)
                for level in range(representation_count)
            ]
            if client_selection is None:
                high_counts = {
                    value["tile_id"]: value["point_count"]
                    for value in metadata[0]["tiles"]
                }
                selection = self.selector.select(
                    obj,
                    current_view or self._default_view(obj),
                    high_counts,
                    ratios,
                    2**63 - 1,
                )
                quality = dict(selection.quality)
                visible_tiles = selection.visible_tiles
                selection_source = "server-startup-fallback"
            else:
                # Quest already performed the same ViVo DV/VV/OV calculation.
                # Repeating its quadratic tile-occlusion pass on Python's send
                # thread added latency but could not affect the transmitted
                # choice. The client selection remains authoritative.
                quality = dict(client_selection.get(obj.object_id, {}))
                visible_tiles = len(quality)
                selection_source = "quest-viewpoint"
            return {
                "object": obj,
                "metadata": metadata,
                "quality": quality,
                "initial_quality": dict(quality),
                "visible_tiles": visible_tiles,
                "selection_source": selection_source,
            }

        plans = list(self._workers.map(plan_object, self.objects))
        selected_bytes, downgrade_steps = self._fit_exact_frame_budget(plans, frame_budget)
        budget_satisfied = selected_bytes <= frame_budget

        def materialize(plan):
            obj = plan["object"]
            metadata = plan["metadata"]
            quality = plan["quality"]
            exact_bytes = 0
            selected_points = 0
            object_records: list[FrameRecord] = []
            for tile_id in range(self.grid**3):
                level = quality.get(tile_id)
                draco = b""
                points = 0
                if level is not None:
                    tile = metadata[level]["tiles"][tile_id]
                    points = int(tile["point_count"])
                    if tile["path"]:
                        level_name = self.ladder.representation(level).name
                        draco = (self.prepared_dir / level_name / obj.name / tile["path"]).read_bytes()
                exact_bytes += len(draco)
                selected_points += points
                object_records.append(FrameRecord(
                    obj.object_id, tile_id, draco, point_count=points))
            return tuple(object_records), {
                    "object_id": obj.object_id,
                    "object": obj.name,
                    "quality": {str(key): value for key, value in quality.items()},
                    "initial_quality": {
                        str(key): value for key, value in plan["initial_quality"].items()
                    },
                    "visible_tiles": plan["visible_tiles"],
                    "transmitted_tiles": sum(
                        int(metadata[level]["tiles"][tile_id]["bytes"]) > 0
                        for tile_id, level in quality.items()
                    ),
                    "estimated_bytes": exact_bytes,
                    "exact_draco_bytes": exact_bytes,
                    "selected_points": selected_points,
                    "global_frame_budget_bytes": frame_budget,
                    "budget_satisfied": budget_satisfied,
                    "selection_source": plan["selection_source"],
                }

        results = tuple(self._workers.map(materialize, plans))
        records = tuple(record for object_records, _ in results for record in object_records)
        decisions = [decision for _, decision in results]
        context = {
            "feedback_bandwidth_mbps": bandwidth_mbps,
            "frame_budget_bytes": frame_budget,
            "selected_draco_bytes": selected_bytes,
            "budget_satisfied": budget_satisfied,
            "downgrade_steps": downgrade_steps,
            "visible_tiles": sum(plan["visible_tiles"] for plan in plans),
            "transmitted_tiles": sum(
                int(plan["metadata"][level]["tiles"][tile_id]["bytes"]) > 0
                for plan in plans
                for tile_id, level in plan["quality"].items()
            ),
            "quality_histogram": self._quality_histogram(
                plan["quality"] for plan in plans
            ),
            "transmitted_quality_histogram": self._quality_histogram(
                {
                    tile_id: level
                    for tile_id, level in plan["quality"].items()
                    if int(plan["metadata"][level]["tiles"][tile_id]["bytes"]) > 0
                }
                for plan in plans
            ),
            "initial_quality_histogram": self._quality_histogram(
                plan["initial_quality"] for plan in plans
            ),
            "selection_source": sorted({plan["selection_source"] for plan in plans}),
        }
        return records, decisions, context

    def serve_connection(self, connection: socket.socket, *, frame_count: int | None = None) -> None:
        self._stop.clear()
        header_packet = frame_message(encode_connection(self._header()))
        connection.sendall(header_packet)
        packet_path = self.output_dir / "packets.v4ds"
        metric_path = self.output_dir / "server_frames.jsonl"
        (self.output_dir / "baseline_server.json").write_text(
            json.dumps(
                {
                    "pipeline": "vivo",
                    "dataset_root": str(self.ladder.root),
                    "prepared_dir": str(self.prepared_dir),
                    "grid": self.grid,
                    "representations": self.ladder.describe()["representations"],
                    "fps": self.fps,
                    "initial_bandwidth_mbps": self.default_bandwidth_mbps,
                    "packet_capture": self.save_packets,
                    "selection_order": [
                        "distance_visibility",
                        "view_visibility",
                        "occlusion_visibility",
                        "exact_current_frame_global_budget",
                    ],
                    "throughput_fit": (
                        "preserve DV/VV/OV priority; degrade individual lowest-priority "
                        "tiles against exact current-frame Draco sizes"
                    ),
                    "feedback_log": "client_feedback.jsonl",
                    "frame_drop_policy": "none; blocking TCP backpressure",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if not self.save_packets:
            packet_path.unlink(missing_ok=True)
        packet_context = (packet_path.open("wb") if self.save_packets
                          else contextlib.nullcontext(None))
        with packet_context as packet_log, metric_path.open("w", encoding="utf-8") as metrics:
            if packet_log is not None:
                packet_log.write(header_packet)
            feedback_thread = threading.Thread(target=self._feedback_loop, args=(connection,), daemon=True)
            feedback_thread.start()
            started = time.monotonic()
            frame_id = 0
            try:
                while frame_count is None or frame_id < frame_count:
                    source_ns = time.time_ns()
                    records, decisions, selection = self._records(frame_id)
                    frame = Frame(frame_id, source_ns, time.time_ns(), FrameType.KEYFRAME, records)
                    packet = frame_message(encode_frame(frame))
                    send_started = time.perf_counter_ns()
                    connection.sendall(packet)
                    sent = time.perf_counter_ns()
                    if packet_log is not None:
                        packet_log.write(packet)
                        packet_log.flush()
                    metrics.write(json.dumps({
                        "frame_id": frame_id,
                        "frame_type": "keyframe",
                        "send_ns": sent - send_started,
                        "payload_bytes": len(packet),
                        "draco_bytes": sum(len(record.draco) for record in records),
                        "point_count": sum(record.point_count for record in records),
                        **selection,
                        "decisions": decisions,
                        "achieved_source_fps": (frame_id + 1) / max(time.monotonic() - started, 1e-9),
                    }, separators=(",", ":")) + "\n")
                    metrics.flush()
                    if frame_id == 0 or (frame_id + 1) % 30 == 0:
                        elapsed = max(time.monotonic() - started, 1e-9)
                        print(
                            f"[vivo][frame] id={frame_id} "
                            f"payload={len(packet) / 1_000_000:.2f} MB "
                            f"points={sum(record.point_count for record in records):,} "
                            f"bandwidth={selection['feedback_bandwidth_mbps']:.1f} Mbps "
                            f"budget={selection['frame_budget_bytes'] / 1_000_000:.2f} MB "
                            f"selected={selection['visible_tiles']} "
                            f"transmitted={selection['transmitted_tiles']} "
                            f"qualities={selection['transmitted_quality_histogram']} "
                            f"initial={selection['initial_quality_histogram']} "
                            f"downgrades={selection['downgrade_steps']} "
                            f"fit={selection['budget_satisfied']} "
                            f"send={(sent - send_started) / 1_000_000:.1f} ms "
                            f"achieved={(frame_id + 1) / elapsed:.1f} fps",
                            flush=True,
                        )
                    frame_id += 1
                    delay = started + frame_id / self.fps - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
            except (BrokenPipeError, ConnectionResetError) as error:
                print(
                    f"client disconnected before frame {frame_id} completed: {error}; "
                    "this run is terminal",
                    flush=True,
                )
            finally:
                self._stop.set()
                try:
                    connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                connection.close()

    def run(self, host: str, port: int, *, frame_count: int | None = None) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((host, port))
            listener.listen(1)
            print(f"vivo ORBIT server listening on {host}:{port}")
            connection, address = listener.accept()
            print(f"client connected from {address[0]}:{address[1]}; run begins at frame zero")
            self.serve_connection(connection, frame_count=frame_count)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ViVo tile/ABR server for ORBIT")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument(
        "--tile-catalog-ladder", action="store_true",
        help="take level/object metadata from --prepared-dir's catalog.json "
             "instead of the RGB-D level_*/manifest.json tree. Use when the "
             "source corpus is gone: the prepared tiles are sufficient to "
             "serve ViVo, whose header cameras are synthetic per-tile anyway.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=12345)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--bandwidth-mbps", type=float, default=100.0)
    parser.add_argument(
        "--save-packets", action="store_true",
        help="retain the transmitted packets.v4ds payload stream (disabled by default)",
    )
    parser.add_argument(
        "--objects", nargs="+",
        help="object names to serve; default is the enabled set in vstream/config.py",
    )
    parser.add_argument("--frames", type=int)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    server = ViVoServer(
        args.dataset_root,
        args.prepared_dir,
        args.output_dir,
        fps=args.fps,
        bandwidth_mbps=args.bandwidth_mbps,
        save_packets=args.save_packets,
        objects=args.objects,
        tile_catalog_ladder=args.tile_catalog_ladder,
    )
    print("ViVo metadata source: "
          + server.ladder.describe().get("source", "RGB-D level manifests"),
          flush=True)
    print(f"ViVo scene: {', '.join(obj.name for obj in server.objects)}", flush=True)
    server.run(args.host, args.port, frame_count=args.frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
