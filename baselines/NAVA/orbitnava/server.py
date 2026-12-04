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
from typing import Mapping, Sequence

import numpy as np

from baselines.DeltaStream.orbitstream.manifest import CameraCalibration
from baselines.DeltaStream.orbitstream.protocol import (
    ConnectionHeader,
    Frame,
    FrameRecord,
    FrameType,
    HeaderObject,
    StreamMode,
    decode_feedback,
    encode_connection,
    encode_frame,
    frame_message,
    read_message,
)
from baselines.ViVo.orbitvivo.ladder import DEFAULT_DATASET_ROOT, OrbitPointCloudLadder
from baselines.ViVo.orbitvivo.tile_ladder import TileCatalogLadder
from baselines.objects import select_objects

from .selector import (
    NavaSelection,
    NavaSelector,
    ViewState,
    ViewportPredictor,
    projected_screen_area,
    quality_values_from_ratios,
)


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


class NavaServer:
    """Stream complete ORBIT objects using NAVA's object-level LoD selection.

    Existing ViVo-prepared Draco cells are used only as storage chunks. Every
    cell of an object is always read from one common representation, so there
    is no tile-level adaptation in this baseline.
    """

    def __init__(
        self,
        dataset_root: Path,
        prepared_dir: Path,
        output_dir: Path,
        *,
        fps: float = 30.0,
        bandwidth_mbps: float = 100.0,
        segment_seconds: float = 1.0,
        algorithm: str = "dp",
        vertical_fov_degrees: float = 90.0,
        quality_metadata: Path | None = None,
        quality_cap: str | int | None = None,
        save_packets: bool = False,
        objects: Sequence[str] | None = None,
        tile_catalog_ladder: bool = False,
    ):
        self.prepared_dir = Path(prepared_dir).expanduser().resolve()
        # Explicit, never a fallback: see ViVo's server for why a silent
        # switch of metadata source would be unacceptable in a comparison.
        if tile_catalog_ladder:
            self.ladder = TileCatalogLadder(self.prepared_dir, fps=fps)
        else:
            self.ladder = OrbitPointCloudLadder(dataset_root)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        catalog_path = self.prepared_dir / "catalog.json"
        self.catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        self.grid = int(self.catalog["grid"])
        if self.grid <= 0 or self.grid**3 > 65535:
            raise ValueError("prepared spatial grid cannot be represented by the baseline protocol")
        prepared_levels = tuple(
            str(value.get("name", "")) for value in self.catalog.get("representations", ())
        )
        ladder_levels = tuple(value.name for value in self.ladder.representations)
        if prepared_levels != ladder_levels:
            raise ValueError(
                f"prepared representations {prepared_levels} do not match ladder {ladder_levels}"
            )
        catalog_objects = {str(value["name"]): value for value in self.catalog["objects"]}
        prepared = tuple(obj for obj in self.ladder.objects if obj.name in catalog_objects)
        if not prepared:
            raise ValueError("prepared catalog and ORBIT ladder have no objects in common")
        unknown = set(catalog_objects) - {obj.name for obj in self.ladder.objects}
        if unknown:
            raise ValueError(f"prepared catalog contains unknown objects: {', '.join(sorted(unknown))}")
        self.objects = select_objects(prepared, objects, source=str(catalog_path))
        self.fps = float(fps)
        if self.fps <= 0.0 or not np.isfinite(self.fps):
            raise ValueError("fps must be finite and positive")
        if segment_seconds <= 0.0 or not np.isfinite(segment_seconds):
            raise ValueError("segment duration must be finite and positive")
        self.segment_frames = max(1, int(round(float(segment_seconds) * self.fps)))
        self.segment_seconds = self.segment_frames / self.fps
        self.default_bandwidth_mbps = float(bandwidth_mbps)
        if self.default_bandwidth_mbps <= 0.0:
            raise ValueError("bandwidth must be positive")
        self.vertical_fov_degrees = float(vertical_fov_degrees)
        self.selector = NavaSelector(algorithm)
        self.minimum_representation_id = self._quality_cap_representation_id(quality_cap)
        self.quality_cap = self.ladder.representation(
            self.minimum_representation_id
        ).name
        self.save_packets = bool(save_packets)
        self.quality_values, self.quality_source = self._load_quality_values(quality_metadata)
        self._feedback_lock = threading.Lock()
        self._stop = threading.Event()
        self._predictor = ViewportPredictor()
        self._bandwidth_mbps = self.default_bandwidth_mbps
        self._feedback_count = 0
        self._workers = ThreadPoolExecutor(
            max_workers=min(len(self.objects), 9), thread_name_prefix="nava-frame"
        )
        self._frame_sizes = self._load_frame_sizes()
        self._active_selection: NavaSelection | None = None
        self._active_segment = -1

    def _quality_cap_representation_id(self, value: str | int | None) -> int:
        """Resolve the highest quality NAVA may select (zero is highest)."""
        if value is None:
            return 0
        normalized = str(value).strip()
        by_name = {
            representation.name: representation.representation_id
            for representation in self.ladder.representations
        }
        if normalized in by_name:
            return by_name[normalized]
        try:
            representation_id = int(normalized)
        except ValueError as error:
            raise ValueError(
                f"unknown NAVA quality cap {value!r}; choose {', '.join(by_name)}"
            ) from error
        if representation_id not in by_name.values():
            raise ValueError(
                f"unknown NAVA quality cap {value!r}; choose {', '.join(by_name)}"
            )
        return representation_id

    def _load_quality_values(
        self, path: Path | None
    ) -> tuple[dict[int, tuple[float, ...]], str]:
        default = quality_values_from_ratios(
            tuple(value.point_ratio for value in self.ladder.representations)
        )
        if path is None:
            return {obj.object_id: default for obj in self.objects}, "point-ratio-proxy"
        resolved = Path(path).expanduser().resolve()
        payload = json.loads(resolved.read_text(encoding="utf-8"))
        entries = payload.get("objects", payload) if isinstance(payload, dict) else None
        if not isinstance(entries, dict):
            raise ValueError("quality metadata must be an object mapping names or IDs to values")
        result = {}
        for obj in self.objects:
            raw = entries.get(obj.name, entries.get(str(obj.object_id)))
            if raw is None:
                raise ValueError(f"quality metadata omits {obj.name}")
            values = tuple(float(value) for value in raw)
            if len(values) != len(self.ladder.representations):
                raise ValueError(f"quality metadata representation count differs for {obj.name}")
            result[obj.object_id] = values
        return result, str(resolved)

    def _header(self) -> ConnectionHeader:
        manifest = self.ladder.highest.manifest
        cameras = tuple(
            _identity_camera(tile_id, manifest.width, manifest.height)
            for tile_id in range(self.grid**3)
        )
        # Deliberately omit TileAbrCatalog. The Quest reports pose and goodput,
        # but only this server makes one joint object-level NAVA decision.
        return ConnectionHeader(
            StreamMode.NAVA,
            manifest.width,
            manifest.height,
            int(round(self.fps * 1000)),
            1000,
            manifest.block_size,
            tuple(
                HeaderObject(obj.object_id, obj.name, obj.source_frame_count, cameras)
                for obj in self.objects
            ),
            manifest.calibration_hash,
        )

    def _frame_metadata(self, representation: int, obj, master_frame: int) -> dict:
        source_frame = obj.source_frame(master_frame)
        level_name = self.ladder.representation(representation).name
        path = self.prepared_dir / level_name / obj.name / f"frame_{source_frame:06d}.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def _load_frame_sizes(self) -> dict[tuple[int, int, int], int]:
        """Index existing per-frame metadata once; never rewrite prepared data."""

        def index_level(job):
            obj, level = job
            result = {}
            for offset in range(obj.source_frame_count):
                source_frame = obj.source_start_frame + offset
                metadata = self._frame_metadata(level, obj, offset)
                result[(obj.object_id, level, source_frame)] = sum(
                    int(tile["bytes"]) for tile in metadata["tiles"]
                )
            return result

        jobs = [
            (obj, level)
            for obj in self.objects
            for level in range(len(self.ladder.representations))
        ]
        result = {}
        for indexed in self._workers.map(index_level, jobs):
            result.update(indexed)
        return result

    def _default_view(self) -> ViewState:
        lower = np.min(np.asarray([obj.bounds_min for obj in self.objects]), axis=0)
        upper = np.max(np.asarray([obj.bounds_max for obj in self.objects]), axis=0)
        center = (lower + upper) * 0.5
        scale = float(np.max(upper - lower))
        position = center + np.asarray((0.0, 0.0, max(scale * 2.5, 1.0)))
        forward = center - position
        forward /= np.linalg.norm(forward)
        return ViewState(tuple(position), tuple(forward))

    def _feedback_loop(self, connection: socket.socket) -> None:
        stream = connection.makefile("rb", buffering=0)
        feedback_path = self.output_dir / "client_feedback.jsonl"
        last_printed = 0.0
        try:
            with feedback_path.open("w", encoding="utf-8") as feedback_log:
                while not self._stop.is_set():
                    feedback = decode_feedback(read_message(stream))
                    now = time.monotonic()
                    with self._feedback_lock:
                        self._feedback_count += 1
                        feedback_index = self._feedback_count
                        if feedback.view_position is not None:
                            self._predictor.observe(
                                now, ViewState(feedback.view_position, feedback.view_forward)
                            )
                            self._bandwidth_mbps = max(0.001, float(feedback.bandwidth_mbps))
                    event = {
                        "feedback_index": feedback_index,
                        "received_ns": time.time_ns(),
                        "displayed_frame_id": feedback.displayed_frame_id,
                        "measured_fps": feedback.measured_fps,
                        "repeated_frames": feedback.repeated_frames,
                        "bandwidth_mbps": feedback.bandwidth_mbps,
                        "view_position": feedback.view_position,
                        "view_forward": feedback.view_forward,
                        "ignored_tile_selections": len(feedback.selections),
                    }
                    feedback_log.write(json.dumps(event, separators=(",", ":")) + "\n")
                    feedback_log.flush()
                    if feedback_index == 1 or now - last_printed >= 1.0:
                        bandwidth = (
                            f"{feedback.bandwidth_mbps:.1f} Mbps"
                            if feedback.bandwidth_mbps is not None else "not supplied"
                        )
                        print(
                            f"[nava][feedback] displayed={feedback.displayed_frame_id} "
                            f"render={feedback.measured_fps:.1f} fps bandwidth={bandwidth}",
                            flush=True,
                        )
                        last_printed = now
        except (EOFError, OSError, ValueError) as error:
            print(f"[nava][feedback] reader ended: {error}", flush=True)
            self._stop.set()

    def _segment_costs(self, first_frame: int) -> dict[int, tuple[int, ...]]:
        def object_costs(obj):
            costs = []
            for level in range(len(self.ladder.representations)):
                total = sum(
                    self._frame_sizes[(obj.object_id, level, obj.source_frame(frame_id))]
                    for frame_id in range(first_frame, first_frame + self.segment_frames)
                )
                costs.append(total)
            return obj.object_id, tuple(costs)

        return dict(self._workers.map(object_costs, self.objects))

    def _screen_areas(self, view: ViewState) -> dict[int, float]:
        manifest = self.ladder.highest.manifest
        return {
            obj.object_id: projected_screen_area(
                obj.bounds_min,
                obj.bounds_max,
                view,
                width=manifest.width,
                height=manifest.height,
                vertical_fov_degrees=self.vertical_fov_degrees,
            )
            for obj in self.objects
        }

    def _select_segment(self, first_frame: int) -> NavaSelection:
        with self._feedback_lock:
            bandwidth_mbps = self._bandwidth_mbps
            predicted = self._predictor.predict(time.monotonic() + self.segment_seconds)
        view = predicted or self._default_view()
        areas = self._screen_areas(view)
        costs = self._segment_costs(first_frame)
        budget = int(bandwidth_mbps * 1_000_000 / 8 * self.segment_seconds)
        selection = self.selector.select(
            costs,
            self.quality_values,
            areas,
            budget,
            minimum_representation_id=self.minimum_representation_id,
        )
        if first_frame == 0:
            # NAVA bootstraps by requesting every sequence at its lowest LoD.
            levels = {
                obj.object_id: len(self.ladder.representations) - 1 for obj in self.objects
            }
            used = sum(costs[object_id][level] for object_id, level in levels.items())
            objective = sum(
                selection.weights[object_id] * self.quality_values[object_id][level]
                for object_id, level in levels.items()
            )
            selection = NavaSelection(
                levels,
                selection.screen_areas,
                selection.weights,
                used,
                budget,
                objective,
                used <= budget,
                f"{self.selector.algorithm}-startup-lowest",
            )
        return selection

    @staticmethod
    def _histogram(selection: Mapping[int, int]) -> dict[str, int]:
        counts = Counter(int(value) for value in selection.values())
        return {str(level): counts[level] for level in sorted(counts)}

    def _records(self, frame_id: int) -> tuple[tuple[FrameRecord, ...], list[dict]]:
        if frame_id % self.segment_frames == 0 or self._active_selection is None:
            self._active_segment = frame_id // self.segment_frames
            self._active_selection = self._select_segment(frame_id)
        selection = self._active_selection

        def materialize(obj):
            level = int(selection.representations[obj.object_id])
            metadata = self._frame_metadata(level, obj, frame_id)
            tiles = {int(tile["tile_id"]): tile for tile in metadata["tiles"]}
            records = []
            exact_bytes = 0
            points = 0
            level_name = self.ladder.representation(level).name
            for tile_id in range(self.grid**3):
                tile = tiles[tile_id]
                draco = b""
                if tile["path"]:
                    draco = (self.prepared_dir / level_name / obj.name / tile["path"]).read_bytes()
                exact_bytes += len(draco)
                points += int(tile["point_count"])
                records.append(FrameRecord(
                    obj.object_id, tile_id, draco, point_count=int(tile["point_count"])
                ))
            return tuple(records), {
                "object_id": obj.object_id,
                "object": obj.name,
                "representation_id": level,
                "level": level_name,
                "screen_area": selection.screen_areas[obj.object_id],
                "weight": selection.weights[obj.object_id],
                "quality_value": self.quality_values[obj.object_id][level],
                "exact_draco_bytes": exact_bytes,
                "point_count": points,
                "tile_count": self.grid**3,
            }

        materialized = tuple(self._workers.map(materialize, self.objects))
        records = tuple(record for object_records, _ in materialized for record in object_records)
        return records, [decision for _, decision in materialized]

    def serve_connection(self, connection: socket.socket, *, frame_count: int | None = None) -> None:
        self._stop.clear()
        header_packet = frame_message(encode_connection(self._header()))
        connection.sendall(header_packet)
        packet_path = self.output_dir / "packets.v4ds"
        metric_path = self.output_dir / "server_frames.jsonl"
        (self.output_dir / "baseline_server.json").write_text(
            json.dumps({
                "pipeline": "nava",
                "dataset_root": str(self.ladder.root),
                "prepared_dir": str(self.prepared_dir),
                "storage": "reuse complete representation sets from ViVo-prepared Draco tiles",
                "adaptation_granularity": "one representation per complete object",
                "algorithm": self.selector.algorithm,
                "quality_source": self.quality_source,
                "fps": self.fps,
                "segment_frames": self.segment_frames,
                "segment_seconds": self.segment_seconds,
                "prediction_fov_degrees": self.vertical_fov_degrees,
                "initial_bandwidth_mbps": self.default_bandwidth_mbps,
                "quality_cap": self.quality_cap,
                "minimum_representation_id": self.minimum_representation_id,
                "packet_capture": self.save_packets,
                "first_segment_policy": "all objects at lowest representation",
                "bandwidth_constraint": "exact summed Draco bytes for the next segment",
                "frame_drop_policy": "none; blocking TCP backpressure",
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        if not self.save_packets:
            packet_path.unlink(missing_ok=True)
        packet_context = (packet_path.open("wb") if self.save_packets
                          else contextlib.nullcontext(None))
        with packet_context as packet_log, metric_path.open("w", encoding="utf-8") as metrics:
            if packet_log is not None:
                packet_log.write(header_packet)
            feedback_thread = threading.Thread(
                target=self._feedback_loop, args=(connection,), daemon=True
            )
            feedback_thread.start()
            started = time.monotonic()
            frame_id = 0
            try:
                while frame_count is None or frame_id < frame_count:
                    source_ns = time.time_ns()
                    records, decisions = self._records(frame_id)
                    selection = self._active_selection
                    frame = Frame(frame_id, source_ns, time.time_ns(), FrameType.KEYFRAME, records)
                    packet = frame_message(encode_frame(frame))
                    send_started = time.perf_counter_ns()
                    connection.sendall(packet)
                    sent = time.perf_counter_ns()
                    if packet_log is not None:
                        packet_log.write(packet)
                        packet_log.flush()
                    event = {
                        "frame_id": frame_id,
                        "segment_id": self._active_segment,
                        "frame_type": "keyframe",
                        "send_ns": sent - send_started,
                        "payload_bytes": len(packet),
                        "draco_bytes": sum(len(record.draco) for record in records),
                        "point_count": sum(record.point_count for record in records),
                        "segment_budget_bytes": selection.budget_bytes,
                        "selected_segment_draco_bytes": selection.selected_bytes,
                        "budget_satisfied": selection.budget_satisfied,
                        "objective": selection.objective,
                        "algorithm": selection.algorithm,
                        "quality_histogram": self._histogram(selection.representations),
                        "decisions": decisions,
                        "achieved_source_fps": (frame_id + 1) / max(time.monotonic() - started, 1e-9),
                    }
                    metrics.write(json.dumps(event, separators=(",", ":")) + "\n")
                    metrics.flush()
                    if frame_id % self.segment_frames == 0:
                        print(
                            f"[nava][segment] id={self._active_segment} "
                            f"budget={selection.budget_bytes / 1_000_000:.2f} MB "
                            f"selected={selection.selected_bytes / 1_000_000:.2f} MB "
                            f"qualities={self._histogram(selection.representations)} "
                            f"objective={selection.objective:.3f} "
                            f"algorithm={selection.algorithm} fit={selection.budget_satisfied}",
                            flush=True,
                        )
                    frame_id += 1
                    delay = started + frame_id / self.fps - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
            except (BrokenPipeError, ConnectionResetError) as error:
                print(f"client disconnected before frame {frame_id}: {error}", flush=True)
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
            print(f"NAVA ORBIT server listening on {host}:{port}")
            connection, address = listener.accept()
            print(f"client connected from {address[0]}:{address[1]}; run begins at frame zero")
            self.serve_connection(connection, frame_count=frame_count)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NAVA object-level ABR server for ORBIT")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument(
        "--prepared-dir", type=Path, required=True,
        help="existing output from baselines.ViVo.orbitvivo.prepare",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--tile-catalog-ladder", action="store_true",
        help="take level/object metadata from --prepared-dir's catalog.json "
             "instead of the RGB-D level_*/manifest.json tree. Use when the "
             "source corpus is gone: NAVA serves prepared tiles and builds "
             "synthetic per-tile header cameras, so it needs no capture rig.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=12345)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--bandwidth-mbps", type=float, default=100.0)
    parser.add_argument("--segment-seconds", type=float, default=1.0)
    parser.add_argument("--algorithm", choices=("dp", "lm"), default="dp")
    parser.add_argument("--vertical-fov-degrees", type=float, default=90.0)
    parser.add_argument(
        "--quality-metadata", type=Path,
        help="optional JSON geometry-PSNR values, ordered highest to lowest representation",
    )
    parser.add_argument(
        "--quality-cap",
        help="maximum selected quality, e.g. level_2; lower-quality levels remain eligible",
    )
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
    server = NavaServer(
        args.dataset_root,
        args.prepared_dir,
        args.output_dir,
        fps=args.fps,
        bandwidth_mbps=args.bandwidth_mbps,
        segment_seconds=args.segment_seconds,
        algorithm=args.algorithm,
        vertical_fov_degrees=args.vertical_fov_degrees,
        quality_metadata=args.quality_metadata,
        quality_cap=args.quality_cap,
        save_packets=args.save_packets,
        objects=args.objects,
        tile_catalog_ladder=args.tile_catalog_ladder,
    )
    print("NAVA metadata source: "
          + server.ladder.describe().get("source", "RGB-D level manifests"),
          flush=True)
    print(f"NAVA scene: {', '.join(obj.name for obj in server.objects)}", flush=True)
    server.run(args.host, args.port, frame_count=args.frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
