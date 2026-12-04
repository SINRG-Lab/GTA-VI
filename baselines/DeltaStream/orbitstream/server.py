from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
from PIL import Image
import trimesh

from baselines.ViVo.orbitvivo.ladder import OrbitPointCloudLadder
from baselines.ViVo.orbitvivo.selector import ViewState, ViVoSelector, assign_tiles

from .manifest import CameraCalibration, DatasetManifest, ObjectSequence
from .protocol import (
    ConnectionHeader,
    Feedback,
    Frame,
    FrameRecord,
    FrameType,
    MotionRecord,
    StreamMode,
    TileAbrCatalog,
    TileAbrObject,
    TileAbrTile,
    decode_feedback,
    encode_connection,
    encode_frame,
    frame_message,
    read_message,
    send_message,
)
from .reconstruction import PointCloud, load_reconstructed_pointcloud

DEFAULT_DRACO_ENCODER = str(
    Path(__file__).resolve().parent.parent / "build" / "orbitstream_draco_encoder"
)

@dataclass(frozen=True)
class RawRgbd:
    obj: ObjectSequence
    camera: CameraCalibration
    rgb: np.ndarray
    depth: np.ndarray
    cloud: PointCloud
    pixels: np.ndarray


@dataclass
class StreamHistory:
    rgb: np.ndarray
    depth: np.ndarray


class DracoCodec:
    """Draco command-line adapter with the baseline's quantization defaults."""

    def __init__(self, encoder: str = DEFAULT_DRACO_ENCODER, decoder: str = "draco_decoder"):
        self.encoder = shutil.which(encoder) or (
            shutil.which("draco_encoder")
            if Path(encoder) == Path(DEFAULT_DRACO_ENCODER) else None
        ) or encoder
        self.decoder = shutil.which(decoder) or decoder

    @staticmethod
    def _write_ply(path: Path, cloud: PointCloud) -> None:
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {cloud.point_count}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        ).encode("ascii")
        packed = np.empty(
            cloud.point_count,
            dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")],
        )
        for index, name in enumerate(("x", "y", "z")):
            packed[name] = cloud.positions[:, index]
        for index, name in enumerate(("r", "g", "b")):
            packed[name] = cloud.colors[:, index]
        with path.open("wb") as output:
            output.write(header)
            output.write(packed.tobytes())

    def encode(self, cloud: PointCloud) -> bytes:
        if cloud.point_count == 0:
            return b""
        if not Path(self.encoder).exists() and shutil.which(self.encoder) is None:
            raise FileNotFoundError(
                f"Exact ORBIT Draco encoder not found: {self.encoder}; "
                "build baselines/DeltaStream with CMake first"
            )
        with tempfile.TemporaryDirectory(prefix="vs4d-draco-") as temp:
            source = Path(temp) / "points.ply"
            encoded = Path(temp) / "points.drc"
            self._write_ply(source, cloud)
            result = subprocess.run(
                [self.encoder, "-i", str(source), "-o", str(encoded), "-point_cloud", "-qp", "11", "-qg", "8", "-cl", "7"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=False,
            )
            if result.returncode:
                raise RuntimeError(f"Draco encode failed: {result.stderr.decode(errors='replace')}")
            return encoded.read_bytes()

    def decode(self, data: bytes) -> PointCloud:
        if not data:
            return PointCloud.empty()
        if not Path(self.decoder).exists() and shutil.which(self.decoder) is None:
            raise FileNotFoundError(f"Draco decoder not found: {self.decoder}")
        with tempfile.TemporaryDirectory(prefix="vs4d-draco-decode-") as temp:
            encoded = Path(temp) / "points.drc"
            decoded = Path(temp) / "points.ply"
            encoded.write_bytes(data)
            result = subprocess.run(
                [self.decoder, "-i", str(encoded), "-o", str(decoded)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=False,
            )
            if result.returncode:
                raise RuntimeError(f"Draco decode failed: {result.stderr.decode(errors='replace')}")
            mesh = trimesh.load(decoded, process=False)
            positions = np.asarray(mesh.vertices, dtype=np.float32)
            colors = getattr(mesh.visual, "vertex_colors", None)
            if colors is None or len(colors) != len(positions):
                packed = np.full((len(positions), 3), 255, np.uint8)
            else:
                packed = np.asarray(colors, np.uint8)[:, :3]
            return PointCloud(positions, packed)


def mpeg4_motion_vectors(previous_rgb: np.ndarray, current_rgb: np.ndarray, fps: float) -> np.ndarray:
    """Return FFmpeg AVMotionVector records from the second MPEG-4 frame."""
    height, width = current_rgb.shape[:2]
    buffer = io.BytesIO()
    output = av.open(buffer, "w", format="mp4", options={"movflags": "empty_moov+default_base_moof+frag_keyframe"})
    stream = output.add_stream("mpeg4", rate=max(1, round(fps)))
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"
    stream.codec_context.gop_size = 10
    for rgb in (previous_rgb, current_rgb):
        for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
            output.mux(packet)
    for packet in stream.encode():
        output.mux(packet)
    output.close()
    buffer.seek(0)
    source = av.open(buffer)
    video = source.streams.video[0]
    video.codec_context.options = {"flags2": "+export_mvs", "mbd": "rd", "flags": "-qpel"}
    result = None
    for decoded in source.decode(video):
        for side_data in decoded.side_data:
            if side_data.type.name == "MOTION_VECTORS":
                result = side_data.to_ndarray().copy()
    source.close()
    if result is None:
        dtype = np.dtype(
            [("source", "<i4"), ("w", "u1"), ("h", "u1"), ("src_x", "<i2"),
             ("src_y", "<i2"), ("dst_x", "<i2"), ("dst_y", "<i2"),
             ("flags", "<u8"), ("motion_x", "<i4"), ("motion_y", "<i4"),
             ("motion_scale", "<u2")], align=True
        )
        return np.empty(0, dtype=dtype)
    return result


def _rect(x: int, y: int, size: int, width: int, height: int) -> tuple[slice, slice] | None:
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + size), min(height, y + size)
    if x1 <= x0 or y1 <= y0:
        return None
    return slice(y0, y1), slice(x0, x1)


def prepare_delta(
    previous: StreamHistory,
    current: RawRgbd,
    block_size: int,
    max_motion_blocks: int,
    *,
    difference_threshold: float = 10_000.0,
    motion_threshold: float = 5_000.0,
    depth_variance_threshold: float = 100.0,
) -> tuple[PointCloud, tuple[int, ...], tuple[MotionRecord, ...]]:
    rgb, depth = current.rgb, current.depth
    prev_rgb, prev_depth = previous.rgb, previous.depth
    height, width = depth.shape
    blocks_per_row = width // block_size
    raw_vectors = mpeg4_motion_vectors(prev_rgb, rgb, 30.0)
    vectors = []
    for mv in raw_vectors:
        dst = _rect(int(mv["dst_x"]) - block_size // 2, int(mv["dst_y"]) - block_size // 2, block_size, width, height)
        src = _rect(int(mv["src_x"]) - block_size // 2, int(mv["src_y"]) - block_size // 2, block_size, width, height)
        if src is not None and dst is not None and (np.any(prev_depth[src]) or np.any(depth[dst])):
            vectors.append(mv)
        if len(vectors) >= max_motion_blocks:
            break
    vector_by_block = {
        (int(mv["dst_y"]) // block_size) * blocks_per_row + int(mv["dst_x"]) // block_size: mv
        for mv in vectors
    }
    compensated = prev_rgb.copy()
    for mv in vectors:
        dst_x = int(mv["dst_x"]) - block_size // 2
        dst_y = int(mv["dst_y"]) - block_size // 2
        scale = max(1, int(mv["motion_scale"]))
        source_x = dst_x + int(round(int(mv["motion_x"]) / scale))
        source_y = dst_y + int(round(int(mv["motion_y"]) / scale))
        dst_rect = _rect(dst_x, dst_y, block_size, width, height)
        src_rect = _rect(source_x, source_y, block_size, width, height)
        if dst_rect and src_rect and compensated[dst_rect].shape == prev_rgb[src_rect].shape:
            compensated[dst_rect] = prev_rgb[src_rect]

    changed: set[int] = set()
    absolute = np.abs(rgb.astype(np.int16) - prev_rgb.astype(np.int16))
    for y in range(0, height, block_size):
        for x in range(0, width, block_size):
            area = _rect(x, y, block_size, width, height)
            if area and float(absolute[area].sum()) > difference_threshold:
                for dy in (-block_size, 0, block_size):
                    for dx in (-block_size, 0, block_size):
                        if 0 <= x + dx < width and 0 <= y + dy < height:
                            changed.add(((y + dy) // block_size) * blocks_per_row + (x + dx) // block_size)

    compensated_difference = np.abs(rgb.astype(np.int16) - compensated.astype(np.int16))
    covered: set[int] = set()
    motions: list[MotionRecord] = []
    for block in sorted(changed):
        mv = vector_by_block.get(block)
        if mv is None:
            continue
        y, x = divmod(block, blocks_per_row)
        area = _rect(x * block_size, y * block_size, block_size, width, height)
        block_depth = depth[area]
        if (
            float(compensated_difference[area].sum()) < motion_threshold
            and np.all(block_depth > 0)
            and float(np.var(block_depth.astype(np.float32))) < depth_variance_threshold
        ):
            src_x, src_y = int(mv["src_x"]), int(mv["src_y"])
            dst_x, dst_y = int(mv["dst_x"]), int(mv["dst_y"])
            source_area = _rect(src_x - block_size // 2, src_y - block_size // 2, block_size, width, height)
            destination_area = _rect(dst_x - block_size // 2, dst_y - block_size // 2, block_size, width, height)
            if source_area is None or destination_area is None or prev_depth[source_area].shape != depth[destination_area].shape:
                continue
            z1 = float(np.mean(prev_depth[source_area])) * 0.001
            z2 = float(np.mean(depth[destination_area])) * 0.001
            delta_z = float(np.mean(depth[destination_area].astype(np.float32) - prev_depth[source_area].astype(np.float32))) * 0.001
            x1 = (src_x - current.camera.cx) / current.camera.fx * z1
            y1 = (src_y - current.camera.cy) / current.camera.fy * z1
            x2 = (dst_x - current.camera.cx) / current.camera.fx * z2
            y2 = (dst_y - current.camera.cy) / current.camera.fy * z2
            motions.append(MotionRecord(block, x2 - x1, y2 - y1, delta_z, src_x, src_y))
            covered.add(block)

    residual_blocks = changed - covered
    mask = np.zeros_like(depth, dtype=bool)
    for block in residual_blocks:
        row, col = divmod(block, blocks_per_row)
        mask[_rect(col * block_size, row * block_size, block_size, width, height)] = True
    rows = current.pixels // np.uint32(width)
    cols = current.pixels % np.uint32(width)
    selected = mask[rows, cols]
    residual = PointCloud(
        current.cloud.positions[selected],
        current.cloud.colors[selected],
    )
    return residual, tuple(sorted(changed)), tuple(motions)


class DatasetServer:
    def __init__(
        self,
        manifest_path: Path,
        mode: StreamMode | str,
        output_dir: Path,
        *,
        fps: float | None = None,
        workers: int | None = None,
        draco_encoder: str = DEFAULT_DRACO_ENCODER,
        tile_catalog: Path | None = None,
        ladder_root: Path | None = None,
        abr_bandwidth_mbps: float = 100.0,
    ):
        self.manifest_path = Path(manifest_path).resolve()
        self.root = self.manifest_path.parent
        self.manifest = DatasetManifest.load(self.manifest_path)
        self.mode = StreamMode.parse(mode)
        self.fps = float(fps or self.manifest.fps)
        self.workers = max(1, workers or min(self.manifest.stream_count, os.cpu_count() or 4))
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.codec = DracoCodec(draco_encoder)
        self._max_motion_blocks = self.manifest.width * self.manifest.height // self.manifest.block_size**2
        self._feedback_lock = threading.Lock()
        self._feedback_stop = threading.Event()
        self._last_reduction = time.monotonic()
        self._feedback_fps: deque[float] = deque(maxlen=30)
        self._feedback_view: ViewState | None = None
        self._feedback_bandwidth_mbps = float(abr_bandwidth_mbps)
        self._feedback_selection: dict[int, dict[int, int]] | None = None
        self.tile_catalog_path = Path(tile_catalog).resolve() if tile_catalog else None
        self.tile_abr = self.tile_catalog_path is not None
        self.tile_catalog = (
            json.loads(self.tile_catalog_path.read_text(encoding="utf-8")) if self.tile_abr else None
        )
        if self.tile_abr:
            resolved_ladder_root = ladder_root or self.tile_catalog.get("dataset_root")
            if not resolved_ladder_root:
                raise ValueError("tile catalog has no dataset_root; pass --ladder-root")
            self.ladder = OrbitPointCloudLadder(resolved_ladder_root)
        else:
            self.ladder = None
        self.tile_grid = int(self.tile_catalog["grid"]) if self.tile_abr else 0
        self.tile_selector = ViVoSelector(self.tile_grid) if self.tile_abr else None
        self._tile_selection: dict[int, dict[int, set[int]]] = {}
        if self.tile_abr:
            if self.tile_grid != 4:
                raise ValueError("Quest tiled MetaStream/DeltaStream currently requires a 4x4x4 grid")
            if self.manifest_path != self.ladder.highest.manifest_path:
                raise ValueError(
                    "--dataset-manifest must name the highest ladder level's "
                    "manifest.json when tile ABR is enabled")
            catalog_names = {value["name"] for value in self.tile_catalog["objects"]}
            missing = {obj.name for obj in self.manifest.objects} - catalog_names
            if missing:
                raise ValueError(f"tile catalog is missing objects: {', '.join(sorted(missing))}")

    def _connection_header(self) -> ConnectionHeader:
        if not self.tile_abr:
            return ConnectionHeader.from_manifest(self.manifest, self.mode)
        objects = []
        representation_count = len(self.ladder.representations)
        for reference in self.manifest.objects:
            cameras = []
            for camera_index in range(4):
                for representation in self.ladder.representations:
                    source_obj = self.ladder.object(representation.representation_id, reference.object_id)
                    source = source_obj.cameras[camera_index]
                    scale_x = self.manifest.width / representation.manifest.width
                    scale_y = self.manifest.height / representation.manifest.height
                    cameras.append(CameraCalibration(
                        camera_index * representation_count + representation.representation_id,
                        self.manifest.width,
                        self.manifest.height,
                        source.fx * scale_x,
                        source.fy * scale_y,
                        (source.cx + 0.5) * scale_x - 0.5,
                        (source.cy + 0.5) * scale_y - 0.5,
                        source.camera_to_world,
                    ))
            from .protocol import HeaderObject
            objects.append(HeaderObject(reference.object_id, reference.name, reference.source_frame_count, tuple(cameras)))
        return ConnectionHeader(
            self.mode,
            self.manifest.width,
            self.manifest.height,
            int(round(self.fps * 1000)),
            1000,
            self.manifest.block_size,
            tuple(objects),
            self.manifest.calibration_hash,
            self._tile_abr_catalog(),
        )

    def _tile_abr_catalog(self) -> TileAbrCatalog:
        objects = []
        representation_count = len(self.ladder.representations)
        catalog_objects = {
            int(value["object_id"]): value for value in self.tile_catalog["objects"]
        }
        for obj in self.manifest.objects:
            sequence_tiles = catalog_objects[obj.object_id].get("sequence_tiles")
            metadata = None if sequence_tiles else [
                self._catalog_metadata(level, obj, 0)
                for level in range(representation_count)
            ]
            tiles = tuple(
                TileAbrTile(
                    tile_id,
                    int(sequence_tiles[tile_id]["max_point_count"]
                        if sequence_tiles else metadata[0]["tiles"][tile_id]["point_count"]),
                    tuple(
                        int(value) for value in
                        sequence_tiles[tile_id]["representation_max_bytes"]
                    ) if sequence_tiles else tuple(
                        int(metadata[level]["tiles"][tile_id]["bytes"])
                        for level in range(representation_count)
                    ),
                )
                for tile_id in range(self.tile_grid**3)
            )
            objects.append(TileAbrObject(obj.object_id, obj.bounds_min, obj.bounds_max, tiles))
        return TileAbrCatalog(
            self.tile_grid,
            tuple(value.point_ratio for value in self.ladder.representations),
            tuple(objects),
        )

    def _read_stream(self, obj: ObjectSequence, camera: CameraCalibration, frame_id: int) -> RawRgbd:
        rgb_path, depth_path = obj.image_paths(self.root, frame_id, camera.camera_id)
        pointcloud_path = obj.pointcloud_path(self.root, frame_id, camera.camera_id)
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
        depth = np.asarray(Image.open(depth_path), dtype=np.uint16)
        if rgb.shape != (self.manifest.height, self.manifest.width, 3) or depth.shape != rgb.shape[:2]:
            raise ValueError(f"invalid RGB-D dimensions: {rgb_path}")
        if not np.any(depth):
            raise ValueError(f"empty depth frame: {depth_path}")
        cloud, pixels = load_reconstructed_pointcloud(pointcloud_path)
        if cloud.point_count == 0 or int(pixels[-1]) >= depth.size:
            raise ValueError(f"invalid or empty point cloud: {pointcloud_path}")
        return RawRgbd(obj, camera, rgb, depth, cloud, pixels)

    def _read_tiled_stream(self, object_id: int, camera_index: int, representation_id: int, frame_id: int) -> RawRgbd:
        representation = self.ladder.representation(representation_id)
        obj = self.ladder.object(representation_id, object_id)
        source_camera = obj.cameras[camera_index]
        rgb_path, depth_path = obj.image_paths(representation.root, frame_id, source_camera.camera_id)
        pointcloud_path = obj.pointcloud_path(representation.root, frame_id, source_camera.camera_id)
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
        depth = np.asarray(Image.open(depth_path), dtype=np.uint16)
        cloud, pixels = load_reconstructed_pointcloud(pointcloud_path)
        source_height, source_width = depth.shape
        if (source_width, source_height) != (self.manifest.width, self.manifest.height):
            rgb = np.asarray(Image.fromarray(rgb).resize((self.manifest.width, self.manifest.height), Image.Resampling.BILINEAR))
            depth = np.asarray(Image.fromarray(depth, mode="I;16").resize(
                (self.manifest.width, self.manifest.height), Image.Resampling.NEAREST
            ), dtype=np.uint16)
            rows, cols = pixels // np.uint32(source_width), pixels % np.uint32(source_width)
            rows = np.minimum(
                ((rows.astype(np.float64) + 0.5) * self.manifest.height / source_height).astype(np.uint32),
                self.manifest.height - 1,
            )
            cols = np.minimum(
                ((cols.astype(np.float64) + 0.5) * self.manifest.width / source_width).astype(np.uint32),
                self.manifest.width - 1,
            )
            pixels = rows * np.uint32(self.manifest.width) + cols
        scale_x = self.manifest.width / source_width
        scale_y = self.manifest.height / source_height
        pseudo_camera = CameraCalibration(
            camera_index * len(self.ladder.representations) + representation_id,
            self.manifest.width,
            self.manifest.height,
            source_camera.fx * scale_x,
            source_camera.fy * scale_y,
            (source_camera.cx + 0.5) * scale_x - 0.5,
            (source_camera.cy + 0.5) * scale_y - 0.5,
            source_camera.camera_to_world,
        )
        return RawRgbd(obj, pseudo_camera, rgb, depth, cloud, pixels)

    def _catalog_metadata(self, representation_id: int, obj: ObjectSequence, frame_id: int) -> dict:
        source_frame = obj.source_frame(frame_id)
        level_name = self.ladder.representation(representation_id).name
        path = self.tile_catalog_path.parent / level_name / obj.name / f"frame_{source_frame:06d}.json"
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _default_view(obj: ObjectSequence) -> ViewState:
        lower, upper = np.asarray(obj.bounds_min), np.asarray(obj.bounds_max)
        center = (lower + upper) * 0.5
        scale = float(np.max(upper - lower))
        position = center + np.asarray((0.0, 0.0, max(2.5 * scale, 1.0)))
        direction = center - position
        direction /= np.linalg.norm(direction)
        return ViewState(tuple(position), tuple(direction))

    def _update_tile_selection(self, frame_id: int) -> list[dict]:
        with self._feedback_lock:
            view = self._feedback_view
            bandwidth = self._feedback_bandwidth_mbps
            client_selection = self._feedback_selection
        frame_budget = int(bandwidth * 1_000_000 / 8 / self.fps)
        object_budget = frame_budget // max(1, len(self.manifest.objects))
        representation_count = len(self.ladder.representations)
        max_level = representation_count - 1
        decisions = []
        for obj in self.manifest.objects:
            if client_selection is not None:
                quality = dict(client_selection.get(obj.object_id, {}))
                buckets = {level: set() for level in range(representation_count)}
                for tile_id, level in quality.items():
                    buckets[level].add(tile_id)
                self._tile_selection[obj.object_id] = buckets
                decisions.append({
                    "object_id": obj.object_id,
                    "object": obj.name,
                    "quality": {str(tile): level for tile, level in quality.items()},
                    "visible_tiles": len(quality),
                    "selection_source": "quest-client",
                })
                continue
            metadata = [
                self._catalog_metadata(level, obj, frame_id)
                for level in range(representation_count)
            ]
            counts = {tile["tile_id"]: tile["point_count"] for tile in metadata[0]["tiles"]}
            selected = self.tile_selector.select(
                obj,
                view or self._default_view(obj),
                counts,
                tuple(value.point_ratio for value in self.ladder.representations),
                2**63 - 1,
            )
            quality = dict(selected.quality)

            def selected_bytes() -> int:
                return sum(int(metadata[level]["tiles"][tile_id]["bytes"]) for tile_id, level in quality.items())

            estimated_bytes = selected_bytes()
            while estimated_bytes > object_budget and any(
                    level < max_level for level in quality.values()):
                quality = {
                    tile_id: min(max_level, level + 1)
                    for tile_id, level in quality.items()
                }
                estimated_bytes = selected_bytes()
            buckets = {level: set() for level in range(representation_count)}
            for tile_id, level in quality.items():
                buckets[level].add(tile_id)
            self._tile_selection[obj.object_id] = buckets
            decisions.append({
                "object_id": obj.object_id,
                "object": obj.name,
                "quality": {str(tile): level for tile, level in quality.items()},
                "visible_tiles": selected.visible_tiles,
                "estimated_bytes": estimated_bytes,
                "object_budget_bytes": object_budget,
                "budget_satisfied": estimated_bytes <= object_budget,
                "selection_source": "server-startup-fallback",
            })
        return decisions

    def _filter_selected_tiles(self, raw: RawRgbd, cloud: PointCloud) -> PointCloud:
        representation_id = raw.camera.camera_id % len(self.ladder.representations)
        selected_tiles = self._tile_selection[raw.obj.object_id][representation_id]
        if cloud.point_count == 0 or not selected_tiles:
            return PointCloud.empty()
        matrix = np.asarray(raw.camera.camera_to_world, dtype=np.float32)
        homogeneous = np.concatenate((cloud.positions, np.ones((cloud.point_count, 1), np.float32)), axis=1)
        world = (matrix @ homogeneous.T).T[:, :3]
        tile_ids = assign_tiles(world, raw.obj.bounds_min, raw.obj.bounds_max, self.tile_grid)
        selected = np.isin(tile_ids, np.fromiter(selected_tiles, np.int32))
        return PointCloud(cloud.positions[selected], cloud.colors[selected])

    def _encode_tiled_record(self, raw: RawRgbd, history: StreamHistory | None, keyframe: bool) -> tuple[FrameRecord, int, int]:
        preparation_started = time.perf_counter_ns()
        if keyframe:
            cloud = self._filter_selected_tiles(raw, raw.cloud)
            removals, motions = (), ()
        else:
            if history is None:
                raise RuntimeError("delta stream history is missing")
            with self._feedback_lock:
                max_blocks = self._max_motion_blocks
            residual, removals, motions = prepare_delta(history, raw, self.manifest.block_size, max_blocks)
            cloud = self._filter_selected_tiles(raw, residual)
        prepared = time.perf_counter_ns()
        draco = self.codec.encode(cloud)
        finished = time.perf_counter_ns()
        return FrameRecord(raw.obj.object_id, raw.camera.camera_id, draco, removals, motions, cloud.point_count), prepared - preparation_started, finished - prepared

    def _encode_record(self, raw: RawRgbd, history: StreamHistory | None, keyframe: bool) -> tuple[FrameRecord, int, int]:
        preparation_started = time.perf_counter_ns()
        if keyframe:
            cloud = raw.cloud
            removals, motions = (), ()
        else:
            if history is None:
                raise RuntimeError("delta stream history is missing")
            with self._feedback_lock:
                max_blocks = self._max_motion_blocks
            cloud, removals, motions = prepare_delta(history, raw, self.manifest.block_size, max_blocks)
        prepared = time.perf_counter_ns()
        draco = self.codec.encode(cloud)
        finished = time.perf_counter_ns()
        return (
            FrameRecord(raw.obj.object_id, raw.camera.camera_id, draco, removals, motions, cloud.point_count),
            prepared - preparation_started,
            finished - prepared,
        )

    def _feedback_loop(self, connection: socket.socket) -> None:
        stream = connection.makefile("rb", buffering=0)
        try:
            while not self._feedback_stop.is_set():
                feedback = decode_feedback(read_message(stream))
                now = time.monotonic()
                with self._feedback_lock:
                    self._feedback_fps.append(feedback.measured_fps)
                    if feedback.view_position is not None:
                        self._feedback_view = ViewState(feedback.view_position, feedback.view_forward)
                        self._feedback_bandwidth_mbps = max(0.001, float(feedback.bandwidth_mbps))
                    if feedback.selections_present:
                        valid_objects = {obj.object_id for obj in self.manifest.objects}
                        selection: dict[int, dict[int, int]] = {object_id: {} for object_id in valid_objects}
                        valid = True
                        for value in feedback.selections:
                            if (
                                value.object_id not in valid_objects
                                or value.tile_id >= self.tile_grid**3
                                or value.representation_id >= len(self.ladder.representations)
                                or value.tile_id in selection[value.object_id]
                            ):
                                valid = False
                                break
                            selection[value.object_id][value.tile_id] = value.representation_id
                        if valid and self.tile_abr:
                            self._feedback_selection = selection
                    sustained_low = len(self._feedback_fps) == self._feedback_fps.maxlen and all(
                        value < 28.0 for value in self._feedback_fps
                    )
                    if sustained_low and now - self._last_reduction >= 10.0 and self._max_motion_blocks > 0:
                        self._max_motion_blocks = int(self._max_motion_blocks * 0.8)
                        self._last_reduction = now
                        self._feedback_fps.clear()
        except (EOFError, OSError, ValueError):
            self._feedback_stop.set()

    def serve_connection(self, connection: socket.socket, *, frame_count: int | None = None) -> None:
        self._feedback_stop.clear()
        packet_path = self.output_dir / "packets.v4ds"
        metric_path = self.output_dir / "server_frames.jsonl"
        (self.output_dir / "baseline_server.json").write_text(json.dumps({
            "pipeline": self.mode.name.lower(),
            "dataset_manifest": str(self.manifest_path),
            "calibration_hash": self.manifest.calibration_hash,
            "width": self.manifest.width,
            "height": self.manifest.height,
            "fps": self.fps,
            "stream_count": sum(len(obj.cameras) for obj in self._connection_header().objects),
            "source_pointcloud_format": self.manifest.pointcloud_format,
            "source_pointcloud_space": self.manifest.pointcloud_space,
            "online_rgbd_unprojection": False,
            "workers": self.workers,
            "keyframe_frequency": 1 if self.mode is StreamMode.METASTREAM else 5,
            "block_size": self.manifest.block_size,
            "difference_threshold": 10000,
            "motion_threshold": 5000,
            "depth_variance_threshold": 100,
            "draco_position_quantization": 11,
            "draco_color_quantization": 8,
            "draco_speed_encode": 7,
            "draco_speed_decode": 10,
            "frame_drop_policy": "none; blocking TCP backpressure",
            "tile_abr": self.tile_abr,
            "tile_catalog": str(self.tile_catalog_path) if self.tile_catalog_path else None,
            "tile_grid": self.tile_grid or None,
            "representations": self.ladder.describe()["representations"] if self.tile_abr else None,
            "representation_switch_policy": "every frame" if self.mode is StreamMode.METASTREAM else "keyframes only",
        }, indent=2) + "\n", encoding="utf-8")
        header_packet = frame_message(encode_connection(self._connection_header()))
        connection.sendall(header_packet)
        with packet_path.open("wb") as packet_log, metric_path.open("w", encoding="utf-8") as metrics:
            packet_log.write(header_packet)
            feedback = threading.Thread(target=self._feedback_loop, args=(connection,), daemon=True)
            feedback.start()
            histories: dict[tuple[int, int], StreamHistory] = {}
            started = time.monotonic()
            frame_id = 0
            try:
                with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="orbit-stream") as pool:
                    while frame_count is None or frame_id < frame_count:
                        source_timestamp_ns = time.time_ns()
                        source_started = time.perf_counter_ns()
                        keyframe = self.mode is StreamMode.METASTREAM or frame_id % 5 == 0
                        decisions = self._update_tile_selection(frame_id) if self.tile_abr and keyframe else []
                        if self.tile_abr:
                            streams = [
                                (obj.object_id, camera, representation)
                                for obj in self.manifest.objects
                                for camera in range(4)
                                for representation in range(len(self.ladder.representations))
                            ]
                            raws = list(pool.map(
                                lambda value: self._read_tiled_stream(value[0], value[1], value[2], frame_id),
                                streams,
                            ))
                        else:
                            streams = [(obj, camera) for obj in self.manifest.objects for camera in obj.cameras]
                            raws = list(pool.map(lambda pair: self._read_stream(pair[0], pair[1], frame_id), streams))
                        prepared_ns = time.perf_counter_ns()
                        futures = [
                            pool.submit(
                                self._encode_tiled_record if self.tile_abr else self._encode_record,
                                raw,
                                histories.get((raw.obj.object_id, raw.camera.camera_id)),
                                keyframe,
                            )
                            for raw in raws
                        ]
                        # Future collection follows manifest order, restoring a
                        # deterministic record order after bounded parallel work.
                        encoded_results = tuple(future.result() for future in futures)
                        records = tuple(value[0] for value in encoded_results)
                        for raw in raws:
                            histories[(raw.obj.object_id, raw.camera.camera_id)] = StreamHistory(raw.rgb, raw.depth)
                        encoded_ns = time.perf_counter_ns()
                        frame = Frame(frame_id, source_timestamp_ns, time.time_ns(), FrameType.KEYFRAME if keyframe else FrameType.DELTA, records)
                        payload = encode_frame(frame)
                        packet = frame_message(payload)
                        serialized_ns = time.perf_counter_ns()
                        send_started = time.perf_counter_ns()
                        connection.sendall(packet)
                        sent_ns = time.perf_counter_ns()
                        packet_log.write(packet)
                        packet_log.flush()
                        metrics.write(json.dumps({
                            "frame_id": frame_id,
                            "frame_type": frame.frame_type.name.lower(),
                            "rgbd_preparation_ns": prepared_ns - source_started,
                            "motion_extraction_and_residual_ns": sum(value[1] for value in encoded_results),
                            "draco_encoding_ns": sum(value[2] for value in encoded_results),
                            "serialization_ns": serialized_ns - encoded_ns,
                            "send_ns": sent_ns - send_started,
                            "payload_bytes": len(packet),
                            "draco_bytes": sum(len(record.draco) for record in records),
                            "point_count": sum(record.point_count for record in records),
                            "achieved_source_fps": (frame_id + 1) / max(time.monotonic() - started, 1e-9),
                            "tile_decisions": decisions,
                        }, separators=(",", ":")) + "\n")
                        metrics.flush()
                        frame_id += 1
                        deadline = started + frame_id / self.fps
                        remaining = deadline - time.monotonic()
                        if remaining > 0:
                            time.sleep(remaining)
            except (BrokenPipeError, ConnectionResetError) as error:
                print(
                    f"client disconnected before frame {frame_id} completed: {error}; "
                    "this run is terminal",
                    flush=True,
                )
            finally:
                self._feedback_stop.set()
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
            print(f"{self.mode.name.lower()} dataset server listening on {host}:{port}")
            connection, address = listener.accept()
            print(f"client connected from {address[0]}:{address[1]}; run begins at frame zero")
            self.serve_connection(connection, frame_count=frame_count)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live ORBIT MetaStream/DeltaStream dataset server")
    parser.add_argument("--mode", choices=("metastream", "deltastream"), required=True)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=12345)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--frames", type=int, help="stop after this many frames (test runs)")
    parser.add_argument("--draco-encoder", default=DEFAULT_DRACO_ENCODER)
    parser.add_argument("--tile-catalog", type=Path, help="prepared ViVo catalog.json; enables shared tile/ABR")
    parser.add_argument("--ladder-root", type=Path, help="root containing level_0 ... level_4")
    parser.add_argument("--abr-bandwidth-mbps", type=float, default=100.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    server = DatasetServer(
        args.dataset_manifest,
        args.mode,
        args.output_dir,
        fps=args.fps,
        workers=args.workers,
        draco_encoder=args.draco_encoder,
        tile_catalog=args.tile_catalog,
        ladder_root=args.ladder_root,
        abr_bandwidth_mbps=args.abr_bandwidth_mbps,
    )
    server.run(args.host, args.port, frame_count=args.frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
