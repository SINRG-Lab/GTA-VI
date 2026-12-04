from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import math
import os
import socket
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from baselines.DeltaStream.orbitstream.manifest import DatasetManifest
from baselines.DeltaStream.orbitstream.protocol import (
    ConnectionHeader,
    Feedback,
    HeaderObject,
    LivoObjectSegment,
    LivoSegment,
    StreamMode,
    decode_feedback,
    encode_connection,
    encode_livo_segment,
    frame_message,
    read_message,
)
from baselines.objects import select_objects

from . import depth_silhouette
from .prepared_media import PreparedMedia
from .abr import LivoAbrSelector
from .pipeline import (
    DepthSplitController,
    ViewerFrustum,
    compose_views,
    cull_rgbd,
    decoded_frames,
    encode_hevc,
    has_ffmpeg_encoder,
    pack_depth_bytes,
    quantize_packed_depth,
    read_depth,
    read_rgb,
    require_ffmpeg,
    scale_depth,
    tile_shape,
    unpack_depth_bytes,
    unscale_depth,
)


# At a 6 m range these spacings are about 0.18, 8, 20 and 40 mm.
# Rounding moves a foreground point by at most half the spacing in camera Z.
DEPTH_STEPS = (1, 44, 110, 220)


def _scene_split_updates(controller, object_metrics):
    """Pool squared pixel errors across the scene before making each decision."""
    updates = []
    for sample in zip(*(m["distortion_samples"] for m in object_metrics), strict=True):
        pixels = sum(s["pixels"] for s in sample)
        color = math.sqrt(sum(s["color_sse"] for s in sample) / (3 * pixels))
        depth = math.sqrt(sum(s["depth_sse"] for s in sample) / pixels)
        updates.append({
            "frame": sample[0]["frame"], "color_rmse": color, "depth_rmse_mm": depth,
            "next_depth_split": controller.update(color, depth),
        })
    return updates


def _frustum_from_feedback(feedback: Feedback) -> ViewerFrustum:
    values = (
        feedback.view_position,
        feedback.view_forward,
        feedback.view_up,
        feedback.vertical_fov_degrees,
        feedback.view_aspect,
        feedback.view_near,
        feedback.view_far,
    )
    if any(value is None for value in values):
        raise ValueError("LiVo requires complete headset-frustum feedback")
    return ViewerFrustum(
        position=feedback.view_position,
        forward=feedback.view_forward,
        up=feedback.view_up,
        vertical_fov_degrees=feedback.vertical_fov_degrees,
        aspect=feedback.view_aspect,
        near=feedback.view_near,
        far=feedback.view_far,
        guard_band_metres=0.0,
    )


def _quality_cap_representation_id(
    representations: Sequence[dict], value: str | int
) -> int:
    """Resolve a user-facing level name or representation id."""
    normalized = str(value).strip()
    by_name = {str(item["name"]): int(item["id"]) for item in representations}
    if normalized in by_name:
        return by_name[normalized]
    try:
        representation_id = int(normalized)
    except ValueError as error:
        choices = ", ".join(by_name)
        raise ValueError(
            f"unknown LiVo Quest quality cap {value!r}; choose {choices}"
        ) from error
    if representation_id not in by_name.values():
        choices = ", ".join(by_name)
        raise ValueError(
            f"unknown LiVo Quest quality cap {value!r}; choose {choices}"
        )
    return representation_id


class LivoOnDemandServer:
    """Stream pre-encoded LiVo clips or encode a source-only package live."""

    def __init__(self, package_dir: Path, *, ffmpeg: str | None = None,
                 preset: str | None = None, encoder: str | None = None,
                 gpus: tuple[int, ...] | None = None,
                 object_workers: int | None = None,
                 encode_workers: int | None = None,
                 cpu_threads_per_encode: int | None = None,
                 nvenc_preset: str | None = None,
                 quest_pixel_budget: int | None = None,
                 quest_decoded_segment_mib: float | None = None,
                 quest_quality_cap: str | int | None = None,
                 frames: int | None = None,
                 save_packets: bool = False, prepared_only: bool | None = None,
                 objects: Sequence[str] | None = None, output_dir: Path | None = None):
        self.root = Path(package_dir).expanduser().resolve()
        self.output_dir = self.root if output_dir is None else Path(output_dir)
        if output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        package_path = self.root / "manifest.json"
        if not package_path.is_file():
            raise FileNotFoundError(f"LiVo source manifest not found: {package_path}")
        self.package = json.loads(package_path.read_text(encoding="utf-8"))
        self.save_packets = bool(save_packets)
        if self.package.get("baseline") != "LiVo" or self.package.get("delivery") != "on-demand":
            raise ValueError(f"not an ORBIT LiVo on-demand package: {package_path}")
        if self.package.get("version") != 4 or not self.package.get("quest_compatible"):
            raise ValueError("multi-level LiVo requires a version-4 source index; run prepare again")
        self.dataset = DatasetManifest.load(self.root / self.package["source_manifest"])
        self.representations = tuple(sorted(
            self.package["representations"], key=lambda value: int(value["id"])
        ))
        if tuple(int(value["id"]) for value in self.representations) != tuple(
                range(len(self.representations))):
            raise ValueError("LiVo representation ids must be contiguous from zero")
        self.representation_manifests = {
            int(value["id"]): DatasetManifest.load(self.root / value["manifest"])
            for value in self.representations
        }
        self.representation_roots = {
            int(value["id"]): Path(value["source_dataset"])
            for value in self.representations
        }
        indexed = {int(value["object_id"]) for value in self.package["objects"]}
        available = tuple(
            value for value in self.dataset.objects if value.object_id in indexed
        )
        if not available or len(available) != len(indexed):
            raise ValueError("package objects do not match its dataset manifest")
        # The served scene is the enabled set in vstream/config.py unless the
        # caller overrides it, so every system in a comparison run streams the
        # same objects. Prepared clip costs are summed over these placements.
        if (self.dataset.capture_scope == "scene" or self.package.get("serve_indexed_objects")) and not objects:
            self.objects = available
        else:
            self.objects = select_objects(available, objects, source=str(package_path))
        view_count = len(self.objects[0].cameras)
        rows, columns = tile_shape(view_count)
        if ((rows, columns) != (self.package["tile_rows"], self.package["tile_columns"])
                or view_count != self.package["view_count"]):
            raise ValueError("LiVo camera calibration and package mosaic disagree")
        ids = {obj.object_id for obj in self.objects}
        self.by_id = {int(value["object_id"]): value
                      for value in self.package["objects"]
                      if int(value["object_id"]) in ids}
        self.representation_objects = {
            representation_id: {
                obj.object_id: obj for obj in manifest.objects if obj.object_id in ids
            }
            for representation_id, manifest in self.representation_manifests.items()
        }
        if any(len(values) != len(ids) for values in self.representation_objects.values()):
            raise ValueError("an indexed LiVo level is missing selected objects")
        self.level_costs_kbps = tuple(
            int(value["global_target_bitrate_kbps"])
            for value in self.representations
        )
        # Five-frame HEVC clips have substantial keyframe overhead. Live packages
        # can advertise measured wire costs separately from their encoder targets.
        self.wire_costs_kbps = tuple(
            int(rep.get("global_wire_cost_kbps", target))
            for rep, target in zip(self.representations, self.level_costs_kbps, strict=True)
        )
        self.bandwidth_safety_factor = float(
            self.package.get("bandwidth_safety_factor", 0.9)
        )
        self.abr = LivoAbrSelector()
        self.ffmpeg = ffmpeg or self.package.get("ffmpeg", "ffmpeg")
        self.preset = preset or self.package.get("preset", "superfast")
        prepared_path = self.package.get("prepared_silhouette_media")
        self.silhouette = self.package.get("depth_rate_control") == "lossy_depth_silhouette"
        if prepared_only and not (self.silhouette and prepared_path):
            raise ValueError("Prepared-only LiVo requires a prepared_silhouette_media index")
        self.prepared_media = None
        if self.silhouette and prepared_path and prepared_only is not False:
            self.prepared_media = PreparedMedia(self.root / prepared_path, self.representation_objects,
                                                self.representation_manifests, self.package["fps"])
            self.encoder = "preencoded"
            self.preset = None
            self.gpus = ()
            self.object_workers = self.encode_workers = self.cpu_threads_per_encode = 0
        else:
            self._configure_encoder(encoder, gpus, object_workers, encode_workers,
                                    cpu_threads_per_encode, nvenc_preset)
        # Version-4 packages created before adaptive splitting used a fixed allocation.
        self.color_multiplier = int(self.package.get("color_bitrate_multiplier", 1))
        if self.color_multiplier < 1:
            raise ValueError("color bitrate multiplier must be positive")
        self.split_mode = self.package.get("split_mode", "fixed")
        if self.split_mode not in ("fixed", "adaptive"):
            raise ValueError("unknown LiVo split mode")
        self.lossless_depth = bool(self.package.get("depth_lossless", self.split_mode == "fixed"))
        full_precision = self.package.get("depth_rate_control") == "full_precision"
        self.depth_steps = (1,) if full_precision else DEPTH_STEPS
        self.exact_depth_carrier = full_precision or self.split_mode == "adaptive" or (
            self.lossless_depth and self.encoder == "libx265"
        )
        if self.silhouette:
            self.exact_depth_carrier = False
        if self.exact_depth_carrier:
            require_ffmpeg(self.ffmpeg, "libx265")
        if self.encoder == "hevc_nvenc" and self.nvenc_preset not in {
                "p1", "p2", "p3", "p4", "p5", "p6", "p7"}:
            raise ValueError("NVENC preset must be p1 through p7")
        # OpenCV otherwise creates a 48-thread pool for every source worker on
        # this host. Object-level concurrency is the useful level of parallelism.
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        self.start_frame = int(self.package["start_frame"])
        self.loop_frames = int(self.package["frames"])
        self.frame_count = self.loop_frames if frames is None else frames
        if self.frame_count <= 0:
            raise ValueError("Frame count must be positive")
        self.segment_frames = int(self.package["segment_frames"])
        self.segment_count = (self.frame_count + self.segment_frames - 1) // self.segment_frames
        self.prepared_windows = []
        if self.prepared_media is not None:
            offset = 0
            while offset < self.frame_count:
                source_offset = offset % self.loop_frames
                count = min(self.segment_frames, self.loop_frames - source_offset, self.frame_count - offset)
                source_start = self.start_frame + source_offset
                costs = self.prepared_media.scene_costs(source_start, count)
                self.prepared_windows.append((self.start_frame + offset, source_start, count, costs))
                offset += count
            self.segment_count = len(self.prepared_windows)
        # Network-only ABR eagerly selects level_1 on a fast LAN, but Quest must
        # then scan every RGB-D pixel and retain two decoded segments. For the
        # five-object scene that is roughly one million points and 0.55 GiB of
        # NV12 per five-frame level_1 segment. Bound both CPU work and decoded
        # working set independently of bandwidth. Zero disables either bound.
        configured_pixel_budget = (
            quest_pixel_budget if quest_pixel_budget is not None
            else self.package.get("quest_pixel_budget", 1_600_000)
        )
        configured_decoded_mib = (
            quest_decoded_segment_mib if quest_decoded_segment_mib is not None
            else self.package.get("quest_decoded_segment_mib", 256.0)
        )
        self.quest_pixel_budget = int(configured_pixel_budget)
        self.quest_decoded_segment_bytes = int(float(configured_decoded_mib) * 1024 * 1024)
        if self.quest_pixel_budget < 0 or self.quest_decoded_segment_bytes < 0:
            raise ValueError("LiVo Quest compute and decoded-segment budgets cannot be negative")
        camera_count = sum(len(obj.cameras) for obj in self.objects)
        self.quest_level_workloads = tuple(
            {
                "pixels_per_frame": camera_count * int(value["width"]) * int(value["height"]),
                # Color is NV12. Metric depth uses two bytes per pixel; legacy
                # packed NV12 depth uses three. Both include the mosaic padding.
                "decoded_segment_bytes": (
                    len(self.objects) * rows * columns * int(value["width"])
                    * int(value["height"]) * (7 if self.silhouette else 9) * self.segment_frames // 2
                ),
            }
            for value in self.representations
        )
        self.quest_min_representation_id = len(self.representations) - 1
        for representation_id, workload in enumerate(self.quest_level_workloads):
            pixels_fit = (
                self.quest_pixel_budget == 0
                or workload["pixels_per_frame"] <= self.quest_pixel_budget
            )
            decoded_fit = (
                self.quest_decoded_segment_bytes == 0
                or workload["decoded_segment_bytes"] <= self.quest_decoded_segment_bytes
            )
            if pixels_fit and decoded_fit:
                self.quest_min_representation_id = representation_id
                break
        configured_quality_cap = (
            quest_quality_cap if quest_quality_cap is not None
            else self.package.get("quest_quality_cap")
        )
        self.quest_quality_cap_mode = "automatic"
        if configured_quality_cap is not None:
            self.quest_min_representation_id = _quality_cap_representation_id(
                self.representations, configured_quality_cap
            )
            self.quest_quality_cap_mode = "explicit"
        self.feedback_timeout = float(self.package.get("feedback_timeout_seconds", 30.0))
        self._lock = threading.Lock()
        self._feedback: Feedback | None = None
        self._feedback_sequence = 0
        self._stop = threading.Event()
        self._empty_media_lock = threading.Lock()
        self._empty_media: dict[tuple, concurrent.futures.Future] = {}

    def _configure_encoder(self, encoder, gpus, object_workers, encode_workers,
                           cpu_threads_per_encode, nvenc_preset):
        logical_cpus = max(1, os.cpu_count() or 1)
        configured_gpus = gpus
        if configured_gpus is None:
            package_gpus = self.package.get("gpus", (0, 1))
            if isinstance(package_gpus, str):
                configured_gpus = tuple(
                    int(value.strip()) for value in package_gpus.split(",")
                    if value.strip()
                )
            elif isinstance(package_gpus, int):
                configured_gpus = (package_gpus,)
            else:
                configured_gpus = tuple(int(value) for value in package_gpus)
        if any(value < 0 for value in configured_gpus):
            raise ValueError("LiVo GPU indices must be non-negative")
        requested_encoder = encoder or self.package.get("encoder", "auto")
        if requested_encoder == "auto":
            # Five-frame segments are too short to amortize CUDA context and
            # encoder-session startup. A server with two CPU threads per stream
            # is faster with all 18 x265 jobs in flight on this host. Use NVENC
            # automatically only when the host does not have that CPU capacity.
            stream_count = len(self.objects) * 2
            cpu_can_fan_out = logical_cpus >= stream_count * 2
            nvenc_available = configured_gpus and has_ffmpeg_encoder(
                self.ffmpeg, "hevc_nvenc"
            )
            requested_encoder = (
                "libx265" if cpu_can_fan_out or not nvenc_available
                else "hevc_nvenc"
            )
        if requested_encoder not in ("libx265", "hevc_nvenc"):
            raise ValueError(f"unsupported LiVo encoder: {requested_encoder}")
        if requested_encoder == "hevc_nvenc" and not configured_gpus:
            raise ValueError("hevc_nvenc requires at least one GPU")
        self.encoder = requested_encoder
        self.ffmpeg = require_ffmpeg(self.ffmpeg, self.encoder)
        self.gpus = configured_gpus if self.encoder == "hevc_nvenc" else ()
        configured_object_workers = object_workers or self.package.get("object_workers")
        default_object_workers = min(len(self.objects), max(1, logical_cpus // 4))
        self.object_workers = max(1, min(
            len(self.objects), int(configured_object_workers or default_object_workers)
        ))
        if self.encoder == "hevc_nvenc":
            # This driver permits eight consumer NVENC sessions across the
            # system. Keep the other ten streams queued instead of letting
            # FFmpeg fail codec initialization during the 18-stream burst.
            default_encode_workers = min(len(self.objects) * 2, 8)
        else:
            default_encode_workers = min(len(self.objects) * 2, max(1, logical_cpus // 2))
        configured_encode_workers = encode_workers or self.package.get("encode_workers")
        self.encode_workers = max(1, min(
            len(self.objects) * 2,
            int(configured_encode_workers or default_encode_workers),
        ))
        default_cpu_threads = max(1, logical_cpus // self.encode_workers)
        configured_cpu_threads = (
            cpu_threads_per_encode or self.package.get("cpu_threads_per_encode")
        )
        self.cpu_threads_per_encode = max(
            1, int(configured_cpu_threads or default_cpu_threads)
        )
        self.nvenc_preset = nvenc_preset or self.package.get("nvenc_preset", "p1")

    def describe_workers(self) -> str:
        if self.prepared_media is not None:
            level = self.representations[self.quest_min_representation_id]["name"]
            return f"pre-encoded full-view clips, highest allowed level={level}"
        encoder = self.encoder
        if self.gpus:
            encoder += f" GPUs={','.join(str(value) for value in self.gpus)}"
            encoder += f" preset={self.nvenc_preset}"
        else:
            encoder += f" preset={self.preset} threads/encode={self.cpu_threads_per_encode}"
        floor = self.quest_min_representation_id
        workload = self.quest_level_workloads[floor]
        return (f"encoder={encoder} object-workers={self.object_workers} "
                f"encode-workers={self.encode_workers} opencv-threads=1 "
                f"quest-quality-cap={self.representations[floor]['name']}"
                f"({self.quest_quality_cap_mode}) "
                f"quest-pixels/frame={workload['pixels_per_frame']} "
                f"quest-decoded-segment-mib="
                f"{workload['decoded_segment_bytes'] / (1024 * 1024):.1f}")

    def _header(self) -> ConnectionHeader:
        return ConnectionHeader(
            mode=StreamMode.LIVO,
            width=int(self.package["view_width"]),
            height=int(self.package["view_height"]),
            fps_num=int(round(float(self.package["fps"]) * 1000)),
            fps_den=1000,
            block_size=self.dataset.block_size,
            objects=tuple(HeaderObject(value.object_id, value.name,
                                       value.source_frame_count, value.cameras)
                          for value in self.objects),
            calibration_hash=self.dataset.calibration_hash,
            livo_max_depth_mm=int(self.package["max_depth_mm"]),
        )

    def _feedback_loop(self, connection: socket.socket, log_path: Path) -> None:
        try:
            stream = connection.makefile("rb", buffering=0)
            with log_path.open("w", encoding="utf-8") as output:
                while not self._stop.is_set():
                    feedback = decode_feedback(read_message(stream))
                    with self._lock:
                        self._feedback = feedback
                        self._feedback_sequence += 1
                    output.write(json.dumps({
                        "time_ns": time.time_ns(),
                        "displayed_frame_id": feedback.displayed_frame_id,
                        "measured_fps": feedback.measured_fps,
                        "repeated_frames": feedback.repeated_frames,
                        "view_position": feedback.view_position,
                        "view_forward": feedback.view_forward,
                        "view_up": feedback.view_up,
                        "vertical_fov_degrees": feedback.vertical_fov_degrees,
                        "aspect": feedback.view_aspect,
                        "near": feedback.view_near,
                        "far": feedback.view_far,
                        "bandwidth_mbps": feedback.bandwidth_mbps,
                    }, separators=(",", ":")) + "\n")
                    output.flush()
        except (EOFError, OSError, ValueError):
            self._stop.set()

    def _wait_for_feedback(
        self, after_feedback_sequence: int, min_displayed: int | None = None,
    ) -> tuple[Feedback, ViewerFrustum | None, int]:
        deadline = time.monotonic() + self.feedback_timeout
        while not self._stop.is_set():
            with self._lock:
                feedback = self._feedback
                sequence = self._feedback_sequence
            if feedback is not None and sequence > after_feedback_sequence:
                try:
                    frustum = _frustum_from_feedback(feedback)
                except ValueError:
                    # Older clients can report bandwidth without a complete pose.
                    if self.prepared_media is not None and feedback.bandwidth_mbps is not None:
                        return feedback, None, sequence
                else:
                    if min_displayed is None or min_displayed <= feedback.displayed_frame_id < (1 << 64) - 1:
                        return feedback, frustum, sequence
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("timed out waiting for fresh LiVo headset feedback")
            self._stop.wait(min(0.01, remaining))
        raise ConnectionError("Quest disconnected while LiVo waited for feedback")

    def _source_pair(self, obj, dataset_root: Path, master_frame: int,
                     frustum: ViewerFrustum | None):
        colors, depths = [], []
        kept = source_points = 0
        for camera in obj.cameras:
            rgb_path, depth_path = obj.image_paths(
                dataset_root, master_frame, camera.camera_id
            )
            rgb, depth = read_rgb(rgb_path), read_depth(depth_path)
            source_valid = int(np.count_nonzero(depth))
            source_points += source_valid
            if frustum is None:  # prepare complete calibrated views for later reuse
                rgb[depth == 0] = 0
                camera_kept = source_valid
            else:
                rgb, depth, camera_kept = cull_rgbd(rgb, depth, camera, frustum)
            kept += camera_kept
            colors.append(rgb)
            depths.append(depth)
        return compose_views(colors), compose_views(depths), kept, source_points

    def _distortion_samples(self, pairs, frame_ids, camera_count, width, height,
                            kept, color_path, depth_path, encode_pool, ranges=None):
        first_offset = (self.start_frame - frame_ids[0]) % 3
        offsets = range(first_offset, len(pairs), 3)
        pixels = camera_count * width * height
        samples = [{"frame": frame_ids[j], "pixels": pixels, "color_sse": 0., "depth_sse": 0.}
                   for j in offsets]
        if not samples or not kept:
            return samples

        # Padding occupies the end of the last tile row. Include only real views.
        columns = int(self.package["tile_columns"])
        mosaic_shape = pairs[0][1].shape
        mask = np.zeros(mosaic_shape, np.uint8)
        for index in range(camera_count):
            row, column = divmod(index, columns)
            mask[row * height:(row + 1) * height, column * width:(column + 1) * width] = 1

        def color_errors():
            frames = decoded_frames(
                color_path, width=mosaic_shape[1], height=mosaic_shape[0],
                depth=False, ffmpeg=self.ffmpeg, frame_stride=3, first_offset=first_offset,
            )
            return [cv2.norm(image, pairs[j][0], cv2.NORM_L2SQR, mask)
                    for j, image in zip(offsets, frames, strict=True)]

        color_future = encode_pool.submit(color_errors)
        if self.silhouette:
            layout = list(depth_silhouette.tiles(camera_count, width, height))
            frames = depth_silhouette.read_planes(depth_path, mosaic_shape, len(pairs), self.ffmpeg)
            for j, planes in enumerate(frames):
                if j in offsets:
                    metric = depth_silhouette.decode_planes(planes << 6, ranges, layout)
                    samples[(j - first_offset) // 3]["depth_sse"] = cv2.norm(
                        metric, pairs[j][1], cv2.NORM_L2SQR, mask)
        else:
            frames = decoded_frames(
                depth_path, width=mosaic_shape[1] * 2, height=mosaic_shape[0],
                depth=True, ffmpeg=self.ffmpeg, frame_stride=3, first_offset=first_offset,
            )
            for j, sample, packed in zip(offsets, samples, frames, strict=True):
                errors = {}
                for step in self.depth_steps:
                    metric = unscale_depth(unpack_depth_bytes(quantize_packed_depth(packed, step)),
                                           self.package["max_depth_mm"])
                    errors[step] = cv2.norm(metric, pairs[j][1], cv2.NORM_L2SQR, mask)
                sample.update(depth_sse=errors[1], depth_sse_by_step=errors)
        for sample, error in zip(samples, color_future.result(), strict=True):
            sample["color_sse"] = error
        return samples

    def _encode_object(self, object_id: int, representation_id: int,
                       frame_ids: tuple[int, ...], frustum: ViewerFrustum,
                       work_dir: Path, object_slot: int,
                       encode_pool: concurrent.futures.Executor,
                       split: float | None = None, scene_target_kbps: int | None = None,
                       ) -> tuple[LivoObjectSegment, dict]:
        representation = self.representations[representation_id]
        obj = self.representation_objects[representation_id][object_id]
        dataset_root = self.representation_roots[representation_id]
        if scene_target_kbps is None:
            scene_target_kbps = self.level_costs_kbps[representation_id]
        total_kbps = max(2, round(scene_target_kbps / len(self.objects)))
        if split is None:
            split = float(self.package["depth_split"])
        depth_kbps = min(total_kbps - 1, max(1, round(total_kbps * split)))
        color_kbps = (total_kbps - depth_kbps) * self.color_multiplier
        source_started = time.perf_counter_ns()
        pairs = [
            self._source_pair(obj, dataset_root, frame_id, frustum)
            for frame_id in frame_ids
        ]
        source_ns = time.perf_counter_ns() - source_started
        color_path = work_dir / f"{obj.object_id}_color.mp4"
        depth_path = work_dir / f"{obj.object_id}_depth.mp4"
        frame_count = len(frame_ids)
        kept = sum(value[2] for value in pairs)
        source = sum(value[3] for value in pairs)
        color_gpu = self.gpus[(object_slot * 2) % len(self.gpus)] if self.gpus else None
        depth_gpu = self.gpus[(object_slot * 2 + 1) % len(self.gpus)] if self.gpus else None
        if self.exact_depth_carrier:
            depth_gpu = None
        encoder_preset = self.nvenc_preset if self.encoder == "hevc_nvenc" else self.preset

        def run_encode(frames, path: Path, *, width: int, height: int,
                       bitrate: int, depth: bool, gpu: int | None) -> int:
            started = time.perf_counter_ns()
            encode_hevc(
                frames, path, width=width, height=height,
                fps=float(self.package["fps"]), bitrate_kbps=bitrate,
                frame_count=frame_count, depth=depth, ffmpeg=self.ffmpeg,
                preset=self.preset if depth and self.exact_depth_carrier else encoder_preset,
                encoder="libx265" if depth and self.exact_depth_carrier else self.encoder,
                gpu=gpu, cpu_threads=self.cpu_threads_per_encode,
                lossless=depth and self.exact_depth_carrier,
            )
            return time.perf_counter_ns() - started

        color_width = int(representation["width"]) * int(self.package["tile_columns"])
        media_height = int(representation["height"]) * int(self.package["tile_rows"])
        ranges = None
        if self.silhouette:
            layout = list(depth_silhouette.tiles(len(obj.cameras), representation["width"], representation["height"]))
            ranges = depth_silhouette.segment_ranges(np.stack([pair[1] for pair in pairs]), layout)
            depth_path = work_dir / f"{obj.object_id}_depth.hevc"
        # A fully culled object produces the same pair of all-zero clips for
        # every segment of this shape. Coordinate the first producer through a
        # Future, then reuse its bytes across objects and later segments.
        empty_key = None
        empty_future = None
        empty_owner = False
        if kept == 0:
            empty_key = (
                representation_id, frame_count, color_kbps, depth_kbps,
                self.encoder, encoder_preset, self.lossless_depth,
            )
            with self._empty_media_lock:
                empty_future = self._empty_media.get(empty_key)
                if empty_future is None:
                    empty_future = concurrent.futures.Future()
                    self._empty_media[empty_key] = empty_future
                    empty_owner = True

        if empty_future is not None and not empty_owner:
            color, depth = empty_future.result()
            color_encode_ns = depth_encode_ns = 0
        else:
            try:
                color_future = encode_pool.submit(
                    run_encode, (value[0] for value in pairs), color_path,
                    width=color_width, height=media_height, bitrate=color_kbps,
                    depth=False, gpu=color_gpu,
                )
                if self.silhouette:
                    plugin_dir = self.package.get("gst_plugin_dir")
                    depth_future = encode_pool.submit(
                        depth_silhouette.encode_live_depth, pairs, ranges, layout, depth_path,
                        int(self.package["fps"]), depth_kbps, self.package.get("gst_depth_encoder", "nvcudah265enc"),
                        self.root / plugin_dir if plugin_dir else None)
                else:
                    depth_future = encode_pool.submit(
                        run_encode,
                        (pack_depth_bytes(scale_depth(
                            value[1], int(self.package["max_depth_mm"])
                        )) for value in pairs),
                        depth_path, width=color_width * 2, height=media_height,
                        bitrate=depth_kbps, depth=True, gpu=depth_gpu,
                    )
                color_encode_ns = color_future.result()
                depth_encode_ns = depth_future.result()
                color, depth = color_path.read_bytes(), depth_path.read_bytes()
                if self.silhouette:
                    header = depth_silhouette.LIVE_HEADER.pack(b"LDS1", color_width, media_height,
                                                               len(layout), frame_count)
                    depth = header + ranges.tobytes() + depth
            except BaseException as error:
                if empty_owner:
                    assert empty_future is not None
                    empty_future.set_exception(error)
                    with self._empty_media_lock:
                        self._empty_media.pop(empty_key, None)
                raise
            if empty_owner:
                assert empty_future is not None
                empty_future.set_result((color, depth))
        record = LivoObjectSegment(
            obj.object_id, frame_ids[0], frame_count, color, depth,
            representation_id,
        )
        samples = self._distortion_samples(
            pairs, frame_ids, len(obj.cameras), int(representation["width"]),
            int(representation["height"]), kept, color_path, depth_path, encode_pool, ranges,
        ) if self.split_mode == "adaptive" else []
        metrics = {
            "object_id": obj.object_id,
            "object": obj.name,
            "representation_id": representation_id,
            "level": representation["name"],
            "view_width": representation["width"],
            "view_height": representation["height"],
            "encoder_target_bitrate_kbps": color_kbps + depth_kbps,
            "base_color_target_kbps": total_kbps - depth_kbps,
            "color_bitrate_multiplier": self.color_multiplier,
            "depth_split": split,
            "color_target_kbps": color_kbps,
            "depth_target_kbps": depth_kbps,
            "distortion_samples": samples,
            "source_valid_pixels": source,
            "kept_valid_pixels": kept,
            "kept_fraction": kept / source if source else 0.0,
            "color_bytes": len(color),
            "depth_bytes": len(depth),
            "source_prepare_ns": source_ns,
            "color_encode_ns": color_encode_ns,
            "depth_encode_ns": depth_encode_ns,
            "empty_media_cache_hit": empty_future is not None and not empty_owner,
            "color_gpu": color_gpu,
            "depth_gpu": depth_gpu,
        }
        return record, metrics

    def _fit_scene_depth(self, records, metrics, work_dir, pool, scene_target):
        """Select one common precision by measuring complete encoded scene depth payloads."""
        fps = self.package["fps"]
        bytes_per_kbps = 125 * records[0].frame_count / fps
        depth_budget = sum(m["depth_target_kbps"] for m in metrics) * bytes_per_kbps
        # Short color clips can exceed the requested rate. Account for their actual
        # size and the segment framing when selecting the depth precision.
        first = records[0]
        placeholders = tuple(replace(r, color=b"x", depth=b"x") for r in records)
        envelope = LivoSegment(0, 0, 0, first.master_start_frame, first.frame_count, placeholders)
        overhead = 4 + len(encode_livo_segment(envelope)) - 2 * len(records)
        available = scene_target * bytes_per_kbps - overhead - sum(len(r.color) for r in records)
        budget = min(depth_budget, available)
        payloads = [r.depth for r in records]
        if self.silhouette:
            return None, sum(map(len, payloads)) <= budget
        step = 1

        def encode_precision(record, metric, spacing):
            if metric["kept_valid_pixels"] == 0:
                return record.depth
            src = work_dir / f"{record.object_id}_depth.mp4"
            dst = work_dir / f"{record.object_id}_depth_q{spacing}.mp4"
            w = 2 * metric["view_width"] * self.package["tile_columns"]
            h = metric["view_height"] * self.package["tile_rows"]
            frames = decoded_frames(src, width=w, height=h, depth=True, ffmpeg=self.ffmpeg)
            encode_hevc((quantize_packed_depth(f, spacing) for f in frames), dst,
                        width=w, height=h, fps=fps, bitrate_kbps=metric["depth_target_kbps"],
                        frame_count=record.frame_count, depth=True, ffmpeg=self.ffmpeg,
                        preset=self.preset, cpu_threads=self.cpu_threads_per_encode, lossless=True)
            return dst.read_bytes()

        for spacing in self.depth_steps[1:]:
            if sum(map(len, payloads)) <= budget:
                break
            jobs = [pool.submit(encode_precision, r, m, spacing)
                    for r, m in zip(records, metrics, strict=True)]
            candidate = [job.result() for job in jobs]
            if sum(map(len, candidate)) < sum(map(len, payloads)):
                payloads, step = candidate, spacing
        for i, (m, payload) in enumerate(zip(metrics, payloads, strict=True)):
            records[i] = replace(records[i], depth=payload)
            m["depth_bytes"] = len(payload)
            for sample in m["distortion_samples"]:
                errors = sample.pop("depth_sse_by_step", None)
                if errors is not None:
                    sample["depth_sse"] = errors[step]
        return step, sum(map(len, payloads)) <= budget

    def serve_connection(self, connection: socket.socket) -> None:
        self._stop.clear()
        with self._lock:
            self._feedback = None
            self._feedback_sequence = 0
        header_packet = frame_message(encode_connection(self._header()))
        connection.sendall(header_packet)
        feedback_thread = threading.Thread(
            target=self._feedback_loop,
            args=(connection, self.output_dir / "client_feedback.jsonl"), daemon=True,
        )
        feedback_thread.start()
        metrics_path = self.output_dir / "server_segments.jsonl"
        packet_path = self.output_dir / "packets.v4ds"
        if not self.save_packets:
            packet_path.unlink(missing_ok=True)
        packet_context = (packet_path.open("wb") if self.save_packets
                          else contextlib.nullcontext(None))
        final_frame = -1
        last_feedback_sequence = 0
        split_controller = (None if self.prepared_media else
                            DepthSplitController(split=float(self.package["depth_split"])))
        try:
            with metrics_path.open("w", encoding="utf-8") as metrics, \
                    packet_context as packet_log, \
                    contextlib.ExitStack() as pools:
                if self.prepared_media is None:
                    object_pool = pools.enter_context(concurrent.futures.ThreadPoolExecutor(
                        max_workers=self.object_workers, thread_name_prefix="livo-source"))
                    encode_pool = pools.enter_context(concurrent.futures.ThreadPoolExecutor(
                        max_workers=self.encode_workers, thread_name_prefix="livo-encode"))
                if packet_log is not None:
                    packet_log.write(header_packet)
                    packet_log.flush()
                for segment_id in range(self.segment_count):
                    # Use fresh bandwidth feedback for each segment, even while
                    # Quest is still decoding the preceding packet.
                    # Empty segments are tiny. Limit decisions to the two segments
                    # ahead of playback so a turn can bring a performer back promptly.
                    min_displayed = (self.prepared_windows[segment_id - 2][0]
                                     if self.prepared_media and segment_id >= 2 else None)
                    feedback, frustum, last_feedback_sequence = self._wait_for_feedback(
                        last_feedback_sequence, min_displayed
                    )
                    bandwidth_mbps = max(0.0, float(feedback.bandwidth_mbps or 0.0))
                    abr_budget_kbps = int(
                        bandwidth_mbps * 1000 * self.bandwidth_safety_factor
                    )
                    visible = self.objects
                    if self.prepared_media is not None:
                        segment_start, source_start, count, costs = self.prepared_windows[segment_id]
                        if frustum is not None:
                            visible = frustum.visible_placements(self.objects)
                            if len(visible) != len(self.objects):
                                costs = self.prepared_media.scene_costs(
                                    source_start, count, (obj.object_id for obj in visible))
                    else:
                        costs = self.wire_costs_kbps
                        segment_start = self.start_frame + segment_id * self.segment_frames
                        count = min(self.segment_frames,
                                    self.start_frame + self.frame_count - segment_start)
                    network_selection = self.abr.select(costs, abr_budget_kbps)
                    selection = self.abr.select(costs, abr_budget_kbps, self.quest_min_representation_id)
                    if self.prepared_media is not None:
                        read_started = time.perf_counter_ns()
                        records, object_metrics = self.prepared_media.read_scene(
                            visible, selection.representation_id, source_start, count, segment_start)
                        read_ns = time.perf_counter_ns() - read_started
                        encoded_ns = 0
                        depth_step = depth_fits = None
                        depth_split = object_metrics[0]["depth_split"] if object_metrics else None
                        scene_target = sum(m["encoder_target_bitrate_kbps"] for m in object_metrics)
                        split_updates = []
                    else:
                        read_ns = 0
                        frame_ids = tuple(range(segment_start, segment_start + count))
                        adaptive = self.split_mode == "adaptive"
                        scene_target = (min(abr_budget_kbps, self.level_costs_kbps[0])
                                        if adaptive else selection.selected_kbps)
                        if self.silhouette:
                            target = self.level_costs_kbps[selection.representation_id]
                            scene_target = min(target, abr_budget_kbps * target // selection.selected_kbps)
                        if adaptive:
                            self._empty_media.clear()
                        depth_split = split_controller.split
                        encoded_started = time.perf_counter_ns()
                        object_metrics = []
                        with tempfile.TemporaryDirectory(prefix="orbit-livo-") as temporary:
                            work_dir = Path(temporary)
                            futures = [
                                object_pool.submit(
                                    self._encode_object, obj.object_id,
                                    selection.representation_id, frame_ids, frustum,
                                    work_dir, object_slot, encode_pool, depth_split, scene_target,
                                )
                                for object_slot, obj in enumerate(self.objects)
                            ]
                            completed = [future.result() for future in futures]
                            records = [value[0] for value in completed]
                            object_metrics = [value[1] for value in completed]
                            depth_step, depth_fits = (
                                self._fit_scene_depth(records, object_metrics, work_dir, encode_pool, scene_target)
                                if adaptive else (None, None)
                            )
                        split_updates = _scene_split_updates(split_controller, object_metrics)
                        encoded_ns = time.perf_counter_ns() - encoded_started
                    message = LivoSegment(
                        segment_id, time.time_ns(), time.time_ns(), segment_start,
                        count, tuple(records),
                    )
                    payload = encode_livo_segment(message)
                    packet = frame_message(payload)
                    sent_started = time.perf_counter_ns()
                    connection.sendall(packet)
                    sent_ns = time.perf_counter_ns() - sent_started
                    if packet_log is not None:
                        packet_log.write(packet)
                        packet_log.flush()
                    visible_ids = {obj.object_id for obj in visible}
                    metrics.write(json.dumps({
                        "segment_id": segment_id,
                        "master_start_frame": segment_start,
                        "frame_count": count,
                        "view_feedback_frame": feedback.displayed_frame_id,
                        "view_feedback_sequence": last_feedback_sequence,
                        "view_position": feedback.view_position,
                        "view_forward": feedback.view_forward,
                        "view_up": feedback.view_up,
                        "vertical_fov_degrees": feedback.vertical_fov_degrees,
                        "aspect": feedback.view_aspect,
                        "near": feedback.view_near,
                        "far": feedback.view_far,
                        "bandwidth_mbps": bandwidth_mbps,
                        "abr_budget_kbps": selection.budget_kbps,
                        "abr_selected_kbps": selection.selected_kbps,
                        "abr_budget_satisfied": selection.budget_satisfied,
                        "network_representation_id": network_selection.representation_id,
                        "representation_id": selection.representation_id,
                        "level": self.representations[selection.representation_id]["name"],
                        "quality_limited_by_quest": (
                            selection.representation_id
                            > network_selection.representation_id
                        ),
                        "quest_min_representation_id": self.quest_min_representation_id,
                        "quest_quality_cap_mode": self.quest_quality_cap_mode,
                        "quest_pixel_budget": self.quest_pixel_budget,
                        "quest_decoded_segment_budget_bytes": self.quest_decoded_segment_bytes,
                        "quest_pixels_per_frame": self.quest_level_workloads[
                            selection.representation_id
                        ]["pixels_per_frame"],
                        "quest_decoded_segment_bytes": self.quest_level_workloads[
                            selection.representation_id
                        ]["decoded_segment_bytes"],
                        "encoder": self.encoder,
                        "encoder_preset": (
                            self.nvenc_preset if self.encoder == "hevc_nvenc" else self.preset
                        ),
                        "gpus": self.gpus,
                        "object_workers": self.object_workers,
                        "encode_workers": self.encode_workers,
                        "cpu_threads_per_encode": self.cpu_threads_per_encode,
                        "depth_lossless": self.exact_depth_carrier and depth_step in (1, None),
                        "depth_carrier_lossless": self.exact_depth_carrier,
                        "depth_quantization_step": depth_step,
                        "depth_budget_satisfied": depth_fits,
                        "scene_encoder_target_kbps": scene_target,
                        "wire_budget_satisfied": len(packet) * 8 * self.package["fps"]
                                                <= abr_budget_kbps * 1000 * count,
                        "split_mode": "baked" if self.prepared_media else self.split_mode,
                        "depth_split": depth_split,
                        "next_depth_split": None if self.prepared_media else split_controller.split,
                        "split_updates": split_updates,
                        "object_culling": ("headset_frustum" if frustum is not None else "missing_frustum")
                                          if self.prepared_media else "none",
                        "culled_objects": [obj.name for obj in self.objects if obj.object_id not in visible_ids],
                        "pixel_culling": "full_view" if self.prepared_media else "server_live_before_encode",
                        "prepared_read_ns": read_ns,
                        "objects": object_metrics,
                        "payload_bytes": len(payload) + 4,
                        "encode_ns": encoded_ns,
                        "send_ns": sent_ns,
                    }, separators=(",", ":")) + "\n")
                    metrics.flush()
                    final_frame = segment_start + count - 1

                finish_deadline = time.monotonic() + self.feedback_timeout
                while final_frame >= 0 and not self._stop.is_set() \
                        and time.monotonic() < finish_deadline:
                    with self._lock:
                        displayed = self._feedback.displayed_frame_id if self._feedback else None
                    if displayed is not None and displayed != (1 << 64) - 1 \
                            and displayed >= final_frame:
                        break
                    self._stop.wait(0.05)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            self._stop.set()
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            connection.close()

    def run(self, host: str, port: int) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((host, port))
            listener.listen(1)
            print(f"LiVo on-demand server listening on {host}:{port}", flush=True)
            # Serve connection after connection. serve_connection resets every
            # per-connection field it owns, so this is only a matter of not
            # letting one client's exit take the process with it.
            #
            # It used to accept exactly once, and a Quest that goes away for any
            # reason - the headset pausing, which closes the baseline socket by
            # design, or a run the operator abandons - raises out of
            # _wait_for_view and ended the process. Every A press after that in
            # the same session was then refused at the TCP level, which reads on
            # the client as "LiVo is broken" rather than "the server exited two
            # minutes ago". Only socket-level faults are contained here; an
            # encoder or package fault is a real defect and still exits.
            while True:
                connection, address = listener.accept()
                print(f"Quest connected from {address[0]}:{address[1]}", flush=True)
                try:
                    self.serve_connection(connection)
                except OSError as error:  # ConnectionError/TimeoutError included
                    print(f"LiVo run ended early ({type(error).__name__}: {error}); "
                          "still listening for the next connection", flush=True)
                else:
                    print("LiVo run finished; still listening for the next "
                          "connection", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream pre-encoded LiVo clips or encode a source-only RGB-D package"
    )
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="directory for session logs and captured packets")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=12345)
    parser.add_argument("--ffmpeg", help="override the indexed FFmpeg executable")
    parser.add_argument("--preset", help="override the indexed x265 preset")
    parser.add_argument("--encoder", choices=("auto", "libx265", "hevc_nvenc"),
                        help="HEVC encoder (auto chooses from host CPU capacity and FFmpeg)")
    parser.add_argument("--gpus", help="comma-separated NVENC GPU indices (default: 0,1)")
    parser.add_argument("--object-workers", type=int,
                        help="parallel RGB-D read/cull/object preparation workers")
    parser.add_argument("--encode-workers", type=int,
                        help="maximum simultaneous color/depth FFmpeg encodes")
    parser.add_argument("--cpu-threads-per-encode", type=int,
                        help="x265 threads reserved for each simultaneous encode")
    parser.add_argument("--nvenc-preset", choices=tuple(f"p{i}" for i in range(1, 8)),
                        help="NVENC performance/quality preset (default: p1)")
    parser.add_argument("--quest-pixel-budget", type=int,
                        help="maximum source pixels reconstructed per Quest frame "
                             "(default: 1600000; 0 disables)")
    parser.add_argument("--quest-decoded-segment-mib", type=float,
                        help="maximum decoded NV12 MiB retained per LiVo segment "
                             "(default: 256; 0 disables)")
    parser.add_argument("--quest-quality-cap",
                        help="explicit maximum Quest quality, e.g. level_5; "
                             "overrides the automatic compute/memory cap")
    parser.add_argument(
        "--save-packets", action="store_true",
        help="retain the transmitted packets.v4ds payload stream (disabled by default)",
    )
    parser.add_argument("--prepared-only", action="store_true", default=None,
                        help="require indexed pre-encoded clips for every streamed segment")
    parser.add_argument("--frames", type=int, help="presentation frames, looping the indexed source")
    parser.add_argument("--objects", nargs="+",
                        help="object names to serve; default is the enabled set "
                             "in vstream/config.py")
    args = parser.parse_args()
    gpus = None if args.gpus is None else tuple(
        int(value.strip()) for value in args.gpus.split(",") if value.strip()
    )
    server = LivoOnDemandServer(
        args.package_dir, ffmpeg=args.ffmpeg, preset=args.preset,
        encoder=args.encoder, gpus=gpus, object_workers=args.object_workers,
        encode_workers=args.encode_workers,
        cpu_threads_per_encode=args.cpu_threads_per_encode,
        nvenc_preset=args.nvenc_preset,
        quest_pixel_budget=args.quest_pixel_budget,
        quest_decoded_segment_mib=args.quest_decoded_segment_mib,
        quest_quality_cap=args.quest_quality_cap,
        save_packets=args.save_packets, prepared_only=args.prepared_only,
        objects=args.objects, frames=args.frames, output_dir=args.output_dir,
    )
    print(f"LiVo scene: {', '.join(obj.name for obj in server.objects)}", flush=True)
    print(f"LiVo execution profile: {server.describe_workers()}", flush=True)
    server.run(args.host, args.port)


if __name__ == "__main__":
    main()
