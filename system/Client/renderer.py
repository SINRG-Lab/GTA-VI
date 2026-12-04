"""Interactive Open3D playback sidecar for the Node streaming client.

The process speaks newline-delimited JSON over stdin/stdout.  All diagnostic
output goes to stderr or structured ``log`` events so stdout remains a clean
protocol stream.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d

from decode_cache import DecodeCache


def ffconcat_entry(path: Path) -> str:
    """Quote one absolute path for FFmpeg's concat-demuxer file format."""
    escaped = str(path.resolve()).replace("'", "'\\''")
    return f"file '{escaped}'\n"


def emit(event: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(event, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def camera_to_json(camera: o3d.camera.PinholeCameraParameters) -> dict[str, Any]:
    intrinsic = camera.intrinsic
    extrinsic = np.asarray(camera.extrinsic)
    intrinsic_matrix = np.asarray(intrinsic.intrinsic_matrix)
    if not np.isfinite(extrinsic).all() or not np.isfinite(intrinsic_matrix).all():
        raise ValueError("Open3D returned non-finite camera parameters")
    return {
        "class_name": "PinholeCameraParameters",
        # Open3D stores these flattened in column-major order in its JSON.
        "extrinsic": extrinsic.reshape(-1, order="F").tolist(),
        "intrinsic": {
            "height": int(intrinsic.height),
            "intrinsic_matrix": intrinsic_matrix.reshape(-1, order="F").tolist(),
            "width": int(intrinsic.width),
        },
        "version_major": 1,
        "version_minor": 0,
    }


def camera_from_json(data: dict[str, Any]) -> o3d.camera.PinholeCameraParameters:
    out = o3d.camera.PinholeCameraParameters()
    intr = data["intrinsic"]
    intrinsic = o3d.camera.PinholeCameraIntrinsic()
    intrinsic.set_intrinsics(
        int(intr["width"]),
        int(intr["height"]),
        float(intr["intrinsic_matrix"][0]),
        float(intr["intrinsic_matrix"][4]),
        float(intr["intrinsic_matrix"][6]),
        float(intr["intrinsic_matrix"][7]),
    )
    out.intrinsic = intrinsic
    out.extrinsic = np.asarray(data["extrinsic"], dtype=float).reshape(
        (4, 4), order="F"
    )
    return out


def resize_camera_intrinsic(
    camera: o3d.camera.PinholeCameraParameters, width: int, height: int
) -> o3d.camera.PinholeCameraParameters:
    source = camera.intrinsic
    source_width = max(1, int(source.width))
    source_height = max(1, int(source.height))
    scale_x = width / float(source_width)
    scale_y = height / float(source_height)
    matrix = source.intrinsic_matrix
    resized = o3d.camera.PinholeCameraIntrinsic()
    resized.set_intrinsics(
        width,
        height,
        float(matrix[0, 0]) * scale_x,
        float(matrix[1, 1]) * scale_y,
        float(matrix[0, 2]) * scale_x,
        float(matrix[1, 2]) * scale_y,
    )
    camera.intrinsic = resized
    return camera


@dataclass
class PreparedClip:
    segment_id: int
    object_name: str
    rep_id: str
    frames: list[o3d.geometry.TriangleMesh]
    decode_ms: float
    disk_cache_hit: bool = False


# ----------------------------- camera keyboard -----------------------------
# Open3D passes GLFW key codes straight through, and a registered callback
# REPLACES the legacy Visualizer's own binding for that key. So these are chosen
# to leave the built-ins that matter alone: Q/Esc close the window (which is how
# a run is ended), R resets the view, P captures a screenshot, H prints help,
# [ ] change field of view, +/- point size, L toggles lighting.
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP = 262, 263, 264, 265
KEY_SPACE = 32
GLFW_RELEASE = 0
GLFW_PRESS = 1
GLFW_MOD_SHIFT = 0x0001
GLFW_MOD_CONTROL = 0x0002

# key -> (kind, (forward, right, up)) for "move", (yaw, pitch) for "orbit".
# camera_local_translate takes (forward, right, up) in camera space; rotate()
# takes mouse-drag-like pixel deltas and orbits about the current lookat, which
# keeps the arrow keys consistent with dragging.
CAMERA_KEYS: dict[int, tuple[str, tuple[float, ...]]] = {
    ord("W"): ("move", (1.0, 0.0, 0.0)),
    ord("S"): ("move", (-1.0, 0.0, 0.0)),
    ord("A"): ("move", (0.0, -1.0, 0.0)),
    ord("D"): ("move", (0.0, 1.0, 0.0)),
    ord("E"): ("move", (0.0, 0.0, 1.0)),
    ord("Z"): ("move", (0.0, 0.0, -1.0)),
    KEY_LEFT: ("orbit", (-1.0, 0.0)),
    KEY_RIGHT: ("orbit", (1.0, 0.0)),
    KEY_UP: ("orbit", (0.0, -1.0)),
    KEY_DOWN: ("orbit", (0.0, 1.0)),
}

CAMERA_HELP = (
    "camera keys: W/S forward/back, A/D left/right, E/Z up/down, "
    "arrows orbit, Shift faster, Ctrl finer, Space reset pose, "
    "V save viewpoint (mouse drag/scroll still work)"
)


class InteractiveRenderer:
    def __init__(self) -> None:
        self.commands: queue.Queue[dict[str, Any]] = queue.Queue()
        self.completed: queue.Queue[tuple[dict[str, Any], Future]] = queue.Queue()
        # One worker per object is the honest requirement: a segment stages up
        # to len(objects) clips and has one segment interval to finish them.
        # The old default of 2 was ~8x short, which starved whichever objects
        # happened to be submitted last (see stage_segment's ordering).
        self.executor = ThreadPoolExecutor(
            max_workers=max(1, int(os.environ.get(
                "VS4D_DECODE_WORKERS", str(min(8, os.cpu_count() or 2))
            )))
        )
        self.vis: o3d.visualization.Visualizer | None = None
        self.width = 1280
        self.height = 720
        self.fps = 30
        self.frame_count = 60
        self.draco_decoder = os.environ.get("VS4D_DRACO_DECODER", "draco_decoder")
        self.ffmpeg = os.environ.get("VS4D_FFMPEG", "ffmpeg")
        self.running = True
        self.configured = False
        self.frame_sequence = 0
        self.source_frame = 0
        self.logical_segment = 0
        self.last_tick = time.monotonic()
        self.next_frame_at = self.last_tick
        self.active: dict[str, PreparedClip] = {}
        self.policy: dict[str, str] = {}
        self.last_displayed_index: dict[str, int] = {}
        self.scene_geometries: dict[str, o3d.geometry.TriangleMesh] = {}
        self.initial_camera: dict[str, Any] | None = None
        self.last_valid_camera: dict[str, Any] | None = None
        self.placeholder: o3d.geometry.TriangleMesh | None = None
        # Newest last. At most one running plus one queued decode per object.
        self.pending_by_object: dict[str, list[tuple[dict[str, Any], Future]]] = {}
        self.aliases_by_future: dict[Future, list[int]] = {}
        self.clip_cache: OrderedDict[tuple[str, str], PreparedClip] = OrderedDict()
        # The published ladder is one rung set per object, so caching that many
        # keeps every rung the ABR can pick resident. Affordable only because
        # textures are downscaled by DecodeCache.
        self.clip_cache_per_object = max(
            1, int(os.environ.get("VS4D_DECODED_REP_CACHE_PER_OBJECT", "8"))
        )
        # Survives the process: decoding a representation is a one-time cost.
        self.decode_cache = DecodeCache()
        # What stage_segment last asked for, per object. Guards against a slow
        # decode of a superseded representation clobbering a newer one.
        self.desired_by_object: dict[str, tuple[int, str]] = {}
        # Aging input for the decode queue order.
        self.last_ready_at: dict[str, float] = {}

        # Keyboard camera control. Keys are tracked as held/released rather than
        # stepped per event so motion is smooth and frame-rate independent.
        self.keyboard_camera = os.environ.get(
            "VS4D_CAMERA_KEYBOARD", "1"
        ).strip().lower() not in ("0", "false", "no")
        self.held_keys: dict[int, int] = {}
        self.reset_camera_requested = False
        self.save_camera_requested = False
        self.saved_camera_count = 0
        # Union bounds of everything decoded so far, recomputed when the set of
        # on-screen objects changes. Drives both the key step size and the
        # view frustum.
        self.scene_bounds_cache: tuple[np.ndarray, np.ndarray] | None = None
        self.scene_bounds_key: frozenset[str] = frozenset()
        self.last_input_at = time.monotonic()
        # Scene diagonals per second at nominal speed; the scene here is in
        # large units (the startup placeholder is 1000 across), so a fixed step
        # would be either invisible or a teleport.
        self.camera_move_rate = float(os.environ.get("VS4D_CAMERA_MOVE_RATE", "0.5"))
        # rotate() units (pixels of equivalent mouse drag) per second.
        self.camera_turn_rate = float(os.environ.get("VS4D_CAMERA_TURN_RATE", "400"))
        self.viewpoint_save_dir = Path(
            os.environ.get("VS4D_VIEWPOINT_SAVE_DIR")
            or (Path(__file__).resolve().parent / "viewpoints" / "captured")
        )

    def stdin_reader(self) -> None:
        for line in sys.stdin:
            try:
                message = json.loads(line)
            except Exception as exc:
                emit({"type": "error", "message": f"bad command: {exc}"})
                continue
            self.commands.put(message)
        self.commands.put({"type": "shutdown"})

    def configure(self, msg: dict[str, Any]) -> None:
        self.width = int(msg.get("width", self.width))
        self.height = int(msg.get("height", self.height))
        self.fps = int(msg.get("fps", self.fps))
        self.frame_count = int(msg.get("frameCount", self.frame_count))
        self.draco_decoder = str(msg.get("dracoDecoder") or self.draco_decoder)
        self.ffmpeg = str(msg.get("ffmpeg") or self.ffmpeg)
        self.initial_camera = msg.get("initialCamera")

        # VisualizerWithKeyCallback is a drop-in subclass; the plain Visualizer
        # has no way to register key handlers at all.
        self.vis = (
            o3d.visualization.VisualizerWithKeyCallback()
            if self.keyboard_camera
            else o3d.visualization.Visualizer()
        )
        ok = self.vis.create_window(
            window_name="4D Video Streaming Client",
            width=self.width,
            height=self.height,
            visible=True,
        )
        if not ok:
            raise RuntimeError("Open3D could not create a window")
        if self.keyboard_camera:
            self.register_camera_keys()
            emit({"type": "log", "level": "info", "message": CAMERA_HELP})
        # ViewControl cannot accept a pinhole camera against an empty bounding
        # box: it silently turns the translation into NaN. This temporary
        # anchor is removed as soon as real media becomes visible.
        self.placeholder = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=1000.0
        )
        self.vis.add_geometry(self.placeholder, reset_bounding_box=True)
        if self.initial_camera:
            params = resize_camera_intrinsic(
                camera_from_json(self.initial_camera), self.width, self.height
            )
            self.last_valid_camera = camera_to_json(params)
            self.vis.get_view_control().convert_from_pinhole_camera_parameters(
                params, allow_arbitrary=True
            )
        self.vis.poll_events()
        self.vis.update_renderer()
        self.configured = True
        self.next_frame_at = time.monotonic()
        emit({"type": "ready", "camera": self.current_camera()})

    # -------------------- keyboard camera --------------------
    def register_camera_keys(self) -> None:
        assert self.vis is not None

        def track(key: int):
            def callback(vis, action: int, mods: int) -> bool:
                if action == GLFW_RELEASE:
                    self.held_keys.pop(key, None)
                else:  # press or auto-repeat
                    self.held_keys[key] = mods
                return False  # no geometry changed

            return callback

        for key in CAMERA_KEYS:
            self.vis.register_key_action_callback(key, track(key))

        def on_reset(vis, action: int, mods: int) -> bool:
            if action == GLFW_PRESS:
                self.reset_camera_requested = True
            return False

        def on_save(vis, action: int, mods: int) -> bool:
            if action == GLFW_PRESS:
                self.save_camera_requested = True
            return False

        self.vis.register_key_action_callback(KEY_SPACE, on_reset)
        self.vis.register_key_action_callback(ord("V"), on_save)

    def scene_bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Union bounding box of every decoded object, or None if nothing yet."""
        key = frozenset(self.active)
        if self.scene_bounds_cache is not None and key == self.scene_bounds_key:
            return self.scene_bounds_cache
        lows, highs = [], []
        for clip in self.active.values():
            if not clip.frames:
                continue
            box = clip.frames[0].get_axis_aligned_bounding_box()
            lows.append(np.asarray(box.get_min_bound()))
            highs.append(np.asarray(box.get_max_bound()))
        if not lows:
            return None
        bounds = (np.min(lows, axis=0), np.max(highs, axis=0))
        self.scene_bounds_cache = bounds
        self.scene_bounds_key = key
        return bounds

    def scene_diagonal(self) -> float:
        """Diagonal of the displayed content, so key steps scale with the scene."""
        bounds = self.scene_bounds()
        if bounds is None:
            return 1000.0  # matches the startup placeholder's size
        diagonal = float(np.linalg.norm(bounds[1] - bounds[0]))
        return diagonal if diagonal > 0.0 else 1000.0

    def camera_eye(self) -> np.ndarray | None:
        """World-space camera position, from the live extrinsic."""
        if self.vis is None:
            return None
        try:
            extrinsic = np.asarray(
                self.vis.get_view_control()
                .convert_to_pinhole_camera_parameters()
                .extrinsic
            )
        except Exception:
            return None
        if extrinsic.shape != (4, 4) or not np.isfinite(extrinsic).all():
            return None
        return -extrinsic[:3, :3].T @ extrinsic[:3, 3]

    def update_clip_planes(self) -> None:
        """Keep the whole scene inside the view frustum.

        Open3D derives z_near/z_far from the *visualizer's* bounding box, and
        every mesh here is added with reset_bounding_box=False so the camera
        does not jump when geometry is swapped each frame. That left the box at
        whatever the startup placeholder set - 1000 across - while the real
        scene spans ~13000 units. Open3D's z_far is `distance + 3 * max_extent`
        with `distance` itself derived from that same box, so the far plane
        capped out around 6500: the distant objects were never drawn at all and
        the white background showed through instead.

        Pinning the planes to the real bounds and the live camera position
        removes the limit without touching the camera, and keeps the near/far
        ratio small enough that depth precision stays good.
        """
        if self.vis is None:
            return
        bounds = self.scene_bounds()
        if bounds is None:
            return
        eye = self.camera_eye()
        if eye is None:
            return
        low, high = bounds
        corners = np.stack(np.meshgrid(
            (low[0], high[0]), (low[1], high[1]), (low[2], high[2])
        ), axis=-1).reshape(-1, 3)
        distances = np.linalg.norm(corners - eye, axis=1)
        diagonal = float(np.linalg.norm(high - low)) or 1000.0
        # Pad by a diagonal so an object's own motion, and objects that decode
        # later, cannot fall outside the frustum before the next recomputation.
        z_far = float(distances.max()) + diagonal
        z_near = max(diagonal * 1e-3, float(distances.min()) - diagonal)
        control = self.vis.get_view_control()
        control.set_constant_z_near(z_near)
        control.set_constant_z_far(z_far)

    def apply_camera_input(self, now: float) -> None:
        """Advance the camera by whatever keys are currently held."""
        if self.vis is None or not self.keyboard_camera:
            return
        # Clamp: a long decode stall must not fling the camera across the scene.
        dt = min(0.1, max(0.0, now - self.last_input_at))
        self.last_input_at = now

        if self.save_camera_requested:
            self.save_camera_requested = False
            self.save_current_viewpoint()

        if self.reset_camera_requested:
            self.reset_camera_requested = False
            self.held_keys.clear()
            if self.initial_camera:
                params = resize_camera_intrinsic(
                    camera_from_json(self.initial_camera), self.width, self.height
                )
                self.vis.get_view_control().convert_from_pinhole_camera_parameters(
                    params, allow_arbitrary=True
                )
                emit({"type": "log", "level": "info", "message": "camera reset to startup pose"})
            return

        if not self.held_keys or dt <= 0.0:
            return

        forward = right = up = 0.0
        yaw = pitch = 0.0
        for key, mods in self.held_keys.items():
            kind, delta = CAMERA_KEYS[key]
            if mods & GLFW_MOD_SHIFT:
                gain = 4.0
            elif mods & GLFW_MOD_CONTROL:
                gain = 0.25
            else:
                gain = 1.0
            if kind == "move":
                forward += delta[0] * gain
                right += delta[1] * gain
                up += delta[2] * gain
            else:
                yaw += delta[0] * gain
                pitch += delta[1] * gain

        control = self.vis.get_view_control()
        if forward or right or up:
            step = self.scene_diagonal() * self.camera_move_rate * dt
            control.camera_local_translate(forward * step, right * step, up * step)
        if yaw or pitch:
            turn = self.camera_turn_rate * dt
            control.rotate(yaw * turn, pitch * turn)

    def save_current_viewpoint(self) -> None:
        """Dump the live pose as a viewpoint JSON (the format viewpoints/ uses)."""
        camera = self.current_camera()
        if not camera:
            return
        try:
            self.viewpoint_save_dir.mkdir(parents=True, exist_ok=True)
            path = self.viewpoint_save_dir / f"view_{self.saved_camera_count:02d}.json"
            while path.exists():
                self.saved_camera_count += 1
                path = self.viewpoint_save_dir / f"view_{self.saved_camera_count:02d}.json"
            path.write_text(json.dumps(camera, indent=2))
            self.saved_camera_count += 1
            emit({"type": "log", "level": "info", "message": f"saved viewpoint {path}"})
        except OSError as exc:
            emit({"type": "log", "level": "warn", "message": f"could not save viewpoint: {exc}"})

    def current_camera(self) -> dict[str, Any] | None:
        if self.vis is None:
            return self.initial_camera
        try:
            params = self.vis.get_view_control().convert_to_pinhole_camera_parameters()
            camera = camera_to_json(params)
            self.last_valid_camera = camera
            return camera
        except Exception:
            return self.last_valid_camera or self.initial_camera

    def prepare_clip(self, msg: dict[str, Any]) -> PreparedClip:
        started = time.monotonic()
        object_name = str(msg["objectName"])
        rep_id = str(msg["repId"])
        segment_id = int(msg["segmentId"])

        # A representation is identical in every logical segment (the media is
        # a fixed frame_count loop published once per rep), so a clip decoded
        # for any earlier segment - or an earlier run - is reusable verbatim.
        cached = self.decode_cache.load(object_name, rep_id, self.frame_count)
        if cached is not None:
            return PreparedClip(
                segment_id=segment_id,
                object_name=object_name,
                rep_id=rep_id,
                frames=cached,
                decode_ms=(time.monotonic() - started) * 1000.0,
                disk_cache_hit=True,
            )

        # geometryFiles is index-aligned to the segment's frames, with null for
        # any frame whose download failed (client.js keeps the slot so frame
        # ordering cannot shift silently).
        raw_geometry = list(msg.get("geometryFiles", []))
        if len(raw_geometry) != self.frame_count:
            raise RuntimeError(
                f"{object_name}: expected {self.frame_count} geometry frames, "
                f"received {len(raw_geometry)}"
            )
        drc_files: list[Path | None] = [Path(p) if p else None for p in raw_geometry]
        if not any(item is not None for item in drc_files):
            raise RuntimeError(f"{object_name}: no geometry frames downloaded")

        output_dir = Path(msg["decodeDir"])
        output_dir.mkdir(parents=True, exist_ok=True)

        raw_texture_files = msg.get("textureFiles")
        if not isinstance(raw_texture_files, list):
            raw_texture_files = [msg.get("textureFile")] if msg.get("textureFile") else []
        texture_inputs = [Path(item) for item in raw_texture_files if item]

        obj_files: list[Path | None] = [
            (output_dir / f"geometry_{index:04d}.obj") if drc is not None else None
            for index, drc in enumerate(drc_files)
        ]

        texture_files: list[Path | None] = [None] * self.frame_count
        texture_process: subprocess.Popen | None = None
        if texture_inputs:
            texture_pattern = output_dir / "texture_%04d.png"
            if len(texture_inputs) == 1:
                texture_input_args = ["-i", str(texture_inputs[0])]
            else:
                concat_list = output_dir / "texture_inputs.txt"
                concat_list.write_text("".join(ffconcat_entry(item) for item in texture_inputs))
                texture_input_args = [
                    "-f", "concat", "-safe", "0", "-i", str(concat_list)
                ]
            texture_process = subprocess.Popen(
                [
                    self.ffmpeg,
                    "-loglevel",
                    "error",
                    "-y",
                    *texture_input_args,
                    "-start_number",
                    "0",
                    "-frames:v",
                    str(self.frame_count),
                    str(texture_pattern),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            texture_files = [
                output_dir / f"texture_{index:04d}.png"
                for index in range(self.frame_count)
            ]

        def decode_geometry(item: tuple[Path, Path]) -> None:
            drc_file, out_obj = item
            subprocess.run(
                [self.draco_decoder, "-i", str(drc_file), "-o", str(out_obj)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

        frame_workers = max(
            1, int(os.environ.get("VS4D_DRACO_FRAME_WORKERS", "4"))
        )
        with ThreadPoolExecutor(max_workers=frame_workers) as pool:
            list(pool.map(decode_geometry, [
                (drc, obj) for drc, obj in zip(drc_files, obj_files)
                if drc is not None and obj is not None
            ]))

        if texture_process is not None:
            _, texture_stderr = texture_process.communicate()
            if texture_process.returncode != 0:
                raise subprocess.CalledProcessError(
                    texture_process.returncode,
                    texture_process.args,
                    stderr=texture_stderr,
                )

        # Hold the frame grid: a frame whose geometry never arrived repeats its
        # nearest decoded neighbour rather than shifting every later frame.
        filled_obj_files, filled_texture_files = self._fill_frame_gaps(
            obj_files, texture_files
        )

        frames = self.decode_cache.build(
            object_name, rep_id, filled_obj_files, filled_texture_files
        )

        return PreparedClip(
            segment_id=segment_id,
            object_name=object_name,
            rep_id=rep_id,
            frames=frames,
            decode_ms=(time.monotonic() - started) * 1000.0,
            disk_cache_hit=False,
        )

    @staticmethod
    def _fill_frame_gaps(
        obj_files: list[Path | None], texture_files: list[Path | None]
    ) -> tuple[list[Path], list[Path | None]]:
        present = [index for index, item in enumerate(obj_files) if item is not None]
        if not present:
            raise RuntimeError("no decoded geometry frames to assemble")
        filled_obj: list[Path] = []
        filled_tex: list[Path | None] = []
        last = present[0]
        for index, item in enumerate(obj_files):
            if item is not None:
                last = index
            source = obj_files[last]
            assert source is not None
            filled_obj.append(source)
            filled_tex.append(texture_files[last] if last < len(texture_files) else None)
        return filled_obj, filled_tex

    def stage_segment(self, msg: dict[str, Any]) -> None:
        segment_id = int(msg["segmentId"])
        items = [
            (name, item)
            for name, item in (msg.get("objects") or {}).items()
            if item.get("state") == "download"
        ]
        # Starvation first. The old code submitted in the selection's priority
        # order, so with a saturated pool the same low-weight objects were
        # always last in the queue and were superseded every segment - in a
        # reference run two objects were selected 15 times and decoded zero
        # times. Objects with nothing on screen now jump the queue, then the
        # least-recently-satisfied.
        items.sort(key=lambda entry: (
            entry[0] in self.active,
            self.last_ready_at.get(entry[0], 0.0),
        ))
        for object_name, item in items:
            rep_id = str(item["repId"])
            self.desired_by_object[object_name] = (segment_id, rep_id)
            work = {
                **item,
                "segmentId": segment_id,
                "objectName": object_name,
            }
            cache_key = (object_name, rep_id)
            cached = self.clip_cache.get(cache_key)
            if cached is not None:
                self.clip_cache.move_to_end(cache_key)
                clip = PreparedClip(
                    segment_id=segment_id,
                    object_name=object_name,
                    rep_id=cached.rep_id,
                    frames=cached.frames,
                    decode_ms=0.0,
                    disk_cache_hit=cached.disk_cache_hit,
                )
                self.active[object_name] = clip
                self.last_displayed_index.setdefault(object_name, 0)
                self.last_ready_at[object_name] = time.monotonic()
                # This rep is already on screen; drop any queued decode of a
                # stale one so it cannot land later and regress the picture.
                self._cancel_queued(object_name)
                emit(
                    {
                        "type": "object_ready",
                        "segmentId": segment_id,
                        "objectName": object_name,
                        "repId": clip.rep_id,
                        "decodeMs": 0.0,
                        "cacheHit": True,
                    }
                )
                continue
            pending = self.pending_by_object.get(object_name) or []
            alias = next(
                (
                    entry for entry in pending
                    if str(entry[0].get("repId")) == rep_id and not entry[1].done()
                ),
                None,
            )
            if alias is not None:
                self.aliases_by_future.setdefault(alias[1], []).append(segment_id)
                continue
            # Cancelling a queued decode discards no work (it never started);
            # one that is already running is left to finish, because its result
            # lands in the persistent cache and will be reused.
            self._cancel_queued(object_name)
            future = self.executor.submit(self.prepare_clip, work)
            self.pending_by_object.setdefault(object_name, []).append((work, future))
            self.aliases_by_future[future] = []
            future.add_done_callback(
                lambda done, work=work: self.completed.put((work, done))
            )

    def _cancel_queued(self, object_name: str) -> None:
        """Drop not-yet-started decodes for an object, reporting them as superseded."""
        remaining: list[tuple[dict[str, Any], Future]] = []
        for work, future in self.pending_by_object.get(object_name, []):
            if future.done():
                continue  # drain_completed owns it
            if future.cancel():
                superseded = [
                    work["segmentId"],
                    *self.aliases_by_future.pop(future, []),
                ]
                for segment in superseded:
                    emit(
                        {
                            "type": "object_error",
                            "segmentId": segment,
                            "objectName": object_name,
                            "repId": work.get("repId"),
                            "message": "decode superseded by a newer segment",
                            "superseded": True,
                        }
                    )
            else:
                remaining.append((work, future))
        if remaining:
            self.pending_by_object[object_name] = remaining
        else:
            self.pending_by_object.pop(object_name, None)

    def _forget_pending(self, object_name: str, future: Future) -> None:
        remaining = [
            entry for entry in self.pending_by_object.get(object_name, [])
            if entry[1] is not future
        ]
        if remaining:
            self.pending_by_object[object_name] = remaining
        else:
            self.pending_by_object.pop(object_name, None)

    def _should_activate(
        self,
        previous: PreparedClip | None,
        candidate: PreparedClip,
        desired: tuple[int, str] | None,
    ) -> bool:
        if previous is None:
            return True
        if candidate.segment_id != previous.segment_id:
            return candidate.segment_id > previous.segment_id
        # Same segment from two different representations: only the one the
        # latest stage_segment asked for may take the screen, otherwise a slow
        # decode of a superseded rep regresses the displayed quality.
        return bool(desired is not None and candidate.rep_id == desired[1])

    def drain_completed(self) -> None:
        while True:
            try:
                work, future = self.completed.get_nowait()
            except queue.Empty:
                return
            self._forget_pending(work["objectName"], future)
            try:
                clip = future.result()
            except Exception as exc:
                # Cancelled work already emitted a precise superseded event.
                if future.cancelled():
                    self.aliases_by_future.pop(future, None)
                    continue
                failed_segments = [
                    work["segmentId"],
                    *self.aliases_by_future.pop(future, []),
                ]
                for failed_segment in failed_segments:
                    emit(
                        {
                            "type": "object_error",
                            "segmentId": failed_segment,
                            "objectName": work["objectName"],
                            "repId": work.get("repId"),
                            "message": str(exc),
                        }
                    )
                continue
            ready_segments = [
                clip.segment_id,
                *self.aliases_by_future.pop(future, []),
            ]
            active_clip = PreparedClip(
                segment_id=max(ready_segments),
                object_name=clip.object_name,
                rep_id=clip.rep_id,
                frames=clip.frames,
                decode_ms=clip.decode_ms,
                disk_cache_hit=clip.disk_cache_hit,
            )
            previous = self.active.get(clip.object_name)
            desired = self.desired_by_object.get(clip.object_name)
            if self._should_activate(previous, active_clip, desired):
                self.active[clip.object_name] = active_clip
                self.last_displayed_index.setdefault(clip.object_name, 0)
            self.last_ready_at[clip.object_name] = time.monotonic()
            cache_key = (clip.object_name, clip.rep_id)
            self.clip_cache[cache_key] = clip
            self.clip_cache.move_to_end(cache_key)
            object_keys = [
                key for key in self.clip_cache if key[0] == clip.object_name
            ]
            while len(object_keys) > self.clip_cache_per_object:
                self.clip_cache.pop(object_keys.pop(0), None)
            for index, ready_segment in enumerate(ready_segments):
                emit(
                    {
                        "type": "object_ready",
                        "segmentId": ready_segment,
                        "objectName": clip.object_name,
                        "repId": clip.rep_id,
                        "decodeMs": clip.decode_ms if index == 0 else 0.0,
                        "decodeShared": index > 0,
                        "diskCacheHit": clip.disk_cache_hit,
                    }
                )

    def apply_playback_state(self, msg: dict[str, Any]) -> None:
        self.logical_segment = int(msg.get("segmentId", self.logical_segment))
        for object_name, info in (msg.get("objects") or {}).items():
            state = str(info.get("state", "MISSING")).upper()
            self.policy[object_name] = state

    def update_scene(self) -> dict[str, dict[str, Any]]:
        assert self.vis is not None
        presented: dict[str, dict[str, Any]] = {}
        names = set(self.policy) | set(self.active) | set(self.scene_geometries)
        for object_name in names:
            state = self.policy.get(object_name, "MISSING")
            clip = self.active.get(object_name)
            displayed_index: int | None = None
            presented_state = "missing"
            freeze_reason: str | None = None

            if clip is not None:
                if state == "OK":
                    displayed_index = self.source_frame % len(clip.frames)
                    self.last_displayed_index[object_name] = displayed_index
                    presented_state = "ok"
                else:
                    # Any non-OK state holds the last frame shown instead of
                    # deleting the object. FROZEN is the ABR's deliberate
                    # bandwidth-deficit freeze; MISSING is starvation, which
                    # used to make a fully decoded object vanish from the
                    # scene. Holding the last frame is both the realistic
                    # playback behaviour and what the server-side model does
                    # (resolve_object_states in vstream/evaluation/QoE.py falls
                    # back to the last buffered representation and can never
                    # report missing once an object has arrived once).
                    displayed_index = min(
                        self.last_displayed_index.get(object_name, 0),
                        len(clip.frames) - 1,
                    )
                    presented_state = "frozen"
                    freeze_reason = "policy" if state == "FROZEN" else "starved"

            mesh = (
                clip.frames[displayed_index]
                if clip is not None and displayed_index is not None
                else None
            )
            # Re-upload to the GPU only when the displayed mesh actually
            # changes. A frozen object shows the same instance every frame, and
            # the unconditional remove/add used to re-upload every mesh and
            # texture of the scene at the frame rate.
            current = self.scene_geometries.get(object_name)
            if mesh is not current:
                if current is not None:
                    self.vis.remove_geometry(current, reset_bounding_box=False)
                    self.scene_geometries.pop(object_name, None)
                if mesh is not None:
                    if self.placeholder is not None:
                        self.vis.remove_geometry(
                            self.placeholder, reset_bounding_box=False
                        )
                        self.placeholder = None
                    self.vis.add_geometry(mesh, reset_bounding_box=False)
                    self.scene_geometries[object_name] = mesh

            if mesh is not None and clip is not None:
                presented[object_name] = {
                    "state": presented_state,
                    "repId": clip.rep_id,
                    "mediaSegmentId": clip.segment_id,
                    "sourceFrame": displayed_index,
                }
                if freeze_reason is not None:
                    presented[object_name]["freezeReason"] = freeze_reason
            else:
                # Only reachable before an object's first successful decode.
                presented[object_name] = {
                    "state": "missing",
                    "repId": None,
                    "mediaSegmentId": None,
                    "sourceFrame": None,
                }
        return presented

    def present_frame(self, now: float, dropped_before: int = 0) -> None:
        assert self.vis is not None
        if dropped_before > 0:
            self.source_frame = (self.source_frame + dropped_before) % self.frame_count
        presented = self.update_scene()
        # Before update_renderer: the frustum has to cover whatever
        # update_scene just put on screen, and the camera may have moved.
        self.update_clip_planes()
        self.vis.update_renderer()
        camera = self.current_camera()
        emit(
            {
                "type": "frame",
                "sequence": self.frame_sequence,
                "timestampMs": int(time.time() * 1000),
                "monotonicMs": int(now * 1000),
                "logicalSegmentId": self.logical_segment,
                "sourceFrame": self.source_frame,
                "droppedFramesBefore": dropped_before,
                "camera": camera,
                "objects": presented,
            }
        )
        self.frame_sequence += 1
        self.source_frame = (self.source_frame + 1) % self.frame_count

    def handle_commands(self) -> None:
        while True:
            try:
                msg = self.commands.get_nowait()
            except queue.Empty:
                return
            kind = msg.get("type")
            if kind == "configure":
                self.configure(msg)
            elif kind == "stage_segment":
                self.stage_segment(msg)
            elif kind == "playback_state":
                self.apply_playback_state(msg)
            elif kind == "shutdown":
                self.running = False
            else:
                emit({"type": "error", "message": f"unknown command type: {kind}"})

    def run(self) -> None:
        threading.Thread(target=self.stdin_reader, daemon=True).start()
        try:
            while self.running:
                self.handle_commands()
                self.drain_completed()
                if not self.configured:
                    time.sleep(0.005)
                    continue
                assert self.vis is not None
                # Key callbacks fire inside poll_events; they only record which
                # keys are down, so the camera is advanced here, once per
                # iteration with the real elapsed time. Doing it per iteration
                # rather than per presented frame keeps input responsive even
                # when frames are being dropped.
                if not self.vis.poll_events():
                    emit({"type": "closed", "reason": "window-closed"})
                    break
                now = time.monotonic()
                self.apply_camera_input(now)
                if now >= self.next_frame_at:
                    interval = 1.0 / float(self.fps)
                    dropped = max(0, int((now - self.next_frame_at) / interval))
                    if self.policy:
                        self.present_frame(now, dropped_before=dropped)
                    else:
                        emit({"type": "camera", "camera": self.current_camera()})
                    self.next_frame_at += (dropped + 1) * interval
                else:
                    time.sleep(min(0.003, self.next_frame_at - now))
        except Exception as exc:
            emit({"type": "error", "message": str(exc)})
            raise
        finally:
            self.executor.shutdown(wait=False, cancel_futures=True)
            if self.vis is not None:
                self.vis.destroy_window()
            emit({"type": "closed", "reason": "shutdown"})


if __name__ == "__main__":
    InteractiveRenderer().run()
