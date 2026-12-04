from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import cv2
import numpy as np

from baselines.DeltaStream.orbitstream.manifest import CameraCalibration


DEFAULT_DATASET_ROOT = Path("datasets/ORBIT_datasets_rgbd")

# Use the 220 exact legal limited-range luma values as base-220 digits. Encoding
# ordinary bytes through limited-range luma first loses one high byte code to
# rounding, which is tens of millimetres after depth scaling and visibly pulls
# the four camera clouds apart. Base-220 preserves a 15-bit payload exactly in
# lossless HEVC while retaining a large forbidden interval above background.
DEPTH_LUMA_MIN = 16
DEPTH_LUMA_RADIX = 220
DEPTH_VALID_RANGE = (1 << 15) - 1
DEPTH_VALID_OFFSET = DEPTH_LUMA_RADIX ** 2 - DEPTH_VALID_RANGE - 1


def resize_camera(camera: CameraCalibration, width: int, height: int) -> CameraCalibration:
    sx, sy = width / camera.width, height / camera.height
    return replace(
        camera,
        width=width,
        height=height,
        fx=camera.fx * sx,
        fy=camera.fy * sy,
        cx=(camera.cx + 0.5) * sx - 0.5,
        cy=(camera.cy + 0.5) * sy - 0.5,
    )


def tile_shape(view_count: int) -> tuple[int, int]:
    if view_count <= 0:
        raise ValueError("at least one RGB-D view is required")
    columns = int(math.ceil(math.sqrt(view_count)))
    rows = int(math.ceil(view_count / columns))
    return rows, columns


def compose_views(views: Sequence[np.ndarray]) -> np.ndarray:
    """Place camera images at stable row-major positions in one video frame."""
    if not views:
        raise ValueError("at least one view is required")
    first = np.asarray(views[0])
    if first.ndim not in (2, 3):
        raise ValueError("views must be HxW or HxWxC arrays")
    if any(np.asarray(value).shape != first.shape for value in views):
        raise ValueError("all views must have identical dimensions")
    rows, columns = tile_shape(len(views))
    output_shape = (rows * first.shape[0], columns * first.shape[1], *first.shape[2:])
    output = np.zeros(output_shape, dtype=first.dtype)
    for index, view in enumerate(views):
        row, column = divmod(index, columns)
        y, x = row * first.shape[0], column * first.shape[1]
        output[y : y + first.shape[0], x : x + first.shape[1]] = view
    return output


def split_views(
    tiled: np.ndarray, view_count: int, view_height: int, view_width: int
) -> tuple[np.ndarray, ...]:
    rows, columns = tile_shape(view_count)
    expected = (rows * view_height, columns * view_width)
    if tuple(tiled.shape[:2]) != expected:
        raise ValueError(f"tiled dimensions {tiled.shape[:2]} differ from {expected}")
    return tuple(
        tiled[
            (index // columns) * view_height : (index // columns + 1) * view_height,
            (index % columns) * view_width : (index % columns + 1) * view_width,
        ].copy()
        for index in range(view_count)
    )


def scale_depth(depth_mm: np.ndarray, max_depth_mm: int = 6000) -> np.ndarray:
    """Expand millimetre depth over uint16 before 15-bit transport packing."""
    if max_depth_mm <= 0:
        raise ValueError("max_depth_mm must be positive")
    depth = np.asarray(depth_mm)
    if depth.ndim != 2:
        raise ValueError("depth must be a single-channel image")
    clipped = np.minimum(depth.astype(np.float64), float(max_depth_mm))
    scaled = np.rint(clipped * (65535.0 / max_depth_mm)).astype(np.uint16)
    scaled[depth == 0] = 0
    return scaled


def unscale_depth(scaled: np.ndarray, max_depth_mm: int = 6000) -> np.ndarray:
    value = np.asarray(scaled)
    if value.ndim != 2:
        raise ValueError("scaled depth must be a single-channel image")
    result = np.rint(value.astype(np.float64) * (max_depth_mm / 65535.0))
    return np.where(value != 0, np.clip(result, 1, max_depth_mm), 0).astype(np.uint16)


def pack_depth_bytes(scaled: np.ndarray) -> np.ndarray:
    """Pack uint16 depth into a Quest-decodable 8-bit luma image.

    Two base-220 digits occupy the left and right image halves. Valid samples
    sit above a 15632-code forbidden interval while culled background remains
    code zero. Every digit maps directly to one legal video-range luma value,
    avoiding the irreversible byte-to-video-range rounding that offsets depth.
    """
    value = np.asarray(scaled)
    if value.dtype != np.uint16 or value.ndim != 2:
        raise ValueError("scaled depth must be a uint16 image")
    code = np.zeros(value.shape, dtype=np.uint16)
    valid = value != 0
    payload = np.rint(
        value[valid].astype(np.float64) * (DEPTH_VALID_RANGE / 65535.0)
    ).astype(np.uint16)
    code[valid] = DEPTH_VALID_OFFSET + np.maximum(payload, 1)
    high = (code // DEPTH_LUMA_RADIX).astype(np.uint8) + DEPTH_LUMA_MIN
    low = (code % DEPTH_LUMA_RADIX).astype(np.uint8) + DEPTH_LUMA_MIN
    return np.concatenate((high, low), axis=1)


def quantize_packed_depth(packed: np.ndarray, step: int) -> np.ndarray:
    """Round valid base-220 codes before entropy coding, preserving the validity mask."""
    if step == 1:
        return packed
    if not 1 < step <= DEPTH_LUMA_RADIX:
        raise ValueError("depth quantization step outside the luma radix")
    high, low = np.hsplit(packed, 2)
    codes = (high.astype(np.int32) - DEPTH_LUMA_MIN) * DEPTH_LUMA_RADIX
    codes += low.astype(np.int32) - DEPTH_LUMA_MIN
    rounded = ((codes + step // 2) // step) * step
    rounded = np.where(codes > DEPTH_VALID_OFFSET,
                       np.clip(rounded, DEPTH_VALID_OFFSET + 1, DEPTH_LUMA_RADIX**2 - 1), 0)
    digits = np.concatenate((rounded // DEPTH_LUMA_RADIX, rounded % DEPTH_LUMA_RADIX), axis=1)
    return (digits + DEPTH_LUMA_MIN).astype(np.uint8)


def unpack_depth_bytes(packed: np.ndarray) -> np.ndarray:
    value = np.asarray(packed)
    if value.dtype != np.uint8 or value.ndim != 2 or value.shape[1] % 2:
        raise ValueError("packed depth must be an even-width uint8 image")
    half = value.shape[1] // 2
    high = np.clip(
        value[:, :half].astype(np.int32) - DEPTH_LUMA_MIN,
        0, DEPTH_LUMA_RADIX - 1,
    )
    low = np.clip(
        value[:, half:].astype(np.int32) - DEPTH_LUMA_MIN,
        0, DEPTH_LUMA_RADIX - 1,
    )
    code = high * DEPTH_LUMA_RADIX + low
    result = np.zeros(code.shape, dtype=np.uint16)
    valid = code > DEPTH_VALID_OFFSET
    result[valid] = np.clip(np.rint(
        (code[valid].astype(np.float64) - DEPTH_VALID_OFFSET)
        * (65535.0 / DEPTH_VALID_RANGE)
    ), 1, 65535).astype(np.uint16)
    return result


@dataclass(frozen=True)
class ViewerFrustum:
    position: tuple[float, float, float]
    forward: tuple[float, float, float]
    up: tuple[float, float, float] = (0.0, 1.0, 0.0)
    vertical_fov_degrees: float = 90.0
    aspect: float = 1.0
    near: float = 0.01
    far: float = 100.0
    # LiVo's NORMAL_CULLING mode tests the exact headset frustum. Its source
    # also contains a separate prediction/expansion experiment; callers can
    # reproduce an expanded mask explicitly through a trace when desired.
    guard_band_metres: float = 0.0

    def __post_init__(self) -> None:
        forward = np.asarray(self.forward, dtype=np.float64)
        up = np.asarray(self.up, dtype=np.float64)
        if not np.isfinite((*self.position, *forward, *up, self.vertical_fov_degrees,
                            self.aspect, self.near, self.far, self.guard_band_metres)).all():
            raise ValueError("frustum parameters must be finite")
        if np.linalg.norm(forward) <= 1e-9 or np.linalg.norm(up) <= 1e-9:
            raise ValueError("frustum directions must be non-zero")
        if np.linalg.norm(np.cross(forward, up)) <= 1e-9:
            raise ValueError("frustum forward and up directions cannot be parallel")
        if not 0.0 < self.vertical_fov_degrees < 180.0 or self.aspect <= 0:
            raise ValueError("invalid frustum field of view or aspect")
        if self.near < 0 or self.far <= self.near or self.guard_band_metres < 0:
            raise ValueError("invalid frustum clipping range or guard band")

    def visible_placements(self, objects):
        """Keep every placement whose world-space bounds intersect or touch the view."""
        forward = np.asarray(self.forward, dtype=float)
        forward = forward / np.linalg.norm(forward)
        right = np.cross(forward, self.up)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        tan_y = math.tan(math.radians(self.vertical_fov_degrees) / 2)
        tan_x = tan_y * self.aspect
        normals = np.array([forward, -forward, forward * tan_x + right, forward * tan_x - right,
                            forward * tan_y + up, forward * tan_y - up])
        guard = self.guard_band_metres
        offsets = np.array([-max(0., self.near - guard), self.far + guard, guard, guard, guard, guard])
        visible = []
        for obj in objects:
            # For each inward-facing plane, test the corner furthest inside.
            # Reject only if the entire box lies on the outside of one plane.
            corners = np.where(normals >= 0, obj.bounds_max, obj.bounds_min)
            distances = ((corners - self.position) * normals).sum(axis=1) + offsets
            if np.all(distances >= -1e-8):
                visible.append(obj)
        return tuple(visible)


def cull_rgbd(
    rgb: np.ndarray,
    depth_mm: np.ndarray,
    camera: CameraCalibration,
    frustum: ViewerFrustum,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Zero RGB-D pixels outside a world-space viewer frustum.

    This is the vectorized equivalent of LiVo's per-pixel RGB-D culling: depth
    is unprojected only for the membership test and no point cloud is retained.
    """
    color = np.asarray(rgb, dtype=np.uint8)
    depth = np.asarray(depth_mm)
    if color.shape != (camera.height, camera.width, 3):
        raise ValueError("RGB image does not match camera calibration")
    if depth.shape != (camera.height, camera.width):
        raise ValueError("depth image does not match camera calibration")

    rows, columns = np.nonzero(depth)
    keep_image = np.zeros(depth.shape, dtype=bool)
    if rows.size:
        # These are millions of vectors multiplied by tiny 3x3/4x4 matrices.
        # np.matmul dispatches them to a BLAS pool (48 threads on the target
        # server), which is actively harmful when objects are prepared in
        # parallel. Explicit float32 expressions stay SIMD-vectorized without
        # starting a nested thread pool and halve the temporary footprint.
        z = depth[rows, columns].astype(np.float32) * np.float32(0.001)
        local_x = (columns.astype(np.float32) - np.float32(camera.cx)) * z \
                  / np.float32(camera.fx)
        local_y = (rows.astype(np.float32) - np.float32(camera.cy)) * z \
                  / np.float32(camera.fy)
        matrix = np.asarray(camera.camera_to_world, dtype=np.float32)
        world_x = (matrix[0, 0] * local_x + matrix[0, 1] * local_y
                   + matrix[0, 2] * z + matrix[0, 3])
        world_y = (matrix[1, 0] * local_x + matrix[1, 1] * local_y
                   + matrix[1, 2] * z + matrix[1, 3])
        world_z = (matrix[2, 0] * local_x + matrix[2, 1] * local_y
                   + matrix[2, 2] * z + matrix[2, 3])
        position = np.asarray(frustum.position, dtype=np.float32)
        relative_x = world_x - position[0]
        relative_y = world_y - position[1]
        relative_z = world_z - position[2]

        forward = np.asarray(frustum.forward, dtype=np.float32)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, np.asarray(frustum.up, dtype=np.float32))
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        up /= np.linalg.norm(up)
        longitudinal = (relative_x * forward[0] + relative_y * forward[1]
                        + relative_z * forward[2])
        horizontal = (relative_x * right[0] + relative_y * right[1]
                      + relative_z * right[2])
        vertical = (relative_x * up[0] + relative_y * up[1]
                    + relative_z * up[2])
        tan_y = math.tan(math.radians(frustum.vertical_fov_degrees) * 0.5)
        tan_x = tan_y * frustum.aspect
        guard = frustum.guard_band_metres
        keep = (
            (longitudinal >= max(0.0, frustum.near - guard))
            & (longitudinal <= frustum.far + guard)
            & (np.abs(horizontal) <= longitudinal * tan_x + guard)
            & (np.abs(vertical) <= longitudinal * tan_y + guard)
        )
        keep_image[rows[keep], columns[keep]] = True

    culled_rgb = color.copy()
    culled_depth = depth.copy()
    culled_rgb[~keep_image] = 0
    culled_depth[~keep_image] = 0
    return culled_rgb, culled_depth, int(np.count_nonzero(keep_image))


@dataclass
class DepthSplitController:
    """LiVo's bounded additive depth/color bandwidth split controller."""

    split: float = 0.875
    step: float = 0.005
    tolerance: float = 1.0
    minimum: float = 0.5
    maximum: float = 0.9

    def __post_init__(self) -> None:
        if not self.minimum <= self.split <= self.maximum:
            raise ValueError("initial split is outside controller bounds")
        if self.step <= 0 or self.tolerance < 0 or self.minimum >= self.maximum:
            raise ValueError("invalid split controller parameters")

    def update(self, color_rmse: float, depth_rmse: float) -> float:
        difference = float(depth_rmse) - float(color_rmse)
        if abs(difference) > self.tolerance:
            direction = 1.0 if difference > 0 else -1.0
            self.split = min(self.maximum, max(self.minimum, self.split + direction * self.step))
        return self.split


def read_rgb(path: Path) -> np.ndarray:
    value = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if value is None:
        raise FileNotFoundError(f"could not read RGB image: {path}")
    return cv2.cvtColor(value, cv2.COLOR_BGR2RGB)


def read_depth(path: Path) -> np.ndarray:
    value = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if value is None:
        raise FileNotFoundError(f"could not read depth image: {path}")
    if value.dtype != np.uint16 or value.ndim != 2:
        raise ValueError(f"expected uint16 depth PNG: {path}")
    return value


@lru_cache(maxsize=16)
def _ffmpeg_encoder_probe(ffmpeg: str) -> tuple[str, str]:
    resolved = shutil.which(ffmpeg) if not Path(ffmpeg).is_file() else str(Path(ffmpeg))
    if not resolved:
        raise FileNotFoundError(f"FFmpeg executable not found: {ffmpeg}")
    probe = subprocess.run(
        [resolved, "-hide_banner", "-encoders"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
        text=True,
    ).stdout
    return resolved, probe


def require_ffmpeg(ffmpeg: str, encoder: str = "libx265") -> str:
    resolved, probe = _ffmpeg_encoder_probe(ffmpeg)
    if encoder not in probe:
        raise RuntimeError(f"FFmpeg must provide the {encoder} encoder")
    return resolved


def has_ffmpeg_encoder(ffmpeg: str, encoder: str) -> bool:
    try:
        _resolved, probe = _ffmpeg_encoder_probe(ffmpeg)
    except (FileNotFoundError, RuntimeError, subprocess.SubprocessError):
        return False
    return encoder in probe


def encode_hevc(
    frames: Iterable[np.ndarray],
    output: Path,
    *,
    width: int,
    height: int,
    fps: float,
    bitrate_kbps: int,
    frame_count: int,
    depth: bool,
    ffmpeg: str = "ffmpeg",
    preset: str = "veryfast",
    encoder: str = "libx265",
    gpu: int | None = None,
    cpu_threads: int = 0,
    lossless: bool = False,
) -> None:
    if bitrate_kbps <= 0 or frame_count <= 0:
        raise ValueError("bitrate and frame_count must be positive")
    if encoder not in ("libx265", "hevc_nvenc"):
        raise ValueError(f"unsupported HEVC encoder: {encoder}")
    if encoder == "hevc_nvenc" and gpu is None:
        raise ValueError("hevc_nvenc requires a GPU index")
    if lossless and encoder != "libx265":
        raise ValueError("lossless HEVC depth currently requires libx265")
    if depth and (width % 2 or height % 2):
        raise ValueError("YUV420P depth dimensions must be even")
    executable = require_ffmpeg(ffmpeg, encoder)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Feed depth as complete YUV420P rather than gray. FFmpeg's gray->YUV
    # swscale path shifts many legal-range luma codes by one even with lossless
    # x265; one high base-220 digit is tens of millimetres. Supplying neutral
    # chroma ourselves keeps the depth luma byte-for-byte unchanged.
    input_format = "yuv420p" if depth else "rgb24"
    # Quest's MediaCodec path supports 8-bit 4:2:0 HEVC. Depth is carried in
    # the luma plane of a 4:2:0 video; chroma is deliberately unused.
    output_format = "yuv420p"
    # x265 labels a one-frame keyint=1 lossless stream as Range Extensions.
    # A nominal GOP of two still emits the only frame as an IDR but keeps the
    # bitstream in the Quest-supported Main profile.
    x265_keyint = max(frame_count, 2) if lossless else frame_count
    x265 = (f"keyint={x265_keyint}:min-keyint={x265_keyint}:scenecut=0:"
            "bframes=0:repeat-headers=1:log-level=error")
    if cpu_threads > 0:
        x265 += f":pools={cpu_threads}:frame-threads=1"
    if lossless:
        x265 += ":lossless=1:range=limited"
    command = [
        executable,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        input_format,
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
    ]
    if lossless:
        # The base-220 digits are already final luma samples. Mark the raw
        # input as legal range so FFmpeg never applies a range rescale around
        # the lossless x265 encoder.
        command += ["-color_range", "tv"]
    command += ["-i", "pipe:0", "-an", "-frames:v", str(frame_count)]
    if encoder == "hevc_nvenc":
        # One single-pass, no-lookahead session per color/depth stream. The
        # server distributes these sessions over both GPUs; NVENC handles the
        # encode while FFmpeg prepares the raw RGB/YUV input and upload.
        command += [
            "-c:v", "hevc_nvenc", "-gpu", str(gpu),
            "-preset", preset, "-tune", "ull", "-profile:v", "main",
            "-rc", "cbr", "-multipass", "disabled", "-rc-lookahead", "0",
            "-spatial-aq", "0", "-temporal-aq", "0",
            "-g", str(frame_count), "-bf", "0", "-forced-idr", "1",
            "-delay", "0", "-zerolatency", "1",
        ]
    else:
        command += [
            "-c:v", "libx265", "-profile:v", "main",
            "-preset", preset, "-tune", "zerolatency",
        ]
        if cpu_threads > 0:
            command += ["-threads", str(cpu_threads)]
    command += [
        "-pix_fmt", output_format,
        "-color_range", "tv",
    ]
    if not depth:
        command += [
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
        ]
    if not lossless:
        command += [
            "-b:v", f"{bitrate_kbps}k",
            "-maxrate", f"{bitrate_kbps}k",
            "-bufsize", f"{bitrate_kbps * 2}k",
        ]
    if encoder == "libx265":
        command += ["-x265-params", x265]
    command += [
        "-tag:v",
        "hvc1",
        "-movflags",
        "+faststart",
        str(output),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    written = 0
    assert process.stdin is not None
    neutral_chroma = bytes([128]) * (width * height // 2) if depth else b""
    try:
        for frame in frames:
            value = np.asarray(frame)
            expected = (height, width) if depth else (height, width, 3)
            dtype = np.uint8
            if value.shape != expected or value.dtype != dtype:
                raise ValueError(f"encoder frame must be {expected} {dtype.__name__}")
            process.stdin.write(np.ascontiguousarray(value).tobytes())
            if depth:
                process.stdin.write(neutral_chroma)
            written += 1
    finally:
        process.stdin.close()
    return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)
    if written != frame_count:
        raise ValueError(f"encoder received {written} frames, expected {frame_count}")


def decoded_frames(
    path: Path,
    *,
    width: int,
    height: int,
    depth: bool,
    ffmpeg: str = "ffmpeg",
    frame_stride: int = 1,
    first_offset: int = 0,
) -> Iterator[np.ndarray]:
    if not 0 <= first_offset < frame_stride:
        raise ValueError("invalid decoded frame sampling interval")
    executable = require_ffmpeg(ffmpeg)
    # Preserve the encoded depth luma exactly; converting YUV420P to gray would
    # run swscale and introduce the same one-code range shift avoided at encode.
    pixel_format = "yuv420p" if depth else "rgb24"
    command = [
        executable,
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads", "1",
        "-filter_threads", "1",
        "-i",
        str(path),
    ]
    if frame_stride > 1:
        command += ["-vf", f"select=not(mod(n+{frame_stride-first_offset}\\,{frame_stride}))",
                    "-fps_mode", "passthrough"]
    command += [
        "-threads", "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        pixel_format,
        "pipe:1",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    assert process.stdout is not None
    dtype = np.uint8
    frame_bytes = (width * height * 3 // 2 if depth else width * height * 3)
    try:
        while True:
            chunks = bytearray()
            while len(chunks) < frame_bytes:
                block = process.stdout.read(frame_bytes - len(chunks))
                if not block:
                    break
                chunks.extend(block)
            if not chunks:
                break
            if len(chunks) != frame_bytes:
                raise RuntimeError(f"truncated decoded frame from {path}")
            values = np.frombuffer(chunks, dtype=dtype)
            if depth:
                yield values[:width * height].reshape(height, width).copy()
            else:
                yield values.reshape(height, width, 3).copy()
    finally:
        process.stdout.close()
        return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def sequence_rmse(originals: Iterable[np.ndarray], decoded: Iterable[np.ndarray]) -> float:
    squared_error = 0.0
    samples = 0
    original_iterator, decoded_iterator = iter(originals), iter(decoded)
    while True:
        try:
            first = next(original_iterator)
        except StopIteration:
            try:
                next(decoded_iterator)
            except StopIteration:
                break
            raise ValueError("decoder produced more frames than the source")
        try:
            second = next(decoded_iterator)
        except StopIteration as error:
            raise ValueError("decoder produced fewer frames than the source") from error
        if first.shape != second.shape:
            raise ValueError("source and decoded frame dimensions differ")
        difference = first.astype(np.float64) - second.astype(np.float64)
        squared_error += float(np.square(difference).sum())
        samples += int(difference.size)
    return math.sqrt(squared_error / samples) if samples else 0.0
