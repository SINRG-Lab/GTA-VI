from __future__ import annotations

import enum
import io
import socket
import struct
from dataclasses import dataclass, field
from typing import BinaryIO, Iterable

from .manifest import CameraCalibration, DatasetManifest


MAGIC = b"V4DS"
VERSION = 1
DEFAULT_MAX_MESSAGE_BYTES = 256 * 1024 * 1024
_PREFIX = struct.Struct(">I")
_COMMON = struct.Struct(">4sHBB")


class ProtocolError(ValueError):
    pass


class MessageType(enum.IntEnum):
    CONNECTION = 1
    FRAME = 2
    FEEDBACK = 3
    LIVO_SEGMENT = 4


class StreamMode(enum.IntEnum):
    METASTREAM = 1
    DELTASTREAM = 2
    VIVO = 3
    NAVA = 4
    LIVO = 5

    @classmethod
    def parse(cls, value: str | "StreamMode") -> "StreamMode":
        if isinstance(value, cls):
            return value
        normalized = str(value).strip().lower()
        if normalized == "metastream":
            return cls.METASTREAM
        if normalized == "deltastream":
            return cls.DELTASTREAM
        if normalized == "vivo":
            return cls.VIVO
        if normalized == "nava":
            return cls.NAVA
        if normalized == "livo":
            return cls.LIVO
        raise ValueError(f"unsupported stream mode: {value}")


class FrameType(enum.IntEnum):
    KEYFRAME = 1
    DELTA = 2


@dataclass(frozen=True)
class HeaderCamera:
    object_id: int
    calibration: CameraCalibration


@dataclass(frozen=True)
class HeaderObject:
    object_id: int
    name: str
    loop_frames: int
    cameras: tuple[CameraCalibration, ...]


@dataclass(frozen=True)
class TileAbrTile:
    tile_id: int
    point_count: int
    representation_bytes: tuple[int, ...]


@dataclass(frozen=True)
class TileAbrObject:
    object_id: int
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    tiles: tuple[TileAbrTile, ...]


@dataclass(frozen=True)
class TileAbrCatalog:
    grid: int
    representation_ratios: tuple[float, ...]
    objects: tuple[TileAbrObject, ...]


@dataclass(frozen=True)
class ConnectionHeader:
    mode: StreamMode
    width: int
    height: int
    fps_num: int
    fps_den: int
    block_size: int
    objects: tuple[HeaderObject, ...]
    calibration_hash: str = ""
    tile_abr: TileAbrCatalog | None = None
    livo_max_depth_mm: int = 6000

    @classmethod
    def from_manifest(
        cls, manifest: DatasetManifest, mode: StreamMode | str
    ) -> "ConnectionHeader":
        return cls(
            mode=StreamMode.parse(mode),
            width=manifest.width,
            height=manifest.height,
            fps_num=int(round(manifest.fps * 1000)),
            fps_den=1000,
            block_size=manifest.block_size,
            calibration_hash=manifest.calibration_hash,
            objects=tuple(
                HeaderObject(obj.object_id, obj.name, obj.source_frame_count, obj.cameras)
                for obj in manifest.objects
            ),
        )


@dataclass(frozen=True)
class MotionRecord:
    block_index: int
    delta_x: float
    delta_y: float
    delta_z: float
    source_x: int
    source_y: int


@dataclass(frozen=True)
class FrameRecord:
    object_id: int
    camera_id: int
    draco: bytes = b""
    removal_blocks: tuple[int, ...] = field(default_factory=tuple)
    motions: tuple[MotionRecord, ...] = field(default_factory=tuple)
    point_count: int = 0


@dataclass(frozen=True)
class Frame:
    frame_id: int
    source_timestamp_ns: int
    encode_finished_ns: int
    frame_type: FrameType
    records: tuple[FrameRecord, ...]


@dataclass(frozen=True)
class LivoObjectSegment:
    object_id: int
    master_start_frame: int
    frame_count: int
    color: bytes
    depth: bytes
    representation_id: int = 0


@dataclass(frozen=True)
class LivoSegment:
    segment_id: int
    source_timestamp_ns: int
    prepared_ns: int
    master_start_frame: int
    frame_count: int
    records: tuple[LivoObjectSegment, ...]


@dataclass(frozen=True)
class Feedback:
    displayed_frame_id: int
    measured_fps: float
    repeated_frames: int = 0
    view_position: tuple[float, float, float] | None = None
    view_forward: tuple[float, float, float] | None = None
    bandwidth_mbps: float | None = None
    selections: tuple["TileSelection", ...] = field(default_factory=tuple)
    # Distinguishes "the client has not produced a tile decision yet" from a
    # valid decision containing zero visible tiles. Both otherwise decode to
    # an empty tuple, causing an old selection to remain active indefinitely.
    selections_present: bool = False
    view_up: tuple[float, float, float] | None = None
    vertical_fov_degrees: float | None = None
    view_aspect: float | None = None
    view_near: float | None = None
    view_far: float | None = None


@dataclass(frozen=True)
class TileSelection:
    object_id: int
    tile_id: int
    representation_id: int


def _common(message_type: MessageType, flags: int = 0) -> bytes:
    return _COMMON.pack(MAGIC, VERSION, int(message_type), flags)


def _put_string(output: io.BytesIO, value: str, *, max_bytes: int = 65535) -> None:
    encoded = value.encode("utf-8")
    if len(encoded) > max_bytes:
        raise ProtocolError("string too long")
    output.write(struct.pack(">H", len(encoded)))
    output.write(encoded)


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    if size < 0:
        raise ProtocolError("negative read size")
    value = bytearray(size)
    view = memoryview(value)
    offset = 0
    while offset < size:
        chunk = stream.read(size - offset)
        if not chunk:
            raise EOFError(f"connection closed after {offset} of {size} bytes")
        view[offset : offset + len(chunk)] = chunk
        offset += len(chunk)
    return bytes(value)


class _Reader:
    def __init__(self, data: bytes):
        self.stream = io.BytesIO(data)

    def take(self, fmt: str):
        parser = struct.Struct(fmt)
        values = parser.unpack(_read_exact(self.stream, parser.size))
        return values[0] if len(values) == 1 else values

    def bytes(self, size: int) -> bytes:
        return _read_exact(self.stream, size)

    def string(self) -> str:
        size = self.take(">H")
        try:
            return self.bytes(size).decode("utf-8")
        except UnicodeDecodeError as error:
            raise ProtocolError("invalid UTF-8 string") from error

    def finish(self) -> None:
        if self.stream.read(1):
            raise ProtocolError("trailing bytes in message")

    def remaining(self) -> int:
        return len(self.stream.getbuffer()) - self.stream.tell()


def _validate_common(reader: _Reader, expected: MessageType, *, accepted_flags: int = 0) -> int:
    magic, version, message_type, flags = reader.take(">4sHBB")
    if magic != MAGIC:
        raise ProtocolError("invalid protocol magic")
    if version != VERSION:
        raise ProtocolError(f"unsupported protocol version {version}")
    if message_type != expected:
        raise ProtocolError(f"expected message {expected}, received {message_type}")
    if flags & ~accepted_flags:
        raise ProtocolError("unsupported message flags")
    return flags


def encode_connection(header: ConnectionHeader) -> bytes:
    output = io.BytesIO()
    output.write(_common(MessageType.CONNECTION))
    output.write(
        struct.pack(
            ">BHHHHHH",
            int(header.mode),
            header.width,
            header.height,
            header.fps_num,
            header.fps_den,
            header.block_size,
            len(header.objects),
        )
    )
    _put_string(output, header.calibration_hash)
    for obj in header.objects:
        output.write(struct.pack(">HIH", obj.object_id, obj.loop_frames, len(obj.cameras)))
        _put_string(output, obj.name)
        for camera in obj.cameras:
            output.write(struct.pack(">Hffff", camera.camera_id, camera.fx, camera.fy, camera.cx, camera.cy))
            output.write(struct.pack(">16f", *[v for row in camera.camera_to_world for v in row]))
    if header.mode is StreamMode.LIVO:
        if not 0 < header.livo_max_depth_mm <= 65535:
            raise ProtocolError("invalid LiVo maximum depth")
        output.write(struct.pack(">H", header.livo_max_depth_mm))
    if header.tile_abr is not None:
        catalog = header.tile_abr
        if not 1 <= len(catalog.representation_ratios) <= 255:
            raise ProtocolError("tile ABR requires 1 through 255 representations")
        output.write(struct.pack(">BBH", catalog.grid, len(catalog.representation_ratios), len(catalog.objects)))
        output.write(struct.pack(f">{len(catalog.representation_ratios)}f", *catalog.representation_ratios))
        for obj in catalog.objects:
            output.write(struct.pack(">H6fH", obj.object_id, *obj.bounds_min, *obj.bounds_max, len(obj.tiles)))
            for tile in obj.tiles:
                if len(tile.representation_bytes) != len(catalog.representation_ratios):
                    raise ProtocolError("tile representation count differs from ABR catalog")
                output.write(struct.pack(">HI", tile.tile_id, tile.point_count))
                output.write(struct.pack(f">{len(tile.representation_bytes)}I", *tile.representation_bytes))
    return output.getvalue()


def decode_connection(data: bytes) -> ConnectionHeader:
    reader = _Reader(data)
    _validate_common(reader, MessageType.CONNECTION)
    mode, width, height, fps_num, fps_den, block_size, object_count = reader.take(">BHHHHHH")
    try:
        stream_mode = StreamMode(mode)
    except ValueError as error:
        raise ProtocolError(f"unknown stream mode {mode}") from error
    calibration_hash = reader.string()
    objects: list[HeaderObject] = []
    for _ in range(object_count):
        object_id, loop_frames, camera_count = reader.take(">HIH")
        name = reader.string()
        cameras = []
        for _ in range(camera_count):
            camera_id, fx, fy, cx, cy = reader.take(">Hffff")
            matrix = reader.take(">16f")
            cameras.append(
                CameraCalibration(
                    camera_id=camera_id,
                    width=width,
                    height=height,
                    fx=fx,
                    fy=fy,
                    cx=cx,
                    cy=cy,
                    camera_to_world=tuple(tuple(matrix[row * 4 + col] for col in range(4)) for row in range(4)),
                )
            )
        objects.append(HeaderObject(object_id, name, loop_frames, tuple(cameras)))
    livo_max_depth_mm = 6000
    if stream_mode is StreamMode.LIVO:
        if reader.remaining() < 2:
            raise ProtocolError("LiVo connection is missing maximum depth")
        livo_max_depth_mm = reader.take(">H")
        if livo_max_depth_mm == 0:
            raise ProtocolError("invalid LiVo maximum depth")
    tile_abr = None
    if reader.remaining():
        grid, representation_count, abr_object_count = reader.take(">BBH")
        if grid == 0 or representation_count == 0 or abr_object_count != len(objects):
            raise ProtocolError("invalid tile ABR catalogue dimensions")
        ratios = tuple(reader.take(f">{representation_count}f"))
        abr_objects = []
        for _ in range(abr_object_count):
            values = reader.take(">H6fH")
            object_id, tile_count = values[0], values[-1]
            tiles = []
            for _ in range(tile_count):
                tile_id, point_count = reader.take(">HI")
                sizes = tuple(reader.take(f">{representation_count}I"))
                tiles.append(TileAbrTile(tile_id, point_count, sizes))
            abr_objects.append(TileAbrObject(object_id, tuple(values[1:4]), tuple(values[4:7]), tuple(tiles)))
        tile_abr = TileAbrCatalog(grid, ratios, tuple(abr_objects))
    reader.finish()
    if fps_den == 0 or width == 0 or height == 0 or block_size == 0:
        raise ProtocolError("invalid connection header dimensions or rate")
    return ConnectionHeader(
        stream_mode,
        width,
        height,
        fps_num,
        fps_den,
        block_size,
        tuple(objects),
        calibration_hash,
        tile_abr,
        livo_max_depth_mm,
    )


def encode_frame(frame: Frame) -> bytes:
    output = io.BytesIO()
    output.write(_common(MessageType.FRAME))
    output.write(
        struct.pack(
            ">BQQQH",
            int(frame.frame_type),
            frame.frame_id,
            frame.source_timestamp_ns,
            frame.encode_finished_ns,
            len(frame.records),
        )
    )
    for record in frame.records:
        output.write(
            struct.pack(
                ">HHIIII",
                record.object_id,
                record.camera_id,
                len(record.draco),
                len(record.removal_blocks),
                len(record.motions),
                record.point_count,
            )
        )
        output.write(record.draco)
        for block in record.removal_blocks:
            output.write(struct.pack(">I", block))
        for motion in record.motions:
            output.write(
                struct.pack(
                    ">Ifffhh",
                    motion.block_index,
                    motion.delta_x,
                    motion.delta_y,
                    motion.delta_z,
                    motion.source_x,
                    motion.source_y,
                )
            )
    return output.getvalue()


def decode_frame(data: bytes, *, max_records: int = 4096) -> Frame:
    reader = _Reader(data)
    _validate_common(reader, MessageType.FRAME)
    frame_type, frame_id, source_ns, encoded_ns, record_count = reader.take(">BQQQH")
    if record_count > max_records:
        raise ProtocolError(f"too many frame records: {record_count}")
    try:
        kind = FrameType(frame_type)
    except ValueError as error:
        raise ProtocolError(f"unknown frame type {frame_type}") from error
    records = []
    for _ in range(record_count):
        object_id, camera_id, draco_bytes, removal_count, motion_count, points = reader.take(">HHIIII")
        if removal_count > 1_000_000 or motion_count > 1_000_000:
            raise ProtocolError("unreasonable delta record count")
        draco = reader.bytes(draco_bytes)
        removals = tuple(reader.take(">I") for _ in range(removal_count))
        motions = tuple(
            MotionRecord(*reader.take(">Ifffhh")) for _ in range(motion_count)
        )
        records.append(FrameRecord(object_id, camera_id, draco, removals, motions, points))
    reader.finish()
    return Frame(frame_id, source_ns, encoded_ns, kind, tuple(records))


def encode_livo_segment(segment: LivoSegment) -> bytes:
    if len(segment.records) > 65535:
        raise ProtocolError("too many LiVo object records")
    if len({record.representation_id for record in segment.records}) > 1:
        raise ProtocolError("LiVo requires one common representation for every object")
    output = io.BytesIO()
    # Flag bit zero identifies the multi-level record layout containing a
    # representation id. Older Quest builds reject it instead of misparsing.
    output.write(_common(MessageType.LIVO_SEGMENT, 1))
    if not 0 < segment.frame_count <= 65535:
        raise ProtocolError("invalid LiVo segment frame count")
    output.write(struct.pack(">QQQIHH", segment.segment_id, segment.source_timestamp_ns,
                             segment.prepared_ns, segment.master_start_frame,
                             segment.frame_count, len(segment.records)))
    for record in segment.records:
        if not record.color or not record.depth or not 0 < record.frame_count <= 65535:
            raise ProtocolError("invalid LiVo object segment")
        if not 0 <= record.representation_id <= 255:
            raise ProtocolError("invalid LiVo representation id")
        if (record.master_start_frame != segment.master_start_frame
                or record.frame_count != segment.frame_count):
            raise ProtocolError("LiVo object timeline differs from segment")
        output.write(struct.pack(">HBIHII", record.object_id, record.representation_id,
                                 record.master_start_frame, record.frame_count,
                                 len(record.color), len(record.depth)))
        output.write(record.color)
        output.write(record.depth)
    return output.getvalue()


def decode_livo_segment(data: bytes, *, max_records: int = 4096) -> LivoSegment:
    reader = _Reader(data)
    flags = _validate_common(reader, MessageType.LIVO_SEGMENT, accepted_flags=1)
    if not flags & 1:
        raise ProtocolError("LiVo segment is missing the multi-level record flag")
    segment_id, source_ns, prepared_ns, segment_master_start, frame_count, record_count = reader.take(">QQQIHH")
    if frame_count == 0:
        raise ProtocolError("invalid LiVo segment frame count")
    if record_count > max_records:
        raise ProtocolError(f"too many LiVo object records: {record_count}")
    records = []
    for _ in range(record_count):
        object_id, representation_id, record_master_start, record_frames, color_bytes, depth_bytes = reader.take(
            ">HBIHII"
        )
        if record_frames == 0 or color_bytes == 0 or depth_bytes == 0:
            raise ProtocolError("invalid LiVo object segment")
        if record_master_start != segment_master_start or record_frames != frame_count:
            raise ProtocolError("LiVo object timeline differs from segment")
        if color_bytes + depth_bytes > reader.remaining():
            raise ProtocolError("LiVo media lengths exceed message")
        records.append(LivoObjectSegment(
            object_id, record_master_start, record_frames,
            reader.bytes(color_bytes), reader.bytes(depth_bytes), representation_id,
        ))
    if len({record.representation_id for record in records}) > 1:
        raise ProtocolError("LiVo objects use different representations")
    reader.finish()
    return LivoSegment(segment_id, source_ns, prepared_ns, segment_master_start, frame_count,
                       tuple(records))


def encode_feedback(feedback: Feedback) -> bytes:
    frustum = (feedback.view_up, feedback.vertical_fov_degrees,
               feedback.view_aspect, feedback.view_near, feedback.view_far)
    frustum_present = any(value is not None for value in frustum)
    if frustum_present and any(value is None for value in frustum):
        raise ProtocolError("complete viewer frustum must be supplied together")
    if frustum_present and any(value is None for value in
                               (feedback.view_position, feedback.view_forward,
                                feedback.bandwidth_mbps)):
        raise ProtocolError("viewer frustum requires extended feedback")
    output = _common(MessageType.FEEDBACK, 1 if frustum_present else 0) + struct.pack(
        ">QfI", feedback.displayed_frame_id, feedback.measured_fps, feedback.repeated_frames
    )
    extended = (feedback.view_position, feedback.view_forward, feedback.bandwidth_mbps)
    if any(value is not None for value in extended):
        if any(value is None for value in extended):
            raise ProtocolError("view position, forward, and bandwidth must be supplied together")
        output += struct.pack(
            ">7f",
            *feedback.view_position,
            *feedback.view_forward,
            float(feedback.bandwidth_mbps),
        )
        if frustum_present:
            output += struct.pack(">7f", *feedback.view_up,
                                  float(feedback.vertical_fov_degrees),
                                  float(feedback.view_aspect), float(feedback.view_near),
                                  float(feedback.view_far))
        if feedback.selections_present or feedback.selections:
            output += struct.pack(">H", len(feedback.selections))
            for selection in feedback.selections:
                output += struct.pack(">HHB", selection.object_id, selection.tile_id, selection.representation_id)
    elif feedback.selections_present or feedback.selections:
        raise ProtocolError("tile selections require extended feedback")
    return output


def decode_feedback(data: bytes) -> Feedback:
    reader = _Reader(data)
    flags = _validate_common(reader, MessageType.FEEDBACK, accepted_flags=1)
    displayed, fps, repeats = reader.take(">QfI")
    if reader.remaining() == 0:
        if flags:
            raise ProtocolError("flagged feedback has no extension")
        feedback = Feedback(displayed, fps, repeats)
    elif reader.remaining() >= struct.calcsize(">7f"):
        values = reader.take(">7f")
        view_up = None
        fov = aspect = near = far = None
        if flags & 1:
            if reader.remaining() < struct.calcsize(">7f"):
                raise ProtocolError("invalid viewer-frustum feedback length")
            frustum = reader.take(">7f")
            view_up = tuple(frustum[:3])
            fov, aspect, near, far = frustum[3:]
        selections = ()
        selections_present = False
        if reader.remaining():
            count = reader.take(">H")
            selections_present = True
            if reader.remaining() != count * struct.calcsize(">HHB"):
                raise ProtocolError("invalid tile-selection feedback length")
            selections = tuple(TileSelection(*reader.take(">HHB")) for _ in range(count))
        feedback = Feedback(
            displayed, fps, repeats, tuple(values[:3]), tuple(values[3:6]),
            values[6], selections, selections_present, view_up, fov, aspect, near, far
        )
    else:
        raise ProtocolError("invalid extended feedback length")
    reader.finish()
    return feedback


def frame_message(payload: bytes, *, max_bytes: int = DEFAULT_MAX_MESSAGE_BYTES) -> bytes:
    if not payload or len(payload) > max_bytes:
        raise ProtocolError(f"invalid payload length {len(payload)}")
    return _PREFIX.pack(len(payload)) + payload


def read_message(stream: BinaryIO, *, max_bytes: int = DEFAULT_MAX_MESSAGE_BYTES) -> bytes:
    size = _PREFIX.unpack(_read_exact(stream, _PREFIX.size))[0]
    if size == 0 or size > max_bytes:
        raise ProtocolError(f"invalid message length {size}")
    return _read_exact(stream, size)


def send_message(sock: socket.socket, payload: bytes, *, max_bytes: int = DEFAULT_MAX_MESSAGE_BYTES) -> None:
    # sendall provides the required TCP backpressure.  There is intentionally no
    # lossy queue between completed dependency frames and this call.
    sock.sendall(frame_message(payload, max_bytes=max_bytes))


def iter_messages(stream: BinaryIO, *, max_bytes: int = DEFAULT_MAX_MESSAGE_BYTES) -> Iterable[bytes]:
    while True:
        try:
            yield read_message(stream, max_bytes=max_bytes)
        except EOFError:
            return
