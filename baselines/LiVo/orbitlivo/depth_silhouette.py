"""Build the UMA0 high-quality LiVo host trial and decode its metric depth tiles."""
import argparse
import json
import os
import struct
import time
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .pipeline import ViewerFrustum, encode_hevc, tile_shape



def tiles(camera_count, width, height):
    _, columns = tile_shape(camera_count)
    for index in range(camera_count):
        row, col = divmod(index, columns)
        yield np.s_[row * height:(row + 1) * height, col * width:(col + 1) * width]


def segment_ranges(depths, layout):
    ranges = np.zeros((len(layout), 2), dtype="<u2")
    for index, tile in enumerate(layout):
        values = depths[(slice(None),) + tile]
        valid = values[values > 0]
        if valid.size:
            ranges[index] = valid.min(), valid.max()
    return ranges


def encode_planes(depth, ranges, layout):
    planes = np.full((3, *depth.shape), 32768, dtype="<u2")
    planes[0].fill(0)
    planes[1].fill(8192)
    for (low, high), tile in zip(ranges.astype(int), layout, strict=True):
        values = depth[tile]
        valid = values > 0
        if not valid.any():
            continue
        distance, labels = cv2.distanceTransformWithLabels(
            (~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        # Extend the nearest valid depth across the silhouette so its boundary
        # is carried by Cb alone. This reduces edge errors in the Y plane.
        samples = np.zeros(labels.max() + 1, dtype="<u2")
        samples[labels[valid]] = values[valid]
        extended = samples[labels]
        extended[distance > 12] = (low + high) // 2
        normalized = (extended.astype(np.float32) - low) / max(1, high - low)
        planes[0][tile] = np.rint(normalized * 49152 + 8192).clip(0, 65535)
        planes[1][tile] = np.where(valid, 57344, 8192)
    return planes


def decode_planes(planes, ranges, layout):
    depth = np.zeros(planes.shape[1:], dtype="<u2")
    for (low, high), tile in zip(ranges.astype(int), layout, strict=True):
        if high:
            normalized = (planes[0][tile].astype(np.float32) - 8192) / 49152
            values = np.rint(normalized.clip(0, 1) * (high - low) + low)
            depth[tile] = np.where(planes[1][tile] >= 32768, values, 0)
    return depth


def decoded_segment(clip, metadata, count, view_width, view_height, frame_count, ffmpeg):
    layout = list(tiles(count, view_width, view_height))
    ranges = np.fromfile(metadata, dtype="<u2").reshape(count, 2)
    rows, columns = tile_shape(count)
    height, width = rows * view_height, columns * view_width
    # Read the native 10-bit codes. Shifting left matches GStreamer's
    # Y444_16LE decode exactly and avoids colorspace or range conversion.
    for planes in read_planes(clip, (height, width), frame_count, ffmpeg):
        yield decode_planes(planes << 6, ranges, layout)


def read_planes(clip, shape, frame_count, ffmpeg):
    height, width = shape
    command = [ffmpeg, "-v", "error", "-threads", "1", "-i", str(clip),
               "-pix_fmt", "yuv444p10le", "-threads", "1", "-f", "rawvideo", "pipe:1"]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        try:
            for _ in range(frame_count):
                data = process.stdout.read(6 * width * height)
                if len(data) != 6 * width * height:
                    raise ValueError(f"Truncated depth frame in {clip}")
                yield np.frombuffer(data, "<u2").reshape(3, height, width)
            if process.stdout.read(1) or process.wait():
                raise ValueError(f"Unexpected depth payload in {clip}")
        finally:
            process.stdout.close()


# LDS1 precedes an Annex B HEVC elementary stream. All integers are LE.
# Fields: magic, tiled width, tiled height, view count, frame count, ranges.
LIVE_HEADER = struct.Struct("<4sHHHH")


def encode_live_depth(pairs, ranges, layout, path, fps, kbps, encoder, plugin_dir):
    started = time.perf_counter_ns()
    height, width = pairs[0][1].shape
    env = os.environ.copy()
    if plugin_dir:
        env["GST_PLUGIN_PATH"] = os.pathsep.join(filter(None, (str(plugin_dir), env.get("GST_PLUGIN_PATH"))))
    command = ["/usr/bin/gst-launch-1.0", "-q", "fdsrc", "fd=0", "!", "rawvideoparse",
               "format=y444-16le", f"width={width}", f"height={height}", f"framerate={fps}/1",
               "!", "videoconvert", "!", "queue", "!", encoder, "rate-control=cbr",
               "preset=p4", "tune=low-latency", "zero-reorder-delay=true", f"bitrate={kbps}",
               "!", "h265parse", "!", "video/x-h265,stream-format=byte-stream,alignment=au",
               "!", "filesink", f"location={path}"]
    with subprocess.Popen(command, env=env, stdin=subprocess.PIPE) as child:
        for _, depth, *_ in pairs:
            child.stdin.write(encode_planes(depth, ranges, layout).tobytes())
        child.stdin.close()
        if child.wait():
            raise subprocess.CalledProcessError(child.returncode, command)
    return time.perf_counter_ns() - started


def gst(*args):
    subprocess.run(["/usr/bin/gst-launch-1.0", "-q", *args], check=True)


def build(package, output, encoder):
    from .server import LivoOnDemandServer
    server = LivoOnDemandServer(package, encoder="libx265")
    obj = next(obj for obj in server.representation_objects[0].values() if obj.name == "UMA0")
    view = ViewerFrustum((0, 2, 34), (0, 0, -1), vertical_fov_degrees=90,
                         aspect=1.7, near=.1, far=100)
    rep = server.representations[0]
    layout = list(tiles(len(obj.cameras), rep["width"], rep["height"]))
    fps = int(server.package["fps"])
    output.mkdir(parents=True, exist_ok=True)
    rows, columns = tile_shape(len(obj.cameras))
    shutil.copyfile(package / rep["manifest"], output / "cameras.json")
    segments = []
    manifest = dict(source_manifest="cameras.json", tiled_width=columns * rep["width"],
                    tiled_height=rows * rep["height"], profile="lossy_depth_silhouette", subject=obj.name, level=1,
                    fps=fps, depth_target_kbps=24000, color_target_kbps=11250,
                    depth_format="HEVC 4:4:4 10-bit, Y=per-view depth, Cb=silhouette",
                    range_format="uint16 little-endian [min_mm,max_mm] per view",
                    view_width=rep["width"], view_height=rep["height"],
                    camera_ids=[c.camera_id for c in obj.cameras],
                    objects=[dict(name=obj.name, object_id=obj.object_id, segments=segments)])
    for start in range(0, server.frame_count, server.segment_frames):
        ids = range(start, min(server.frame_count, start + server.segment_frames))
        pairs = [server._source_pair(obj, server.representation_roots[0], i, view) for i in ids]
        depth = np.stack([pair[1] for pair in pairs])
        ranges = segment_ranges(depth, layout)
        height, width = depth.shape[1:]
        stem = f"{obj.source_frame(start):06d}"
        with tempfile.TemporaryDirectory(dir=output) as folder:
            tmp = Path(folder)
            color, depth_clip, metadata = (tmp / (stem + suffix) for suffix in
                                           ("_color.mp4", "_depth.mp4", "_ranges.bin"))
            ranges.tofile(metadata)
            encode_hevc((pair[0] for pair in pairs), color, width=width, height=height,
                        fps=fps, bitrate_kbps=11250, frame_count=len(ids), depth=False,
                        ffmpeg=server.ffmpeg, preset=server.preset, cpu_threads=3)
            raw = tmp / "depth.yuv"
            with raw.open("wb") as stream:
                for frame in depth:
                    encode_planes(frame, ranges, layout).tofile(stream)
            gst("filesrc", f"location={raw}", "!", "rawvideoparse", "format=y444-16le",
                f"width={width}", f"height={height}", f"framerate={fps}/1", "!", "videoconvert",
                "!", "queue", "!", encoder, "rate-control=cbr", "preset=p4", "tune=low-latency",
                "zero-reorder-delay=true", "bitrate=24000", "!", "h265parse", "!", "mp4mux",
                "!", "filesink", f"location={depth_clip}")
            for file in (color, depth_clip, metadata):
                file.replace(output / file.name)
        segments.append(dict(frames=[obj.source_frame(i) for i in ids], color=color.name,
                                         depth=depth_clip.name, ranges=metadata.name))
        print(stem, flush=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--encoder", default="nvcudah265enc")
    args = parser.parse_args()
    build(args.package, args.output, args.encoder)
