"""Persistent decoded-clip cache for the interactive client.

This is the client-side analogue of the server's packaging cache
(``files/cache_new``, see ``vstream/ladder/create_ladder.py``): the server
decodes each representation once and publishes it, and the offline evaluator
reads pre-decoded OBJ/PNG, so neither pays a codec cost at playback time. The
interactive client used to re-run ``draco_decoder`` over 60 frames plus an
``ffmpeg`` texture decode for *every* object of *every* segment, which is an
order of magnitude more work than a 2 s segment budget allows -- objects then
never became playable and were reported as missing.

``(object_name, rep_id)`` fully identifies a clip: media is a fixed
``FRAMES_PER_SEGMENT``-frame loop, published once under
``files/media/<obj>/<rep_id>/`` and shared by every logical segment
(``ladderlib.build_mpd`` writes ``source_segment: 0, loop: true`` and takes
``start_number`` from the static ``config.START_FRAME_IDXS``). So a clip cached
during segment 3 is still correct in segment 88, and across runs.

Downloads are deliberately NOT cached: the segment must keep generating real
network load or the shaped-bandwidth experiment stops meaning anything. Only
the decode is amortized.

Layout, mirroring the server's per-key directories and ``O_EXCL`` locking:

    <root>/v<CACHE_VERSION>/<object>/<rep_id>/
        geom.npz        all frames' vertices/triangles/normals/uvs
        tex_%04d.jpg    per-frame texture, downscaled to TEXTURE_MAX
        meta.json       written last; its presence means "complete"
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import open3d as o3d

# Bump when the on-disk format changes so stale entries are simply ignored
# instead of mis-read.
CACHE_VERSION = 1

# Textures dominate a clip's footprint: 60 frames of 1440x1440 RGB is ~1 GB
# resident, which is why the in-memory clip cache could never hold more than a
# rung or two. The interactive window is a policy/timing generator -- quality is
# re-rendered offline from render_frames.jsonl against the full-resolution
# assets (vstream/evaluation/QoE_full.py) -- so downscaling here costs nothing
# in reported QoE and buys a cache that actually fits.
DEFAULT_TEXTURE_MAX = 512

# Long enough that a cold build (draco + ffmpeg + mesh load) never trips it,
# short enough that a crashed peer's stale lock does not wedge a whole run.
LOCK_TIMEOUT_SEC = 900.0

# A clip is ~80-110 MB at 512px textures, and a run touches 15-20
# representations per object, so an unbounded cache would reach tens of GB over
# many runs. Evict least-recently-used clips past this budget. 0 disables the
# cap.
DEFAULT_MAX_GB = 32.0


def _log(message: str) -> None:
    # stdout is the renderer's JSON protocol stream; diagnostics go to stderr.
    print(f"[decode-cache] {message}", file=sys.stderr, flush=True)


def _safe(name: str) -> str:
    return "".join(c if (c.isalnum() or c in "._-") else "-" for c in str(name))


def _acquire_lock(lock_path: Path, poll_s: float = 0.2,
                  timeout_s: float = LOCK_TIMEOUT_SEC) -> bool:
    """Atomic cross-process lock via O_EXCL create (as create_ladder.py does).

    Returns False on timeout rather than raising: a cache that cannot be
    locked should degrade to "decode without caching", never break playback.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            return True
        except FileExistsError:
            if time.time() - started > timeout_s:
                _log(f"timeout waiting for lock {lock_path}")
                return False
            time.sleep(poll_s)


def _release_lock(lock_path: Path) -> None:
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass


def _downscale_texture(image: o3d.geometry.Image, texture_max: int) -> o3d.geometry.Image:
    array = np.asarray(image)
    if array.ndim < 2:
        return image
    height, width = array.shape[0], array.shape[1]
    longest = max(height, width)
    if texture_max <= 0 or longest <= texture_max:
        return image
    # Open3D's tensor Image.resize takes a scale factor, not a target size.
    return o3d.t.geometry.Image.from_legacy(image).resize(
        texture_max / float(longest)
    ).to_legacy()


def _build_mesh(
    vertices: np.ndarray,
    triangles: np.ndarray,
    normals: np.ndarray | None,
    uvs: np.ndarray | None,
    colors: np.ndarray | None,
    texture: o3d.geometry.Image | None,
) -> o3d.geometry.TriangleMesh:
    """Assemble a TriangleMesh from raw arrays.

    Shared by the cache-hit and cache-build paths so a clip is byte-identical
    however it was obtained (same texture resolution, same uv orientation).
    """
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.ascontiguousarray(vertices, dtype=np.float64)),
        o3d.utility.Vector3iVector(np.ascontiguousarray(triangles, dtype=np.int32)),
    )
    if normals is not None and len(normals):
        mesh.vertex_normals = o3d.utility.Vector3dVector(
            np.ascontiguousarray(normals, dtype=np.float64)
        )
    else:
        mesh.compute_vertex_normals()
    if colors is not None and len(colors):
        mesh.vertex_colors = o3d.utility.Vector3dVector(
            np.ascontiguousarray(colors, dtype=np.float64)
        )
    if uvs is not None and len(uvs):
        mesh.triangle_uvs = o3d.utility.Vector2dVector(
            np.ascontiguousarray(uvs, dtype=np.float64)
        )
        if texture is not None:
            mesh.textures = [texture]
            # One texture for the whole mesh; without material ids the legacy
            # visualizer will not sample it.
            mesh.triangle_material_ids = o3d.utility.IntVector(
                np.zeros(len(triangles), dtype=np.int32)
            )
    return mesh


class DecodeCache:
    def __init__(self, root: str | os.PathLike | None = None,
                 texture_max: int | None = None) -> None:
        configured = root or os.environ.get("VS4D_CLIENT_DECODE_CACHE")
        if configured is None:
            # <repo>/files/client_cache/decoded, alongside the server's
            # files/cache_new. system/Client/decode_cache.py -> repo root.
            configured = Path(__file__).resolve().parents[2] / "files" / "client_cache" / "decoded"
        self.root = Path(configured).expanduser() / f"v{CACHE_VERSION}"
        if texture_max is None:
            texture_max = int(os.environ.get("VS4D_RENDER_TEXTURE_MAX", DEFAULT_TEXTURE_MAX))
        self.texture_max = max(0, int(texture_max))
        self.enabled = os.environ.get("VS4D_CLIENT_DECODE_CACHE_DISABLE", "") not in ("1", "true", "yes")
        try:
            self.max_bytes = max(0.0, float(os.environ.get(
                "VS4D_CLIENT_DECODE_CACHE_MAX_GB", DEFAULT_MAX_GB
            ))) * 1e9
        except ValueError:
            self.max_bytes = DEFAULT_MAX_GB * 1e9

    # -------------------- paths --------------------
    def clip_dir(self, object_name: str, rep_id: str) -> Path:
        return self.root / _safe(object_name) / _safe(rep_id)

    def _meta_path(self, clip_dir: Path) -> Path:
        return clip_dir / "meta.json"

    def _lock_path(self, object_name: str, rep_id: str) -> Path:
        return self.root / _safe(object_name) / f"{_safe(rep_id)}.lock"

    def _read_meta(self, clip_dir: Path, frame_count: int) -> dict[str, Any] | None:
        meta_path = self._meta_path(clip_dir)
        if not meta_path.exists():
            return None
        try:
            meta = json.loads(meta_path.read_text())
        except Exception as exc:
            _log(f"unreadable meta {meta_path}: {exc}")
            return None
        if int(meta.get("version", -1)) != CACHE_VERSION:
            return None
        if int(meta.get("frames", -1)) != int(frame_count):
            return None
        if int(meta.get("texture_max", -1)) != self.texture_max:
            return None
        return meta

    def has(self, object_name: str, rep_id: str, frame_count: int) -> bool:
        if not self.enabled:
            return False
        return self._read_meta(self.clip_dir(object_name, rep_id), frame_count) is not None

    # -------------------- read --------------------
    def load(self, object_name: str, rep_id: str,
             frame_count: int) -> list[o3d.geometry.TriangleMesh] | None:
        """Return the cached clip, or None on any miss/corruption."""
        if not self.enabled:
            return None
        clip_dir = self.clip_dir(object_name, rep_id)
        meta = self._read_meta(clip_dir, frame_count)
        if meta is None:
            return None
        try:
            os.utime(self._meta_path(clip_dir), None)  # recency for prune()
        except OSError:
            pass
        try:
            with np.load(clip_dir / "geom.npz") as archive:
                frames: list[o3d.geometry.TriangleMesh] = []
                for index in range(frame_count):
                    texture_path = clip_dir / f"tex_{index:04d}.jpg"
                    texture = (
                        o3d.io.read_image(str(texture_path))
                        if texture_path.exists() else None
                    )
                    frames.append(_build_mesh(
                        archive[f"v{index}"],
                        archive[f"t{index}"],
                        archive[f"n{index}"] if f"n{index}" in archive else None,
                        archive[f"u{index}"] if f"u{index}" in archive else None,
                        archive[f"c{index}"] if f"c{index}" in archive else None,
                        texture,
                    ))
        except Exception as exc:
            _log(f"discarding corrupt cache entry {clip_dir}: {exc}")
            return None
        return frames

    # -------------------- write --------------------
    def build(
        self,
        object_name: str,
        rep_id: str,
        obj_files: Sequence[Path],
        texture_files: Sequence[Path | None],
    ) -> list[o3d.geometry.TriangleMesh]:
        """Load freshly decoded frames and populate the cache from them.

        Returns the in-memory clip. The returned meshes carry the *downscaled*
        texture, so RAM matches what a later cache hit produces. Cache writes
        are best-effort: a failure here degrades to "decoded but not cached",
        never to a playback failure.
        """
        frames: list[o3d.geometry.TriangleMesh] = []
        arrays: dict[str, np.ndarray] = {}
        textures: list[o3d.geometry.Image | None] = []

        for index, (obj_file, texture_path) in enumerate(zip(obj_files, texture_files)):
            mesh = o3d.io.read_triangle_mesh(str(obj_file), enable_post_processing=True)
            if mesh.is_empty():
                raise RuntimeError(f"decoded mesh is empty: {obj_file}")
            if not mesh.has_vertex_normals():
                mesh.compute_vertex_normals()

            uvs = None
            if mesh.has_triangle_uvs():
                uvs = np.asarray(mesh.triangle_uvs).copy()
                # Draco/OBJ round-trip leaves V flipped relative to the
                # decoded texture (same correction the old prepare_clip made).
                uvs[:, 1] = 1.0 - uvs[:, 1]

            texture = None
            if texture_path is not None and Path(texture_path).exists():
                texture = _downscale_texture(
                    o3d.io.read_image(str(texture_path)), self.texture_max
                )

            vertices = np.asarray(mesh.vertices, dtype=np.float32)
            triangles = np.asarray(mesh.triangles, dtype=np.int32)
            normals = np.asarray(mesh.vertex_normals, dtype=np.float16)
            colors = np.asarray(mesh.vertex_colors, dtype=np.float16) if mesh.has_vertex_colors() else None

            arrays[f"v{index}"] = vertices
            arrays[f"t{index}"] = triangles
            arrays[f"n{index}"] = normals
            if uvs is not None:
                # float32, not float16: at 1440px a float16 uv step is wider
                # than a texel near 1.0, which shows up as texture shimmer.
                arrays[f"u{index}"] = uvs.astype(np.float32)
            if colors is not None:
                arrays[f"c{index}"] = colors
            textures.append(texture)

            frames.append(_build_mesh(vertices, triangles, normals, uvs, colors, texture))

        if self.enabled:
            self._store(object_name, rep_id, arrays, textures, len(frames))
        return frames

    def _store(
        self,
        object_name: str,
        rep_id: str,
        arrays: dict[str, np.ndarray],
        textures: Iterable[o3d.geometry.Image | None],
        frame_count: int,
    ) -> None:
        clip_dir = self.clip_dir(object_name, rep_id)
        if self._read_meta(clip_dir, frame_count) is not None:
            return  # another worker got there first
        lock_path = self._lock_path(object_name, rep_id)
        if not _acquire_lock(lock_path):
            return
        try:
            if self._read_meta(clip_dir, frame_count) is not None:
                return
            # Build into a private directory and swap it in, so a killed run
            # can never leave a half-written clip that later reads as a hit.
            staging = clip_dir.parent / f"{clip_dir.name}.tmp-{os.getpid()}"
            if staging.exists():
                _rmtree(staging)
            staging.mkdir(parents=True, exist_ok=True)
            np.savez(staging / "geom.npz", **arrays)
            for index, texture in enumerate(textures):
                if texture is None:
                    continue
                o3d.io.write_image(str(staging / f"tex_{index:04d}.jpg"), texture, quality=90)
            (staging / "meta.json").write_text(json.dumps({
                "version": CACHE_VERSION,
                "frames": int(frame_count),
                "texture_max": self.texture_max,
                "object": object_name,
                "rep_id": rep_id,
                "builtAt": time.time(),
            }, indent=2))
            if clip_dir.exists():
                _rmtree(clip_dir)
            os.replace(staging, clip_dir)
        except Exception as exc:
            _log(f"failed to cache {object_name}/{rep_id}: {exc}")
        finally:
            _release_lock(lock_path)
        self.prune()

    def prune(self) -> None:
        """Evict least-recently-used clips until the cache fits its budget."""
        if not self.max_bytes or not self.root.exists():
            return
        entries = []
        total = 0
        for meta_path in self.root.glob("*/*/meta.json"):
            clip_dir = meta_path.parent
            try:
                size = sum(
                    item.stat().st_size
                    for item in clip_dir.iterdir() if item.is_file()
                )
                # atime would be ideal but is unreliable with relatime mounts;
                # load() touches meta.json's mtime instead.
                used_at = meta_path.stat().st_mtime
            except OSError:
                continue
            entries.append((used_at, size, clip_dir))
            total += size
        if total <= self.max_bytes:
            return
        entries.sort(key=lambda item: item[0])
        for used_at, size, clip_dir in entries:
            if total <= self.max_bytes:
                break
            _rmtree(clip_dir)
            total -= size
            _log(f"evicted {clip_dir.parent.name}/{clip_dir.name} "
                 f"({size / 1e6:.0f} MB) to stay under "
                 f"{self.max_bytes / 1e9:.0f} GB")


def _rmtree(path: Path) -> None:
    import shutil
    shutil.rmtree(path, ignore_errors=True)
