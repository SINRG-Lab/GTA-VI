"""Segment rates for a prerecorded, group-aligned Draco and MP4 corpus."""

from functools import lru_cache


@lru_cache(maxsize=8192)
def geometry_bytes(spec, start, frames, qp):
    return sum(spec.corpus_drc(frame, qp).stat().st_size for frame in range(start, start + frames))


@lru_cache(maxsize=32768)
def texture_bytes(spec, start, frames, fps, width, crf):
    clips = spec.corpus_texture_groups(start, frames, width, crf, fps)
    if not clips or (start - spec.start_frame) % fps:
        raise ValueError(f"Expected complete one-second texture groups for {spec.name} at {start}")
    return sum(path.stat().st_size for path in clips)


def encoded_mbps(spec, start, frames, fps, width, crf, qp):
    size = geometry_bytes(spec, start, frames, qp) + texture_bytes(
        spec, start, frames, fps, width, crf
    )
    return size * 8 * fps / (frames * 1_000_000)
