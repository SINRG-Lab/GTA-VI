#!/usr/bin/env python3
"""Populate the client's decoded-clip cache ahead of an interactive run.

The interactive client decodes a representation the first time the ABR picks it,
then reuses it from ``system/Client/decode_cache.py`` for every later segment and
every later run. Doing that first decode during playback still costs a few
seconds of one worker, and a run touches 15-20 distinct representations per
object, so the first minutes of a fresh run are the only ones where objects can
starve. This script pays that cost up front.

It reads a published ``menu.json``, then for each representation decodes the
Draco geometry and the HEVC texture straight out of the packaged media tree
(``files/media/...``) and stores the result in the client cache. No network and
no server involved -- purely a local warm-up.

Run:
    python scripts/prewarm_decode_cache.py                     # newest t_*/menu.json
    python scripts/prewarm_decode_cache.py files/t_00/menu.json
    python scripts/prewarm_decode_cache.py --objects dancer mitch --jobs 4
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CLIENT_DIR = REPO_ROOT / "system" / "Client"
if str(CLIENT_DIR) not in sys.path:
    sys.path.insert(0, str(CLIENT_DIR))

from decode_cache import DecodeCache  # noqa: E402


def ffconcat_entry(path: Path) -> str:
    """Quote one absolute path for FFmpeg's concat-demuxer file format."""
    escaped = str(path.resolve()).replace("'", "'\\''")
    return f"file '{escaped}'\n"


def newest_manifest(files_root: Path) -> Path:
    candidates = sorted(
        (p for p in files_root.glob("t_*/menu.json")),
        key=lambda p: int(p.parent.name.split("_")[1]),
    )
    if not candidates:
        raise SystemExit(f"no t_*/menu.json under {files_root}")
    return candidates[-1]


def resolve_asset(asset: str, files_root: Path) -> Path:
    """Map a manifest URL/path onto the local packaged media tree."""
    if asset.startswith("/files/"):
        return files_root / asset[len("/files/"):]
    return Path(asset)


def clip_inputs(object_name: str, rep: dict, start_number: int,
                frame_count: int, files_root: Path) -> tuple[list[Path], list[Path]]:
    paths = rep["paths"]
    pattern = paths.get("geometry_url_pattern") or paths.get("geometry_drc_pattern")
    if not pattern:
        raise ValueError(f"{object_name}/{rep['id']}: manifest has no geometry pattern")
    base_dir = Path(paths.get("base_dir", ""))

    geometry: list[Path] = []
    for index in range(frame_count):
        frame_number = start_number + index
        name = pattern.replace("%04d", f"{frame_number:04d}")
        if name.startswith("/files/") or name.startswith("http"):
            geometry.append(resolve_asset(name, files_root))
        else:
            geometry.append(base_dir / name)

    texture_assets = paths.get("texture_urls") or paths.get("texture_mp4s") or []
    if not texture_assets:
        texture_asset = paths.get("texture_url") or paths.get("texture_mp4")
        texture_assets = [texture_asset] if texture_asset else []
    textures = [resolve_asset(asset, files_root) for asset in texture_assets]
    return geometry, textures


def build_one(job: dict) -> dict:
    """Decode one representation into the cache. Runs in a worker process."""
    object_name = job["objectName"]
    rep_id = job["repId"]
    frame_count = job["frameCount"]
    started = time.monotonic()

    cache = DecodeCache(root=job["cacheRoot"], texture_max=job["textureMax"])
    if cache.has(object_name, rep_id, frame_count):
        return {"object": object_name, "rep": rep_id, "status": "cached", "seconds": 0.0}

    geometry = [Path(p) for p in job["geometry"]]
    missing = [str(p) for p in geometry if not p.exists()]
    if missing:
        return {
            "object": object_name,
            "rep": rep_id,
            "status": "missing-media",
            "seconds": 0.0,
            "detail": f"{len(missing)} of {len(geometry)} frames absent, e.g. {missing[0]}",
        }

    textures = [Path(item) for item in job.get("textures", [])]
    textures = [item for item in textures if item.exists()]

    with tempfile.TemporaryDirectory(prefix="vs4d-prewarm-") as workdir:
        work = Path(workdir)
        obj_files = [work / f"geometry_{i:04d}.obj" for i in range(frame_count)]
        for drc, out_obj in zip(geometry, obj_files):
            subprocess.run(
                [job["dracoDecoder"], "-i", str(drc), "-o", str(out_obj)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )

        texture_files: list[Path | None] = [None] * frame_count
        if textures:
            if len(textures) == 1:
                texture_input_args = ["-i", str(textures[0])]
            else:
                concat_list = work / "texture_inputs.txt"
                concat_list.write_text("".join(ffconcat_entry(item) for item in textures))
                texture_input_args = [
                    "-f", "concat", "-safe", "0", "-i", str(concat_list)
                ]
            subprocess.run(
                [
                    job["ffmpeg"], "-loglevel", "error", "-y", *texture_input_args,
                    "-start_number", "0", "-frames:v", str(frame_count),
                    str(work / "texture_%04d.png"),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            texture_files = [work / f"texture_{i:04d}.png" for i in range(frame_count)]

        cache.build(object_name, rep_id, obj_files, texture_files)

    return {
        "object": object_name,
        "rep": rep_id,
        "status": "built",
        "seconds": time.monotonic() - started,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", nargs="?",
                        help="path to a t_XX/menu.json (default: the newest one)")
    parser.add_argument("--files-root", default=os.environ.get("VS4D_FILES_ROOT"),
                        help="media root (default: $VS4D_FILES_ROOT or <repo>/files)")
    parser.add_argument("--cache-root", default=os.environ.get("VS4D_CLIENT_DECODE_CACHE"),
                        help="decode cache root (default: the client's own default)")
    parser.add_argument("--texture-max", type=int,
                        default=int(os.environ.get("VS4D_RENDER_TEXTURE_MAX", "512")),
                        help="longest texture edge to store (default: 512)")
    parser.add_argument("--objects", nargs="*", default=None,
                        help="restrict to these objects (default: all in the manifest)")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="representations to decode in parallel")
    parser.add_argument("--draco-decoder",
                        default=os.environ.get("VS4D_DRACO_DECODER", "draco_decoder"))
    parser.add_argument("--ffmpeg", default=os.environ.get("VS4D_FFMPEG", "ffmpeg"))
    parser.add_argument("--dry-run", action="store_true",
                        help="list what would be built and exit")
    args = parser.parse_args()

    files_root = Path(args.files_root) if args.files_root else REPO_ROOT / "files"
    manifest_path = Path(args.manifest) if args.manifest else newest_manifest(files_root)
    manifest = json.loads(manifest_path.read_text())
    frame_count = int(manifest["segment"]["n_frames"])

    cache = DecodeCache(root=args.cache_root, texture_max=args.texture_max)
    print(f"manifest    {manifest_path}")
    print(f"files root  {files_root}")
    print(f"cache root  {cache.root}")
    print(f"frames/clip {frame_count}   texture max {cache.texture_max}px")

    jobs: list[dict] = []
    already = 0
    for object_name, obj in manifest["objects"].items():
        if args.objects and object_name not in args.objects:
            continue
        start_number = int(obj.get("start_number", 1))
        for rep in obj["representations"]:
            rep_id = rep["id"]
            if cache.has(object_name, rep_id, frame_count):
                already += 1
                continue
            try:
                geometry, textures = clip_inputs(
                    object_name, rep, start_number, frame_count, files_root
                )
            except ValueError as exc:
                print(f"  skip {object_name}/{rep_id}: {exc}")
                continue
            jobs.append({
                "objectName": object_name,
                "repId": rep_id,
                "frameCount": frame_count,
                "geometry": [str(p) for p in geometry],
                "textures": [str(texture) for texture in textures],
                "cacheRoot": str(args.cache_root) if args.cache_root else None,
                "textureMax": args.texture_max,
                "dracoDecoder": args.draco_decoder,
                "ffmpeg": args.ffmpeg,
            })

    print(f"\n{already} representation(s) already cached, {len(jobs)} to build")
    if args.dry_run or not jobs:
        for job in jobs:
            print(f"  would build {job['objectName']}/{job['repId']}")
        return 0

    started = time.monotonic()
    built = failed = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(build_one, job): job for job in jobs}
        for done in as_completed(futures):
            job = futures[done]
            try:
                result = done.result()
            except Exception as exc:
                failed += 1
                print(f"  FAIL  {job['objectName']}/{job['repId']}: {exc}")
                continue
            if result["status"] == "built":
                built += 1
                print(f"  ok    {result['object']}/{result['rep']} "
                      f"({result['seconds']:.1f}s)  [{built + failed}/{len(jobs)}]")
            elif result["status"] == "cached":
                print(f"  hit   {result['object']}/{result['rep']}")
            else:
                failed += 1
                print(f"  SKIP  {result['object']}/{result['rep']}: "
                      f"{result.get('detail', result['status'])}")

    elapsed = time.monotonic() - started
    print(f"\nbuilt {built}, failed/skipped {failed}, in {elapsed:.1f}s")
    return 1 if failed and not built else 0


if __name__ == "__main__":
    raise SystemExit(main())
