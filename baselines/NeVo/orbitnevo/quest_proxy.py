"""Build PNG display bundles with the exact wire sizes of the GTAVI ReRF stream."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

FORMAT = "vs4d-nevo-rerf-proxy"


def write_bundle(path, entries, budget):
    # ZIP_STORED, ASCII entry names, no extra fields or ZIP64. Account for both
    # directory records and the end record before adding the final pad member.
    members = [*entries, ("padding", None)]
    overhead = 22 + sum(76 + 2 * len(name.encode("ascii")) for name, _ in members)
    remaining = budget - overhead - sum(source.stat().st_size for _, source in entries)
    if remaining < 0:
        raise ValueError(f"Display assets exceed ReRF segment size for {path}")
    with zipfile.ZipFile(path, "w", allowZip64=False) as archive:
        for name, source in entries:
            archive.write(source, name)
        with archive.open("padding", "w") as pad:
            block = bytes(65536)
            while remaining:
                count = min(remaining, len(block))
                pad.write(block[:count])
                remaining -= count
    if path.stat().st_size != budget:
        raise ValueError(f"Incorrect ReRF proxy size for {path}")


def build(sprite_root, field_root, output):
    sprite_root, field_root, output = map(Path, (sprite_root, field_root, output))
    preview, field = [json.loads((p / "catalog.json").read_text()) for p in (sprite_root, field_root)]
    if (preview["format"], field["format"]) != ("vs4d-nevo-quest", "vs4d-nevo-rerf-quest"):
        raise ValueError("Expected multiview preview and native ReRF catalogs")
    if any(preview[key] != field[key] for key in ("sourceRunRoot", "fps", "frameCount")):
        raise ValueError("Preview and field catalogs use different sources")
    from .gtavi_replay import GtaviReplaySource
    GtaviReplaySource(preview, [o["name"] for o in preview["objects"]])
    fields = {o["name"]: o for o in field["objects"]}
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        for obj in preview["objects"]:
            src = fields[obj["name"]]
            if src["objectId"] != obj["objectId"]:
                raise ValueError(f"Placement mismatch for {obj['name']}")
            for key in ("subject", "captureToWorld"):
                obj[key] = src[key]
            # The v4 Quest player keys models, predecessor availability, and
            # demand by URL. Each placement owns a separate network stream.
            directory = Path(f"placement-{obj['objectId']}")
            (stage / directory).mkdir()
            obj["model"] = (directory / "model.bin").as_posix()
            model = stage / obj["model"]
            shutil.copyfile(field_root / src["model"], model)
            obj["modelBytes"] = model.stat().st_size
            obj["segments"] = [(directory / f"segment-{i}.zip").as_posix()
                               for i in range(len(src["segments"]))]
            entries = [[] for _ in obj["segments"]]
            obj["segmentBytes"] = [(field_root / p).stat().st_size for p in src["segments"]]
            for i, (frame, native) in enumerate(zip(obj["frames"], src["frames"], strict=True)):
                s = i // field["fps"]
                if frame["frame"] != native["frame"] or native["file"] != src["segments"][s]:
                    raise ValueError("Frame indices disagree")
                frame["encodedBytes"] = native["encodedBytes"]
                name = obj["segments"][s]
                if (i + 1) % field["fps"] == 0 and native["offset"] + native["encodedBytes"] != obj["segmentBytes"][s]:
                    raise ValueError(f"Truncated native segment {name}")
                for view in frame["views"]:
                    source = sprite_root / view["file"]
                    if source.stat().st_size != view["exportBytes"]:
                        raise ValueError(f"Incorrect preview length {source}")
                    entries[s].append((view["file"], source))
            for name, files, size in zip(obj["segments"], entries, obj["segmentBytes"], strict=True):
                write_bundle(stage / name, files, size)
        preview.update(format=FORMAT, version=4, streamIdentity="placement", renderingApproximation="ReRF-sized segment transfer with nearest-yaw PNG display",
                       nativeCatalogSha256=hashlib.sha256((field_root / "catalog.json").read_bytes()).hexdigest())
        manifest = stage / "catalog.json"
        manifest.write_text(json.dumps(preview, separators=(",", ":")) + "\n")
        for path in sorted(stage.glob("*/*")):
            target = output / path.relative_to(stage)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, target)
        current = output / manifest.name
        if current.is_file():
            # Standalone broadcasts pin the exact catalog the headset received.
            previous = current.read_bytes()
            archive = output / "catalogs"
            archive.mkdir(exist_ok=True)
            snapshot = stage / "previous.json"
            snapshot.write_bytes(previous)
            os.replace(snapshot, archive / (hashlib.sha256(previous).hexdigest() + ".json"))
        os.replace(manifest, current)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("sprites", "fields", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    build(a.sprites, a.fields, a.output)
