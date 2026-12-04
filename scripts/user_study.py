#!/usr/bin/env python3
"""Blinded, counterbalanced user study across four systems and two traces.

One Node server and one uninterrupted headset session cover the whole study.
Node re-reads system/Server/quest-launch.json on every A press, so each trial is
set up entirely from the host: the participant keeps the headset on and only ever
presses A.

Per trial this driver
  1. points quest-launch.json at that condition's pipeline and media port,
  2. starts that condition's media server (mesh needs none - Node serves it),
  3. arms the trace shaper, which starts its clock on the next broadcast,
  4. waits for the A press, run completion, and the Quest questionnaire, then
  5. records condition -> broadcastId and archives the logs that would otherwise
     be overwritten by the next trial.

The default plan contains one complete four-method x three-scene block for each
of nuwave 0-20 s and nuwins 60-80 s: 24 trials in total. Network-block order
is counterbalanced by participant number and is not shown in the Quest UI.

Why the shaper is re-armed every trial instead of left running: it starts the
trace clock when a NEW broadcast appears and then plays the trace once
(quest-trace-player.js waitForNextBroadcast). A single instance spanning several
trials would drop each condition at a different point in the trace, so the
conditions would not be comparable. Re-arming gives every condition the same
requested trace window. The final rate is held if playback takes longer than
the nominal 20 seconds, so a slow trial never becomes accidentally unshaped.

Looping shorter content is free. Every baseline resolves media through
ObjectSequence.source_frame(), which wraps at that object's source frame count,
and the mesh pipeline wraps per object in config.segment_start_frame(). A 20 s
trial therefore plays one complete corpus cycle for all four systems; only the
per-condition frame budget has to be set, which this driver does.

Each scene declares its object subset, skybox, and baseline quality caps below.
The same scene contract is sent to Node, the Quest, and every baseline so all
four methods render exactly the same content.

Run:
  python scripts/user_study.py --participant p03 --quest-ip 192.0.2.2
  python scripts/user_study.py --participant p03 --dry-run
  python scripts/user_study.py --participant scale01 --scalability --dry-run
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vstream.object_instances import repeated_instances

QUEST_LAUNCH = Path(os.environ.get("VS4D_QUEST_LAUNCH") or REPO_ROOT / "system/Server/quest-launch.json")
TRACE_PLAYER = REPO_ROOT / "system/Server/quest-trace-player.js"
DEFAULT_TRACES = (
    REPO_ROOT / "system/Client/traces/nuwave-0-20.csv",
    REPO_ROOT / "system/Client/traces/nuwins-60-80.csv",
)
# Retained as a convenience for callers that need one representative trace.
DEFAULT_TRACE = DEFAULT_TRACES[0]
GOOD_WIFI_TRACE = REPO_ROOT / "system/Client/traces/good-wifi.csv"
# The dedicated ablation protocol uses one measured 5G window so every
# component comparison sees the exact same capacity trajectory.
FIVE_G_TRACE = REPO_ROOT / "system/Client/traces/nuwave-0-20.csv"
GTAVI_DATA = Path(os.environ.get("VS4D_DATASETS_ROOT", REPO_ROOT / "datasets"))
DEFAULT_DATASET_ROOT = GTAVI_DATA / "ORBIT_datasets_rgbd"
DEFAULT_PREPARED_DIR = GTAVI_DATA / "ORBIT_vivo_tiles"

# Condition ids are the pipeline names Node accepts, so what the driver writes
# into quest-launch.json is exactly what gets recorded in each run.json.
CONDITIONS = ("mesh", "nava", "livo", "vivo")
MESH_CONDITIONS = ("mesh", "meshreduce")
VISUAL_BASELINE_CONDITIONS = ("vega", "nevo")
ABLATION_VARIANTS = (
    "full",
    "no-gt-adaptation",
    "no-global-allocation",
    "no-object-scheduling",
    "no-fast-switching",
    "no-frame-buffer",
)
TEST_PARTICIPANT_ID = "test"
NAVA_TEST_PARTICIPANT_ID = "test-nava"
DISPLAY_NAMES = {
    "meshreduce": "MeshReduce (adapted)", "mesh": "ours (mesh)", "livo": "LiVo", "nava": "NAVA", "vivo": "ViVo",
    "vega": "Vega", "nevo": "NeVo",
    "full": "full system",
    "no-gt-adaptation": "no G/T adaptation",
    "no-global-allocation": "no global allocation",
    "no-object-scheduling": "no object scheduling",
    "no-fast-switching": "no fast switching",
    "no-frame-buffer": "no frame buffer",
}
# Participants hear a position label, never a system name. The operator sees both.
BLIND_LABELS = "ABCDEFGH"
STUDY_SCHEMA_VERSION = 9
STUDY_PROTOCOL_VERSION = "vs4d-four-method-three-scene-two-trace-v7-artifact-top2"
ABLATION_PROTOCOL_VERSION = "vs4d-mesh-ablation-six-condition-nine-object-5g-v1"
VISUAL_STREAMING_PROTOCOL_VERSION = (
    "vs4d-vega-nevo-fixed-quality-three-scene-two-trace-v3-p00-scene-replay")
QUESTIONNAIRE_ARTIFACT_SELECTION_LIMIT = 2


GTAVI_PROTOCOL_VERSION = "gtavi-uma-60-frame-v1"


def protocol_version(condition: str, ablation_variant: str = "", scene_key: str = "") -> str:
    if scene_key.startswith("gtavi-"):
        return GTAVI_PROTOCOL_VERSION
    if ablation_variant:
        return ABLATION_PROTOCOL_VERSION
    return (VISUAL_STREAMING_PROTOCOL_VERSION
            if condition in VISUAL_BASELINE_CONDITIONS
            else STUDY_PROTOCOL_VERSION)


def ablation_policy(variant: str, condition: str = "mesh") -> dict[str, object]:
    if variant and variant not in ABLATION_VARIANTS:
        raise ValueError(f"unknown ablation variant {variant!r}")
    return {
        "ablationVariant": variant,
        "geometryTextureAdaptationEnabled": variant != "no-gt-adaptation",
        "globalAllocationEnabled": condition != "meshreduce" and variant != "no-global-allocation",
        "objectSchedulingEnabled": variant != "no-object-scheduling",
        "fastSwitchingEnabled": variant != "no-fast-switching",
        "frameBufferEnabled": variant != "no-frame-buffer",
    }

# Only experiment knobs are retained. Endpoint, credential, host, IP, path,
# and secret-bearing variables are deliberately excluded from study records.
PRIVATE_ENV_FRAGMENTS = (
    "HOST", "IP", "URL", "TOKEN", "SECRET", "PASSWORD", "KEY",
    "ROOT", "PATH", "DIR",
)
IPV4_TEXT = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")


def participant_characteristics(args: argparse.Namespace) -> dict:
    return {
        "ageRange": args.age_range,
        "vrExperience": args.vr_experience,
        "visionCorrection": args.vision_correction,
        "colorVisionDifference": args.color_vision,
        "dominantHand": args.dominant_hand,
        "motionSicknessSusceptibility": args.motion_sickness,
    }


@dataclass(frozen=True)
class StudyScene:
    key: str
    label: str
    objects: tuple[str, ...]
    skybox: str
    livo_quality_cap: str
    nava_quality_cap: str


# The caps deliberately become more restrictive as object count rises. They
# bound aggregate client decoding/rendering load while preserving more quality
# in the sparse scene.
SCENES = (
    StudyScene(
        "three", "3 objects", ("UMA0", "thomas", "basketball"),
        "Kloppenheim Night", "level_3", "level_2"),
    StudyScene(
        "six", "6 objects",
        ("UMA0", "thomas", "basketball", "UMA1", "UMA2", "dancer"),
        "Moonlit Golf", "level_4", "level_2"),
    StudyScene(
        "nine", "9 objects",
        ("UMA0", "thomas", "basketball", "UMA1", "UMA2", "dancer",
         "UMA3", "UMA4", "mitch"),
        "Evening Field", "level_4", "level_2"),
)

# Objective scalability sweep for the mesh system. The first cycle follows the
# existing nine-object scene; later cycles create unique logical instances that
# point back to those same catalogue assets and Quest geometry-cache entries.
# Keeping the first-cycle order identical to the normal 3/6/9 study also makes
# those counts directly comparable with the existing results.
GTAVI_EXPORT = REPO_ROOT / "results/gtavi-quest"
_GTAVI_STAGE = tuple(f"UMA{i}" for i in range(5))
_GTAVI_OFFSTAGE = tuple(f"{name}_offstage" for name in _GTAVI_STAGE)
GTAVI_SCENES = {
    size: StudyScene(f"gtavi-{size}", f"GTAVI {size} objects", names, template.skybox,
                     "level_1", template.nava_quality_cap)
    for size, names, template in (
        (3, _GTAVI_STAGE[:3], SCENES[0]),
        (6, _GTAVI_STAGE[:3] + _GTAVI_OFFSTAGE[:3], SCENES[1]),
        (9, _GTAVI_STAGE + _GTAVI_OFFSTAGE[:4], SCENES[2]),
        (10, _GTAVI_STAGE + _GTAVI_OFFSTAGE, SCENES[2]),
    )
}

SCALABILITY_OBJECTS = SCENES[-1].objects


def scalability_scenes(max_objects: int = len(SCALABILITY_OBJECTS)) -> tuple[StudyScene, ...]:
    instances = repeated_instances(SCALABILITY_OBJECTS, max_objects)
    return tuple(
        StudyScene(
            f"scale-{count}", f"{count} object{'s' if count != 1 else ''}",
            instances[:count], SCENES[-1].skybox,
            SCENES[-1].livo_quality_cap, SCENES[-1].nava_quality_cap,
        )
        for count in range(1, max_objects + 1)
    )


SCALABILITY_SCENES = scalability_scenes()


# ---------------------------------------------------------------------------
# Design
# ---------------------------------------------------------------------------
def williams_square(n: int) -> tuple[tuple[int, ...], ...]:
    """Williams sequences: n rows for even n, 2n (including reversals) for odd n."""
    if n < 2:
        raise ValueError("a Latin square needs at least two conditions")
    base = [j // 2 if j % 2 == 0 else n - 1 - j // 2 for j in range(n)]
    rows = tuple(tuple((value + row) % n for value in base) for row in range(n))
    if n % 2:
        return rows + tuple(row[::-1] for row in rows)
    return rows


def participant_index(label: str, explicit: int | None) -> int:
    """Which row of the square this participant runs.

    Taken from the trailing digits of the label (p03 -> 3) so the assignment is
    reproducible from the id alone and stays stable if the study is resumed.
    """
    if explicit is not None:
        return int(explicit)
    if label.casefold() in (TEST_PARTICIPANT_ID, NAVA_TEST_PARTICIPANT_ID):
        return 0
    digits = "".join(c for c in label if c.isdigit())
    if not digits:
        raise ValueError(
            f"cannot derive a design row from {label!r}: end the participant id "
            "with a number (p03) or pass --participant-index")
    return int(digits)


@dataclass(frozen=True)
class Trial:
    index: int              # 1-based position in this participant's session
    blind_label: str        # what the participant is told
    condition: str          # pipeline name
    scene: StudyScene
    directory: Path
    trace: Path = DEFAULT_TRACE
    trace_block: int = 1
    ablation_variant: str = ""

    @property
    def display(self) -> str:
        key = self.ablation_variant or self.condition
        return DISPLAY_NAMES.get(key, key)

    @property
    def scene_number(self) -> int:
        return int("".join(value for value in self.blind_label if value.isdigit()))

    @property
    def method_label(self) -> str:
        return "".join(value for value in self.blind_label if value.isalpha())


def ordered_traces(traces: tuple[Path, ...], index: int) -> tuple[Path, ...]:
    """Counterbalance which anonymous network condition is experienced first."""
    if not traces:
        raise ValueError("the study needs at least one network trace")
    offset = index % len(traces)
    return traces[offset:] + traces[:offset]


def build_plan(participant: str, index: int, conditions: tuple[str, ...],
               study_root: Path,
               scenes: tuple[StudyScene, ...] = SCENES,
               traces: tuple[Path, ...] = DEFAULT_TRACES) -> tuple[Trial, ...]:
    if not conditions:
        raise ValueError("the study needs at least one condition")
    square = ((0,),) if len(conditions) == 1 else williams_square(len(conditions))
    trials: list[Trial] = []
    for trace_offset, trace in enumerate(ordered_traces(traces, index)):
        trace_block = trace_offset + 1
        # Use the trace's stable input position for method-order rotation, not
        # its presentation block. Otherwise counterbalancing trace order would
        # accidentally confound each named trace with only half the Williams
        # rows across participants.
        trace_design_index = traces.index(trace)
        for scene_index, scene in enumerate(scenes):
            # Rotate the Williams row between scenes and network blocks so a
            # participant does not learn one fixed A-D method mapping. Mesh is
            # the reference system and must never establish the first-exposure
            # anchor for any scene/trace combination.
            row = list(square[
                (index + scene_index + trace_design_index) % len(square)])
            reference_condition = ("full"
                                   if set(conditions) == set(ABLATION_VARIANTS)
                                   else "mesh")
            if len(row) > 1 and conditions[row[0]] == reference_condition:
                mesh = row.pop(0)
                target = 1 + ((index // len(square) + scene_index
                               + trace_design_index) % len(row))
                row.insert(target, mesh)
            for position, value in enumerate(row):
                trial_index = len(trials) + 1
                design_condition = conditions[value]
                ablation_variant = (design_condition
                                    if design_condition in ABLATION_VARIANTS else "")
                condition = "mesh" if ablation_variant else design_condition
                trials.append(Trial(
                    trial_index,
                    f"{scene_index + 1}{BLIND_LABELS[position]}",
                    condition,
                    scene,
                    study_root / participant
                    / f"network{trace_block}-{trace.stem}"
                    / f"scene{scene_index + 1}-{scene.key}"
                    / f"trial{trial_index:02d}-{design_condition}",
                    trace,
                    trace_block,
                    ablation_variant,
                ))
    return tuple(trials)


# ---------------------------------------------------------------------------
# Host plumbing
# ---------------------------------------------------------------------------
def http_json(url: str, timeout: float = 5.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def trace_duration_seconds(path: Path) -> float:
    with path.open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("time")]
    if not rows:
        raise ValueError(f"{path} has no trace points")
    return float(rows[-1]["time"])


def lowest_level_manifest(dataset_root: Path) -> Path:
    """The highest-quality level's manifest, as OrbitPointCloudLadder ranks it."""
    levels = sorted((p for p in dataset_root.glob("level_*") if p.is_dir()),
                    key=lambda p: int(p.name.split("_")[-1]))
    if not levels:
        raise FileNotFoundError(f"no level_* directories under {dataset_root}")
    return levels[0] / "manifest.json"


def write_launch_profile(pipeline: str, port: int, extra: dict) -> None:
    """Point Node's launch profile at one condition, preserving every other key.

    Written atomically because Node reads this file on the Quest's A press; a
    half-written file would abort the trial with a JSON parse error.
    """
    profile = json.loads(QUEST_LAUNCH.read_text(encoding="utf-8"))
    profile.update(extra)
    profile["pipeline"] = pipeline
    profile["baselinePort"] = int(port)
    # A shaped trial must adapt to delivered goodput; fixed-probe mode would let
    # the client keep spending a stale pre-trace estimate.
    profile["fullBandwidthMode"] = False
    temporary = QUEST_LAUNCH.with_suffix(".json.study-tmp")
    temporary.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    temporary.replace(QUEST_LAUNCH)


def set_study_ready(ready: bool) -> None:
    """Atomically publish whether the next A press may start a trial."""
    profile = json.loads(QUEST_LAUNCH.read_text(encoding="utf-8"))
    profile["studyReady"] = bool(ready)
    temporary = QUEST_LAUNCH.with_suffix(".json.study-tmp")
    temporary.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    temporary.replace(QUEST_LAUNCH)


def wait_for_marker(log: Path, marker: str, process: subprocess.Popen,
                    timeout: float, what: str) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if log.is_file() and marker in log.read_text(errors="replace"):
            return
        if process.poll() is not None:
            raise RuntimeError(
                f"{what} exited with code {process.returncode} before it was "
                f"ready; see {log}")
        time.sleep(0.2)
    raise TimeoutError(f"{what} did not report {marker!r} within {timeout:.0f}s; "
                       f"see {log}")


def marker_appeared(log: Path, marker: str, timeout: float) -> bool:
    """Like wait_for_marker, but for a check that must not abort the trial."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if log.is_file() and marker in log.read_text(errors="replace"):
            return True
        time.sleep(0.2)
    return False


def spawn(command: list[str], log: Path) -> subprocess.Popen:
    log.parent.mkdir(parents=True, exist_ok=True)
    handle = log.open("w", encoding="utf-8")
    # stdin is closed so nothing in the chain can block the study waiting on a
    # prompt (a sudo password in particular) with its output redirected away.
    return subprocess.Popen(command, cwd=REPO_ROOT, stdin=subprocess.DEVNULL,
                            stdout=handle, stderr=subprocess.STDOUT)


def spawn_trace_player(trace: Path, quest_ip: str, node_url: str, log: Path) -> subprocess.Popen:
    return spawn(["sudo", "-n", "node", str(TRACE_PLAYER),
                  "--quest-ip", quest_ip, "--wait-for-broadcast",
                  "--node-url", node_url, "--hold", str(trace)], log)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=4096)
def _sha256_immutable_file(filename: str, size: int, mtime_ns: int) -> str:
    """Avoid rehashing shared visual assets in every scene/trace trial."""
    del size, mtime_ns
    return sha256_file(Path(filename))


def cached_sha256_file(path: Path) -> str:
    resolved = path.resolve()
    stat = resolved.stat()
    return _sha256_immutable_file(
        str(resolved), int(stat.st_size), int(stat.st_mtime_ns))


def write_visual_asset_manifest(trial: Trial, args: argparse.Namespace) -> Path | None:
    """Snapshot and hash the exact packet-free assets used by Vega/NeVo."""
    if trial.condition not in VISUAL_BASELINE_CONDITIONS:
        return None
    source_root = (args.vega_quest_dir if trial.condition == "vega"
                   else args.nevo_quest_dir).resolve()
    catalog_path = source_root / "catalog.json"
    if not catalog_path.is_file():
        raise FileNotFoundError(f"missing {trial.condition} Quest catalog: {catalog_path}")
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    expected_formats = {f"vs4d-{trial.condition}-quest"}
    if trial.condition == "vega":
        expected_formats.add("vs4d-vega-neural-quest")
    else:
        expected_formats.update(("vs4d-nevo-rerf-quest", "vs4d-nevo-rerf-proxy"))
    if catalog.get("format") not in expected_formats:
        raise ValueError(
            f"{catalog_path} has format {catalog.get('format')!r}, expected one of "
            + ", ".join(sorted(expected_formats)))
    indexed = {str(value.get("name")): value for value in catalog.get("objects") or []}
    missing = set(trial.scene.objects) - set(indexed)
    if missing:
        raise ValueError(
            f"{catalog_path} lacks scene objects: {', '.join(sorted(missing))}")

    media = trial.directory / "media"
    media.mkdir(parents=True, exist_ok=True)
    catalog_snapshot = media / "quest_catalog.json"
    shutil.copy2(catalog_path, catalog_snapshot)
    assets = []
    models = []
    for name in trial.scene.objects:
        obj = indexed[name]
        if obj.get("model"):
            relative = Path(str(obj["model"]))
            model = (source_root / relative).resolve()
            try:
                model.relative_to(source_root)
            except ValueError as error:
                raise ValueError(f"model escapes Quest root: {relative}") from error
            if not model.is_file():
                raise FileNotFoundError(f"missing {trial.condition} Quest model: {model}")
            models.append({"object": name, "objectId": obj.get("objectId"),
                           "path": relative.as_posix(), "bytes": model.stat().st_size,
                           "sha256": cached_sha256_file(model)})
        if catalog["format"] == "vs4d-nevo-rerf-proxy":
            for segment, size in zip(obj["segments"], obj["segmentBytes"], strict=True):
                path = (source_root / segment).resolve()
                if not path.is_relative_to(source_root) or path.stat().st_size != size:
                    raise ValueError(f"Invalid ReRF display bundle {segment}")
                assets.append(dict(object=name, path=segment, bytes=size,
                                   sha256=cached_sha256_file(path)))
            continue
        for frame in obj.get("frames") or []:
            variants = frame.get("views") or [frame]
            for variant in variants:
                relative = Path(str(variant["file"]))
                asset = (source_root / relative).resolve()
                try:
                    asset.relative_to(source_root)
                except ValueError as error:
                    raise ValueError(f"asset escapes Quest root: {relative}") from error
                if not asset.is_file():
                    raise FileNotFoundError(f"missing {trial.condition} Quest asset: {asset}")
                stat = asset.stat()
                entry = {
                    "object": name,
                    "objectId": obj.get("objectId"),
                    "frame": int(frame["frame"]),
                    "path": relative.as_posix(),
                    "bytes": int(stat.st_size),
                    "sha256": cached_sha256_file(asset),
                    "encodedBytes": int(frame.get("encodedBytes") or 0),
                    "exportBytes": int(variant.get("exportBytes") or stat.st_size),
                }
                if catalog.get("format") == "vs4d-nevo-rerf-quest":
                    entry.update(offset=int(frame["offset"]), exportBytes=int(frame["encodedBytes"]))
                if "view" in variant:
                    entry["view"] = int(variant["view"])
                    entry["yawDegrees"] = float(variant.get("yawDegrees") or 0)
                assets.append(entry)
    destination = media / "visual_asset_manifest.json"
    destination.write_text(json.dumps({
        "schemaVersion": 1,
        "pipeline": trial.condition,
        "storagePolicy": "external-content-addressed-visual-assets",
        "sourceRoot": str(source_root),
        "catalog": {
            "path": "quest_catalog.json",
            "bytes": catalog_snapshot.stat().st_size,
            "sha256": cached_sha256_file(catalog_snapshot),
        },
        "objects": list(trial.scene.objects),
        "frameCount": int(catalog.get("frameCount") or 0),
        "models": models,
        "assets": assets,
    }, indent=2) + "\n", encoding="utf-8")
    return destination


def repository_revision() -> dict:
    def git(*arguments: str) -> str:
        completed = subprocess.run(
            ["git", *arguments], cwd=REPO_ROOT, check=False,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        return completed.stdout.strip() if completed.returncode == 0 else ""

    return {
        "commit": git("rev-parse", "HEAD") or None,
        "dirty": bool(git("status", "--porcelain")),
    }


def safe_study_environment() -> dict[str, str]:
    return {
        key: value for key, value in sorted(os.environ.items())
        if key.startswith("VS4D_")
        and not any(fragment in key for fragment in PRIVATE_ENV_FRAGMENTS)
    }


def write_trial_metadata(trial: Trial, args: argparse.Namespace,
                         broadcast_id: str = "", ended_by: str = "",
                         livo_package: Path | None = None,
                         trajectory_source_id: str = "") -> Path:
    """Write the privacy-safe join key and immutable replay contract.

    No endpoint, IP, controller input, birth date, name, or device identifier is
    accepted by this schema. Head pose remains in the viewport log because it
    is an input to culling/representation selection and is required for replay.
    """
    trace = trial.trace.resolve()
    try:
        dataset_manifest = lowest_level_manifest(livo_package.parent if trial.condition == "livo" and getattr(args, "gtavi_sizes", None) is not None else args.dataset_root)
    except FileNotFoundError:
        dataset_manifest = None
    catalog = args.prepared_dir / "catalog.json"
    package_manifest = livo_package / "manifest.json" if livo_package else None
    visual_asset_manifest = write_visual_asset_manifest(trial, args)
    visual_catalog = (trial.directory / "media" / "quest_catalog.json"
                      if visual_asset_manifest is not None else None)
    trajectory_snapshot = trial.directory / "media" / "offline_trajectory.json"
    trajectory_source = trial.directory / "media" / "offline_trajectory_source.json"
    trajectory_source_csv = trial.directory / "media" / "offline_trajectory_source.csv"
    data_sources = {}
    for label, path in (
        ("datasetManifest", dataset_manifest),
        ("preparedCatalog", catalog if trial.condition in ("nava", "vivo") else None),
        ("livoPackageManifest", package_manifest if trial.condition == "livo" else None),
        ("vegaQuestCatalog", visual_catalog
         if trial.condition == "vega" else None),
        ("nevoQuestCatalog", visual_catalog
         if trial.condition == "nevo" else None),
        ("visualAssetManifest", visual_asset_manifest),
        ("offlineTrajectory", trajectory_snapshot
         if trajectory_source_id else None),
        ("offlineTrajectorySource", trajectory_source
         if trajectory_source_id else None),
        ("offlineTrajectorySourceViewport", trajectory_source_csv
         if trajectory_source_id else None),
    ):
        if path is not None and path.is_file():
            data_sources[label] = {
                "filename": path.name,
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            try:
                data_sources[label]["trialRelativePath"] = path.relative_to(
                    trial.directory).as_posix()
            except ValueError:
                pass
    payload = {
        "schemaVersion": STUDY_SCHEMA_VERSION,
        "protocolVersion": protocol_version(
            trial.condition, trial.ablation_variant, trial.scene.key),
        "participantId": args.participant,
        "participantCharacteristics": participant_characteristics(args),
        "trialIndex": trial.index,
        "totalTrials": args.trials,
        "networkTraceBlock": trial.trace_block,
        "blindLabel": trial.blind_label,
        "methodLabel": trial.method_label,
        "condition": trial.condition,
        "ablationVariant": trial.ablation_variant or None,
        "ablationPolicy": ablation_policy(trial.ablation_variant, trial.condition),
        "scene": trial.scene.label,
        "sceneNumber": trial.scene_number,
        "objects": list(trial.scene.objects),
        "skybox": trial.scene.skybox,
        "livoQualityCap": (trial.scene.livo_quality_cap
                           if trial.condition == "livo" else None),
        "navaQualityCap": (trial.scene.nava_quality_cap
                           if trial.condition == "nava" else None),
        "bandwidthEstimationMode": (
            "ground-truth-trace"
            if trial.condition == "mesh" and args.mesh_ground_truth_bandwidth
            else "causal-goodput" if trial.condition in MESH_CONDITIONS else "native-baseline"),
        "sessionMode": ("visual-baseline-streaming"
                        if trial.condition in VISUAL_BASELINE_CONDITIONS
                        else "scalability-benchmark" if args.scalability
                        else "offline-benchmark" if args.offline_benchmark
                        else "ablation-user-study" if args.ablation_study
                        else "user-study"),
        "scalabilityMode": bool(args.scalability),
        "questionnaireRequired": not args.offline_benchmark,
        "packetCaptureStored": bool(
            args.offline_benchmark
            and trial.condition not in (*MESH_CONDITIONS, *VISUAL_BASELINE_CONDITIONS)),
        "replayPolicy": (
            ("scene-relative-trajectory-plus-verified-portable-assets-" if trial.scene.key.startswith("gtavi-")
             else "p00-scene-relative-trajectory-plus-verified-portable-assets-") +
            "plus-presentation-logs"
            if (trial.condition in VISUAL_BASELINE_CONDITIONS
                and trajectory_source_id)
            else "verified-portable-assets-plus-presentation-logs"
            if trial.condition in VISUAL_BASELINE_CONDITIONS
            else "packet-capture-plus-selection-logs"
            if args.offline_benchmark and trial.condition not in MESH_CONDITIONS
            else "selection-logs-plus-server-datasets"),
        "questionnaireArtifactSelectionLimit": QUESTIONNAIRE_ARTIFACT_SELECTION_LIMIT,
        "plannedDurationSeconds": args.seconds,
        "fps": args.fps,
        "broadcastId": broadcast_id or None,
        "completionStatus": ended_by or None,
        "offlineTrajectoryBroadcastId": trajectory_source_id or None,
        "offlineTrajectorySourceParticipant": (
            getattr(args, "offline_trajectory_participant", "") or None),
        "networkTrace": {
            "filename": trace.name,
            "sha256": sha256_file(trace),
            "durationSeconds": trace_duration_seconds(trace),
        },
        "dataSources": data_sources,
        "repository": repository_revision(),
        "runtime": {
            "pythonVersion": platform.python_version(),
            "platform": platform.system(),
            "architecture": platform.machine(),
        },
        "studyEnvironment": safe_study_environment(),
        "privacy": {
            "pseudonymousParticipantOnly": True,
            "storesRawIpAddresses": False,
            "storesControllerTrajectories": False,
            "storesNamesOrBirthDates": False,
            "headPoseStoredForSelectionReplay": True,
        },
    }
    destination = trial.directory / "trial_metadata.json"
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return destination


def stop(process: subprocess.Popen | None, *, signal_number: int = signal.SIGINT,
         grace: float = 10.0, pattern: str | None = None) -> None:
    """Signal a child and wait; escalate through sudo for root children.

    The shaper runs under sudo and owns the interface's root qdisc, so it must
    get SIGINT and be given time to remove it. sudo relays the signal, but if the
    relay is missed the qdisc would outlive the study and shape everything after
    it, hence the pkill fallback.
    """
    if process is None or process.poll() is not None:
        return
    process.send_signal(signal_number)
    try:
        process.wait(timeout=grace)
        return
    except subprocess.TimeoutExpired:
        pass
    if pattern:
        subprocess.run(["sudo", "-n", "pkill", "-INT", "-f", pattern], check=False)
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        process.kill()
        print(f"WARNING: had to kill {process.args[0]}; check that no tc qdisc "
              "was left installed (tc qdisc show)")


def cache_sudo(dry_run: bool) -> threading.Event | None:
    """Cache sudo credentials once, then keep them warm for the whole session.

    The shaper needs root every trial. Without this the study would stop for a
    password prompt somewhere in the middle, with the participant waiting.
    """
    if dry_run:
        return None
    if subprocess.run(["sudo", "-n", "true"], check=False).returncode != 0:
        print("The trace shaper needs root. Enter your sudo password once:")
        if subprocess.run(["sudo", "-v"], check=False).returncode != 0:
            raise SystemExit("sudo authentication failed")
    done = threading.Event()

    def keepalive() -> None:
        while not done.wait(60.0):
            subprocess.run(["sudo", "-n", "-v"], check=False)

    threading.Thread(target=keepalive, daemon=True).start()
    return done


# ---------------------------------------------------------------------------
# Media servers
# ---------------------------------------------------------------------------
def media_command(condition: str, args: argparse.Namespace, trial: Trial,
                  frames: int, abr_mbps: float,
                  livo_package: Path | None) -> list[str]:
    """Command line for one condition's media server, or [] for mesh."""
    return quest_media_command(condition, args, trial.scene, trial.directory / "media",
                              frames, abr_mbps, livo_package,
                              loop_livo=getattr(args, "gtavi_sizes", None) is not None,
                              save_packets=getattr(args, "offline_benchmark", False))


def quest_media_command(condition: str, args: argparse.Namespace, scene: StudyScene,
                       media_dir: Path, frames: int, abr_mbps: float,
                       livo_package: Path | None, *, loop_livo: bool,
                       save_packets: bool = False) -> list[str]:
    """Build the selected Quest pipeline's media server command."""
    if condition in MESH_CONDITIONS:
        return []
    if condition in VISUAL_BASELINE_CONDITIONS:
        media_root = (args.vega_quest_dir if condition == "vega"
                      else args.nevo_quest_dir)
        return [args.python, "-u", "-m", "http.server",
                str(args.baseline_port), "--bind", "0.0.0.0",
                "--directory", str(media_root)]
    # -u because the servers' stdout is a file here, not a terminal. ViVo and
    # NAVA print their "listening on" line and their per-second progress without
    # flushing, so a block-buffered stream would hide the readiness marker this
    # driver waits for until the process exited.
    if condition == "livo":
        if livo_package is None:
            raise ValueError("a LiVo trial needs a package")
        # LiVo's run length is baked into its package (segment_count), so the
        # trial duration is set by ensure_livo_package, not on this line.
        command = [args.python, "-u", "-m", "baselines.LiVo.orbitlivo.server",
                   "--package-dir", str(livo_package),
                   "--port", str(args.baseline_port),
                   "--objects", *scene.objects,
                   "--quest-quality-cap", scene.livo_quality_cap]
        if loop_livo:
            command.extend(["--frames", str(frames), "--prepared-only"])
        if save_packets:
            command.append("--save-packets")
        return command
    module = ("baselines.ViVo.orbitvivo.server" if condition == "vivo"
              else "baselines.NAVA.orbitnava.server")
    command = [args.python, "-u", "-m", module,
               "--dataset-root", str(args.dataset_root),
               "--prepared-dir", str(args.prepared_dir),
               "--output-dir", str(media_dir),
               "--port", str(args.baseline_port),
               "--fps", str(args.fps),
               "--frames", str(frames),
               "--bandwidth-mbps", str(abr_mbps),
               "--objects", *scene.objects]
    if condition == "nava":
        command += ["--algorithm", args.nava_algorithm,
                    "--quality-cap", scene.nava_quality_cap]
    if save_packets:
        command.append("--save-packets")
    return command


def ensure_livo_package(args: argparse.Namespace, frames: int,
                        abr_mbps: float, study_root: Path) -> Path:
    """A LiVo package whose indexed length matches the trial length.

    LiVo reads start_frame/frames/segment_frames from its package rather than
    from the command line, so the trial duration is fixed at prepare time. This
    is only an index over the RGB-D corpus (no media is produced), so rebuilding
    it when the duration changes costs about a second.
    """
    package = Path(args.livo_package) if args.livo_package else (
        study_root / f"livo-package-{args.seconds:g}s")
    manifest = package / "manifest.json"
    if manifest.is_file():
        existing = json.loads(manifest.read_text(encoding="utf-8"))
        expected_frames = 60 if getattr(args, "gtavi_sizes", None) is not None else frames
        if (int(existing.get("frames", 0)) == expected_frames
                and int(existing.get("segment_frames", 0)) == args.livo_segment_frames):
            return package
        if args.livo_package:
            raise SystemExit(
                f"{manifest} indexes {existing.get('frames')} frames at "
                f"{existing.get('segment_frames')} per segment, but a "
                f"{args.seconds:g}s trial needs {frames} at "
                f"{args.livo_segment_frames}. Re-run its prepare step or drop "
                "--livo-package to let the driver build a study-owned package.")
    elif args.livo_package:
        # prepare --overwrite deletes its output directory, so it is only ever
        # pointed at a path this driver owns.
        raise SystemExit(
            f"{manifest} does not exist. Prepare that package yourself, or drop "
            "--livo-package and let the driver build a study-owned one.")
    print(f"[study] indexing a {args.seconds:g}s LiVo package at {package}")
    subprocess.run(
        [args.python, "-m", "baselines.LiVo.orbitlivo.prepare",
         "--dataset-root", str(args.dataset_root),
         "--output-dir", str(package),
         "--frames", str(frames),
         "--segment-frames", str(args.livo_segment_frames),
         "--bandwidth-mbps", str(abr_mbps),
         "--overwrite"],
        cwd=REPO_ROOT, check=True)
    return package


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------
def preflight(args: argparse.Namespace, conditions: tuple[str, ...],
              scenes: tuple[StudyScene, ...],
              livo_package: Path | None) -> dict:
    """Fail before the participant arrives, not between trials."""
    problems: list[str] = []
    try:
        health = http_json(f"{args.node_url}/api/health")
    except (urllib.error.URLError, OSError) as error:
        raise SystemExit(f"Node is not reachable at {args.node_url}: {error}. "
                         "Start it first; one Node serves the whole study.")
    stream = health.get("streamConfig") or {}
    mesh_seconds = float(stream.get("totalSegments", 0)) * float(
        stream.get("segmentDuration", 0))
    if set(MESH_CONDITIONS).intersection(conditions) and abs(mesh_seconds - args.seconds) > 0.51:
        problems.append(
            f"Node serves {mesh_seconds:g}s mesh runs "
            f"({stream.get('totalSegments')} x {stream.get('segmentDuration')}s) "
            f"but the trials are {args.seconds:g}s. Node reads this at startup, "
            "so restart it with "
            f"VS4D_TOTAL_SEGMENTS={round(args.seconds / float(stream.get('segmentDuration', 2)))} "
            "to make every condition the same length.")

    results_dir = Path(args.server_results_dir or health.get("resultsDir", ""))
    if not results_dir.is_dir():
        problems.append(
            f"Node's results directory {results_dir} is not visible from here, "
            "so trial completion cannot be detected. Pass --server-results-dir "
            "if Node runs on another machine.")

    for trace in args.traces:
        if not trace.is_file():
            problems.append(f"trace {trace} does not exist")
            continue
        available = trace_duration_seconds(trace)
        if available < args.seconds:
            problems.append(
                f"{trace} covers {available:g}s but the trials are "
                f"{args.seconds:g}s; the tail of its runs would be unshaped")

    if not QUEST_LAUNCH.is_file():
        problems.append(f"{QUEST_LAUNCH} is missing")

    # Check the union here rather than discovering a missing asset mid-session.
    scene = {name for study_scene in scenes for name in study_scene.objects}
    if "meshreduce" in conditions:
        prepared = set(health.get("meshReduceScenes", []))
        for study_scene in scenes:
            key = "+".join(sorted(study_scene.objects))
            if key not in prepared:
                problems.append(f"Publish MeshReduce scene {key} under the Node files root")
    if {"vivo", "nava"} & set(conditions):
        catalog = args.prepared_dir / "catalog.json"
        if not catalog.is_file():
            problems.append(f"prepared ViVo catalog {catalog} is missing")
        else:
            catalog_payload = json.loads(catalog.read_text(encoding="utf-8"))
            prepared = {str(value["name"])
                        for value in catalog_payload["objects"]}
            missing = sorted(scene - prepared)
            if missing:
                problems.append(
                    f"{catalog} has no tiles for {', '.join(missing)}, which "
                    "the study scenes require")
            if "nava" in conditions:
                levels = {str(value["name"])
                          for value in catalog_payload["representations"]}
                missing_caps = sorted(
                    {value.nava_quality_cap for value in scenes} - levels
                )
                if missing_caps:
                    problems.append(
                        f"{catalog} does not index NAVA cap level(s) "
                        f"{', '.join(missing_caps)}")
    if "livo" in conditions and livo_package is not None:
        manifest = livo_package / "manifest.json"
        if manifest.is_file():
            package = json.loads(manifest.read_text(encoding="utf-8"))
            indexed = {str(value["name"]) for value in package["objects"]}
            missing = sorted(scene - indexed)
            if missing:
                problems.append(
                    f"{manifest} does not index {', '.join(missing)}, which "
                    "the study scenes require")
            levels = {str(value["name"]) for value in package["representations"]}
            missing_caps = sorted({value.livo_quality_cap for value in scenes} - levels)
            if missing_caps:
                problems.append(
                    f"{manifest} does not index LiVo cap level(s) "
                    f"{', '.join(missing_caps)}")

    for condition, root in (("vega", args.vega_quest_dir),
                            ("nevo", args.nevo_quest_dir)):
        if condition not in conditions:
            continue
        catalog = root / "catalog.json"
        if not catalog.is_file():
            problems.append(f"{condition} Quest catalog {catalog} is missing")
            continue
        payload = json.loads(catalog.read_text(encoding="utf-8"))
        indexed = {str(value.get("name")) for value in payload.get("objects", [])}
        missing = sorted(scene - indexed)
        if missing:
            problems.append(
                f"{catalog} does not index {', '.join(missing)}, which the "
                "three streaming scenes require")
        expected_frames = 60 if getattr(args, "gtavi_sizes", None) is not None else 30
        if int(payload.get("frameCount", 0)) != expected_frames or int(payload.get("fps", 0)) != 30:
            problems.append(f"{catalog} must contain a {expected_frames}-frame loop at 30 fps")
        if condition == "nevo":
            is_volume = payload.get("format") == "vs4d-nevo-rerf-quest" and payload.get("version") == 3
            is_multiview = payload.get("version") == 2 and int(payload.get("viewCount", 0)) >= 2
            is_proxy = payload.get("format") == "vs4d-nevo-rerf-proxy" and payload.get("version") == 4
            if is_proxy and getattr(args, "gtavi_sizes", None) is not None and payload.get("streamIdentity") != "placement":
                problems.append(f"Rebuild {root} for independent NeVo placement streams")
            if not (is_volume or is_multiview or is_proxy):
                problems.append(f"{catalog} must be a ReRF volume or version-2 multi-view NeVo Quest catalog")

    if problems:
        raise SystemExit("Preflight failed:\n  - " + "\n  - ".join(problems))
    return health


# ---------------------------------------------------------------------------
# Trials
# ---------------------------------------------------------------------------
@dataclass
class TrialResult:
    trial: Trial
    broadcast_id: str = ""
    started_at: str = ""
    ended_at: str = ""
    ended_by: str = ""
    notes: str = ""
    extra: dict = field(default_factory=dict)


def note(result: "TrialResult", text: str, *, label: str = "WARNING") -> None:
    """Add a caveat to a trial without losing an earlier one.

    A trial can be both unshaped and late, and whoever cleans the data needs to
    see both reasons to exclude it.
    """
    result.notes = f"{result.notes}; {text}" if result.notes else text
    print(f"  {label}: {text}")


def wait_for_broadcast(node_url: str, previous: str | None,
                       timeout: float) -> str:
    """Block until the A press creates a new broadcast, and return its id."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        current = http_json(f"{node_url}/api/health").get("currentBroadcastId")
        if current and current != previous:
            return str(current)
        time.sleep(0.25)
    raise TimeoutError(f"no A press within {timeout:.0f}s")


def wait_for_trial_end(results_dir: Path, broadcast_id: str,
                       media: subprocess.Popen | None, deadline: float,
                       questionnaire_timeout: float,
                       grace: float = 20.0,
                       skip_questionnaire: bool = False) -> str:
    """Wait for metrics and then the participant's saved questionnaire.

    The media server exiting is a weaker signal: the Quest still has to drain
    its buffer, compute its summary, and upload it. The host does not prepare
    the next condition until questionnaire.json exists, keeping the current
    method/scene labels stable while the participant answers.
    """
    metrics = results_dir / broadcast_id / "metrics.json"
    questionnaire = results_dir / broadcast_id / "questionnaire.json"
    media_exited_at: float | None = None
    while time.monotonic() < deadline:
        if metrics.is_file():
            break
        # A zero exit means a finite baseline sender transmitted its complete
        # frame budget. The Quest may still need substantial time to drain and
        # present that buffer, especially in the nine-object scene. Only an
        # abnormal sender exit is an early terminal signal.
        if (media is not None and media.poll() is not None
                and media.returncode != 0):
            if media_exited_at is None:
                media_exited_at = time.monotonic()
            elif time.monotonic() - media_exited_at > grace:
                return f"media-server-exit({media.returncode})"
        time.sleep(0.5)
    else:
        return "metrics-timeout"

    if skip_questionnaire:
        return "metrics"

    questionnaire_deadline = time.monotonic() + questionnaire_timeout
    while time.monotonic() < questionnaire_deadline:
        if questionnaire.is_file():
            return "questionnaire"
        time.sleep(0.5)
    return "questionnaire-timeout"


def archive_livo_logs(package: Path, trial: Trial) -> None:
    """Move LiVo's per-run logs out of its package before the next LiVo trial.

    LiVo writes feedback and decisions beside its manifest with fixed names and
    mode "w", so the next run would overwrite this trial's replay evidence.
    User-study runs deliberately do not retain the encoded payload stream;
    offline benchmark runs move the enabled packet capture with these logs.
    """
    destination = trial.directory / "media"
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("client_feedback.jsonl", "server_segments.jsonl", "packets.v4ds"):
        source = package / name
        if source.is_file():
            shutil.move(str(source), str(destination / name))


def archive_broadcast_results(results_dir: Path, broadcast_id: str,
                              trial: Trial) -> Path | None:
    """Make the trial self-contained instead of retaining a fragile pointer."""
    if not broadcast_id:
        return None
    source = results_dir / broadcast_id
    if not source.is_dir():
        return None
    destination = trial.directory / "server"
    if source.resolve() == destination.resolve():
        return destination
    shutil.copytree(source, destination, dirs_exist_ok=True)
    return destination


def redact_trial_ip_addresses(trial: Trial) -> None:
    """Defense in depth for third-party/error logs that may echo an endpoint."""
    text_suffixes = {".log", ".json", ".jsonl", ".csv", ".txt"}
    for path in trial.directory.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in text_suffixes:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        redacted = IPV4_TEXT.sub("[ip-redacted]", text)
        if redacted != text:
            path.write_text(redacted, encoding="utf-8")


def jsonl_rows(path: Path):
    if not path.is_file():
        return
    with path.open(encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid JSONL at {path}:{number}: {error}") from error


def normalize_frame_selections(trial: Trial) -> Path | None:
    """Create one authoritative per-source-frame selection stream.

    Mesh rows describe what was actually presented by the Quest. Baseline rows
    come from the media server because only it knows the final representation
    after exact-byte fitting. Repeated presentation frames remain available in
    server/baseline_frames.jsonl and join through frameId.
    """
    output = trial.directory / "frame_selections.jsonl"
    rows = []
    if trial.condition in MESH_CONDITIONS:
        for frame in jsonl_rows(trial.directory / "server" / "render_frames.jsonl"):
            selections = {}
            for name, value in (frame.get("objects") or {}).items():
                selections[name] = {
                    "representationId": value.get("RepId"),
                    "mediaSegmentId": value.get("MediaSegmentId"),
                    "manifestT": value.get("ManifestT"),
                    "manifestSourceSegment": value.get("ManifestSourceSegment"),
                    "sourceStartNumber": value.get("SourceStartNumber"),
                    "absoluteSourceFrame": value.get("AbsoluteSourceFrame"),
                    "sourceFrame": value.get("SourceFrame"),
                    "playbackFrame": value.get("PlaybackFrame"),
                    "state": value.get("State"),
                    "freezeReason": value.get("FreezeReason"),
                }
            rows.append({
                "schemaVersion": 2,
                "pipeline": trial.condition,
                "frameId": frame.get("sequence"),
                "sourceFrame": frame.get("sourceFrame"),
                "logicalSegmentId": frame.get("logicalSegmentId"),
                "presentationSlot": frame.get("presentationSlot"),
                "presentationSlotsElapsed": frame.get("presentationSlotsElapsed", 1),
                "expectedSourceFrame": frame.get("expectedSourceFrame"),
                "timestampMs": frame.get("timestampMs"),
                "droppedFramesBefore": frame.get("droppedFramesBefore", 0),
                "renderScheduleDroppedFramesBefore": frame.get(
                    "renderScheduleDroppedFramesBefore",
                    frame.get("droppedFramesBefore", 0)),
                "selections": selections,
            })
    elif trial.condition in ("nava", "vivo"):
        for frame in jsonl_rows(trial.directory / "media" / "server_frames.jsonl"):
            selections = {}
            for decision in frame.get("decisions") or []:
                name = decision.get("object") or str(decision.get("object_id"))
                if trial.condition == "nava":
                    selections[name] = {
                        "objectId": decision.get("object_id"),
                        "representationId": decision.get("representation_id"),
                        "pointCount": decision.get("point_count"),
                    }
                else:
                    selections[name] = {
                        "objectId": decision.get("object_id"),
                        "tileRepresentations": decision.get("quality") or {},
                        "transmittedTiles": decision.get("transmitted_tiles"),
                        "pointCount": decision.get("selected_points"),
                        "selectionSource": decision.get("selection_source"),
                    }
            rows.append({
                "schemaVersion": 1,
                "pipeline": trial.condition,
                "frameId": frame.get("frame_id"),
                "segmentId": frame.get("segment_id"),
                "payloadBytes": frame.get("payload_bytes"),
                "selections": selections,
            })
    elif trial.condition == "livo":
        for segment in jsonl_rows(trial.directory / "media" / "server_segments.jsonl"):
            start = int(segment.get("master_start_frame", 0))
            count = int(segment.get("frame_count", 0))
            for offset in range(count):
                selections = {
                    value.get("object") or str(value.get("object_id")): {
                        "objectId": value.get("object_id"),
                        "representationId": value.get("representation_id"),
                        "level": value.get("level"),
                        "viewWidth": value.get("view_width"),
                        "viewHeight": value.get("view_height"),
                        "keptFraction": value.get("kept_fraction"),
                    }
                    for value in segment.get("objects") or []
                }
                rows.append({
                    "schemaVersion": 1,
                    "pipeline": "livo",
                    "frameId": start + offset,
                    "segmentId": segment.get("segment_id"),
                    "frameOffset": offset,
                    "payloadBytes": segment.get("payload_bytes"),
                    "selections": selections,
                })
    elif trial.condition in VISUAL_BASELINE_CONDITIONS:
        representation = ("quantized-anisotropic-3dgs-depth-bin-sorted-v3"
                          if trial.condition == "vega"
                          else "rerf-nearest-yaw-billboard-v2")
        extension = "vgs" if trial.condition == "vega" else "png"
        catalog_path = trial.directory / "media" / "quest_catalog.json"
        paths_by_view = None
        proxy_bundles = {}
        if trial.condition == "nevo" and catalog_path.is_file():
            snapshot = json.loads(catalog_path.read_text())
            if snapshot.get("format") == "vs4d-nevo-rerf-proxy":
                proxy_bundles = {(o["name"], f["frame"]): o["segments"][f["frame"] // snapshot["fps"]]
                                 for o in snapshot["objects"] for f in o["frames"]}
                representation = "rerf-sized-png-display-v4"
            paths_by_view = {
                (obj["name"], entry["frame"], variant["view"]): variant["file"]
                for obj in snapshot["objects"]
                for entry in obj["frames"] for variant in entry.get("views", [])
            }
        for frame in jsonl_rows(trial.directory / "server" / "baseline_frames.jsonl"):
            displayed = frame.get("frameId")
            selected = set(frame.get("viewpointSelectedObjects") or [])
            selected_views = frame.get("viewpointSelectedViews") or {}
            selections = {
                name: {
                    "object": name,
                    "representationId": "rerf-device-volume-v3" if frame.get("rerfOnDevice") else representation,
                    "assetFrame": int(displayed) if displayed is not None else None,
                    **({"assetContainer": proxy_bundles[name, displayed]}
                       if proxy_bundles and name in selected and displayed is not None else {}),
                    **({"assetView": int(selected_views[name])}
                       if trial.condition == "nevo" and name in selected_views else {}),
                    "assetPath": (
                        (frame.get("rerfSegmentFiles") or {}).get(name)
                        if frame.get("rerfOnDevice") else
                        (paths_by_view[name, int(displayed), int(selected_views[name])]
                         if paths_by_view is not None else
                         f"{name}/view_{int(selected_views[name]):02d}/frame_{int(displayed):04d}.{extension}")
                        if (trial.condition == "nevo" and displayed is not None
                            and name in selected and name in selected_views)
                        else f"{name}/frame_{int(displayed):04d}.{extension}"
                        if displayed is not None and name in selected else None),
                    "state": ("presented" if displayed is not None and name in selected
                              else "viewpoint-culled" if name not in selected
                              else "unavailable"),
                }
                for name in trial.scene.objects
            }
            rows.append({
                "schemaVersion": 2,
                "pipeline": trial.condition,
                "frameId": displayed,
                "sourceFrame": displayed,
                "sourceLoopFrame": frame.get("sourceLoopFrame"),
                "displayedSourceLoopFrame": frame.get(
                    "displayedSourceLoopFrame", displayed),
                "logicalSegmentId": frame.get("logicalSegment"),
                "activeLogicalSegmentId": frame.get("activeLogicalSegment"),
                "presentationSlot": frame.get("presentationSlot"),
                "presentationSlotsElapsed": frame.get("presentationSlotsElapsed", 1),
                "expectedSourceFrame": frame.get("expectedSourceFrame"),
                "elapsedMs": frame.get("elapsedMs"),
                "advanced": frame.get("advanced"),
                "repeated": frame.get("repeated"),
                "repeatedPresentationSlots": frame.get("repeatedPresentationSlots", 0),
                "renderScheduleDroppedFramesBefore": frame.get(
                    "renderScheduleDroppedFramesBefore", 0),
                "payloadBytes": frame.get("payloadBytes"),
                "questAssetBytes": frame.get("questAssetBytes"),
                "viewpoint": frame.get("viewpoint"),
                "selections": selections,
            })
    if not rows:
        return None
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    return output


def write_objective_summary(trial: Trial, args: argparse.Namespace) -> Path | None:
    """Flatten method-specific telemetry into analysis-ready common fields."""
    server = trial.directory / "server"
    metrics_path = server / "metrics.json"
    metrics = (json.loads(metrics_path.read_text(encoding="utf-8"))
               if metrics_path.is_file() else {})
    source = metrics.get("summary") or {}
    summary = {
        "schemaVersion": 3,
        "pipeline": trial.condition,
        "metricSchemaVersion": source.get("metricSchemaVersion"),
        "playbackPolicy": source.get("playbackPolicy"),
        "plannedDurationSeconds": args.seconds,
        "actualDurationSeconds": source.get("actualDurationSeconds"),
        "playbackDurationSeconds": source.get("playbackDurationSeconds"),
        "sessionDurationSeconds": source.get("sessionDurationSeconds"),
        "startupDelayMs": source.get("startupDelayMs"),
        "sourceFps": source.get("sourceFps"),
        "expectedPresentationFrames": source.get("expectedPresentationFrames"),
        "presentedFrames": source.get("presentedFrames", source.get("framesPresented")),
        "presentationCallbacks": source.get("presentationCallbacks"),
        "advancedFrames": source.get("advancedFrames"),
        "perObjectAdvancedFrames": source.get("perObjectAdvancedFrames"),
        "weightedAdvancedFrames": source.get("weightedAdvancedFrames"),
        "repeatedFrames": source.get("repeatedFrames"),
        "unpresentedSourceFrames": source.get("unpresentedSourceFrames"),
        "droppedFrames": source.get("droppedFrames"),
        "sourceFramesDropped": source.get("sourceFramesDropped"),
        "renderScheduleDroppedFrames": source.get("renderScheduleDroppedFrames"),
        "achievedRenderFps": source.get("achievedRenderFps"),
        "contentAdvanceFps": source.get("contentAdvanceFps"),
        "perObjectAdvanceFps": source.get("perObjectAdvanceFps"),
        "weightedContentAdvanceFps": source.get("weightedContentAdvanceFps"),
        "weightingPolicy": source.get("weightingPolicy"),
        "presentationCallbackFps": source.get("presentationCallbackFps"),
        "scheduledPresentationCallbackFps": source.get(
            "scheduledPresentationCallbackFps"),
        "neuralDecodeFps": source.get("neuralDecodeFps"),
        "neuralDecodedSplats": source.get("neuralDecodedSplats"),
        "gaussianColorMode": source.get("gaussianColorMode"),
        "viewpointRendering": source.get("viewpointRendering"),
        "freezeCount": source.get("freezeCount"),
        "freezeDurationSeconds": source.get(
            "freezeDurationSeconds", source.get("totalStallDuration", 0) / 1000
            if source.get("totalStallDuration") is not None else None),
        "longestFreezeSeconds": source.get("longestFreezeSeconds"),
        "freezeRatio": source.get("freezeRatio"),
        "receivedBytes": source.get("receivedBytes"),
        "applicationPauseCount": source.get("applicationPauseCount"),
        "completed": source.get("completed"),
        "completionReason": source.get("completionReason"),
    }
    if source.get("rerfRequiredSegmentBytes"):
        required = source["rerfRequiredSegmentBytes"]
        requested_seconds = len(required) * source["segmentDurationSeconds"]
        summary.update(requiredMbps=sum(required.values()) * 8e-6 / requested_seconds,
                       requestedSourceSeconds=requested_seconds,
                       transferredFieldBytes=source["rerfCompletedAndPartialBytes"])
    if trial.condition in MESH_CONDITIONS:
        frames = list(jsonl_rows(server / "render_frames.jsonl"))
        if frames:
            elapsed = [value.get("elapsedMs") for value in frames
                       if isinstance(value.get("elapsedMs"), (int, float))]
            callbacks = len(frames)
            slots = sum(max(1, int(value.get("presentationSlotsElapsed") or 1))
                        for value in frames)
            schedule_drops = sum(int(value.get("renderScheduleDroppedFramesBefore",
                                                  value.get("droppedFramesBefore", 0)) or 0)
                                 for value in frames)
            summary["presentationCallbacks"] = (
                summary.get("presentationCallbacks") or callbacks)
            summary["presentedFrames"] = summary.get("presentedFrames") or slots
            summary["renderScheduleDroppedFrames"] = (
                summary.get("renderScheduleDroppedFrames")
                if summary.get("renderScheduleDroppedFrames") is not None
                else schedule_drops)
            summary["droppedFrames"] = summary.get("droppedFrames") or schedule_drops
            playback_elapsed = [value.get("playbackElapsedMs") for value in frames
                                if isinstance(value.get("playbackElapsedMs"), (int, float))]
            if elapsed and summary.get("startupDelayMs") is None:
                summary["startupDelayMs"] = min(elapsed)
            if playback_elapsed and summary.get("actualDurationSeconds") is None:
                summary["actualDurationSeconds"] = max(playback_elapsed) / 1000
            if (summary.get("achievedRenderFps") is None
                    and summary.get("actualDurationSeconds")):
                summary["achievedRenderFps"] = callbacks / max(
                    summary["actualDurationSeconds"], 1e-9)
            non_policy_frozen = 0
            policy_only = 0
            missing_object_frames = 0
            repeated_slots = 0
            for frame in frames:
                objects = list((frame.get("objects") or {}).values())
                bad = [value for value in objects if value.get("State") != "ok"]
                non_policy = [value for value in bad
                              if value.get("FreezeReason") != "policy"]
                if non_policy:
                    non_policy_frozen += 1
                elif bad:
                    policy_only += 1
                missing_object_frames += sum(value.get("State") == "missing"
                                             for value in objects)
                frame_slots = max(1, int(frame.get("presentationSlotsElapsed") or 1))
                repeated_slots += int(frame.get(
                    "repeatedPresentationSlots",
                    frame_slots if non_policy else max(0, frame_slots - 1)))
            summary["framesWithAnyFrozenOrMissingObject"] = non_policy_frozen
            summary["policyOnlyCulledFrames"] = policy_only
            summary["missingObjectFrames"] = missing_object_frames
            if source.get("repeatedFrames") is None:
                summary["repeatedFrames"] = repeated_slots
                summary["advancedFrames"] = max(0, slots - repeated_slots)
                summary["freezeRatio"] = repeated_slots / max(1, slots)
        downloads = list(jsonl_rows(server / "download_complete.jsonl"))
        if downloads:
            summary["receivedBytes"] = sum(
                int(value.get("downloadSizeBytes") or 0) for value in downloads)
    if not metrics and not (server / "render_frames.jsonl").is_file():
        return None
    destination = trial.directory / "objective_summary.json"
    destination.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return destination


def write_integrity_manifest(trial: Trial) -> Path:
    destination = trial.directory / "integrity.json"
    files = []
    for path in sorted(trial.directory.rglob("*")):
        if not path.is_file() or path == destination:
            continue
        files.append({
            "path": path.relative_to(trial.directory).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    destination.write_text(json.dumps({
        "schemaVersion": 1,
        "algorithm": "sha256",
        "files": files,
    }, indent=2) + "\n", encoding="utf-8")
    return destination


def run_trial(trial: Trial, args: argparse.Namespace, results_dir: Path,
              frames: int, abr_mbps: float,
              livo_package: Path | None,
              trajectory_source_id: str = "") -> TrialResult:
    """Set up, run, and tear down one trial. Failures are recorded, not raised.

    A trial that never starts still belongs in the study record - it is the only
    place the operator can later see why a participant has missing ratings.
    """
    result = TrialResult(trial)
    trial.directory.mkdir(parents=True, exist_ok=True)
    if trajectory_source_id:
        snapshot_offline_trajectory(
            results_dir, trajectory_source_id, trial.directory / "media")
    write_trial_metadata(trial, args, livo_package=livo_package,
                         trajectory_source_id=trajectory_source_id)
    extra = {}
    if trial.condition in ("vivo", "nava"):
        extra["baselineTileCatalog"] = str(args.prepared_dir / "catalog.json")
    if trial.condition not in (*MESH_CONDITIONS, *VISUAL_BASELINE_CONDITIONS):
        extra["baselineDatasetManifest"] = str(
            lowest_level_manifest(livo_package.parent if trial.condition == "livo" and getattr(args, "gtavi_sizes", None) is not None else args.dataset_root))
    extra.update({
        "scene": trial.scene.label if trial.scene.key.startswith("gtavi-") else f"Scene {trial.scene_number}",
        "sceneObjects": list(trial.scene.objects),
        "skybox": trial.scene.skybox,
        "studyTrial": trial.blind_label,
        "studyMethod": trial.method_label,
        "participantId": args.participant,
        "studyTrialIndex": trial.index,
        "studyTotalTrials": args.trials,
        "studyProtocolVersion": protocol_version(
            trial.condition, trial.ablation_variant, trial.scene.key),
        "plannedDurationSeconds": args.seconds,
        "offlineBenchmarkMode": args.offline_benchmark,
        "scalabilityMode": bool(args.scalability),
        "visualBaselineStreamingMode": (
            trial.condition in VISUAL_BASELINE_CONDITIONS),
        "viewportPredictionEnabled": (
            trial.condition in VISUAL_BASELINE_CONDITIONS),
        "viewportPredictionWindowSec": (1.0
            if trial.condition in VISUAL_BASELINE_CONDITIONS else 0.5),
        "orbitViewCullingEnabled": (
            trial.condition in VISUAL_BASELINE_CONDITIONS),
        "offlineTrajectoryBroadcastId": trajectory_source_id,
        "groundTruthBandwidthMode": bool(
            args.mesh_ground_truth_bandwidth and trial.condition == "mesh"),
        # The Quest polls this flag while idle. Keep A disabled until both the
        # media server and trace shaper are fully armed below.
        "studyReady": False,
    })
    # Always write the complete policy, including for ordinary trials, so a
    # launch profile preserved from an earlier ablation cannot leak a disabled
    # component into the next session.
    extra.update(ablation_policy(trial.ablation_variant, trial.condition))
    write_launch_profile(trial.condition, args.baseline_port, extra)

    media = None
    shaper = None
    try:
        command = media_command(trial.condition, args, trial, frames, abr_mbps,
                                livo_package)
        if command:
            media = spawn(command, trial.directory / "media_server.log")
            ready_marker = ("Serving HTTP on"
                            if trial.condition in VISUAL_BASELINE_CONDITIONS
                            else "listening on")
            wait_for_marker(trial.directory / "media_server.log", ready_marker,
                            media, args.startup_timeout,
                            f"{trial.condition} media server")
            print(f"[study] {trial.display} media server listening on "
                  f"port {args.baseline_port}")

        previous = http_json(f"{args.node_url}/api/health").get("currentBroadcastId")
        # sudo -n: credentials are already cached and stdin is closed, so a
        # prompt here would hang the trial instead of asking anyone.
        shaper = spawn_trace_player(trial.trace, args.quest_ip, args.node_url,
                                    trial.directory / "trace_player.log")
        wait_for_marker(trial.directory / "trace_player.log", "armed;", shaper,
                        args.startup_timeout, "trace shaper")
        set_study_ready(True)

        print()
        print(f"  ===== trial {trial.index}/{args.trials}: "
              f"condition {trial.blind_label} =====")
        print(f"  operator only: {trial.display} ({trial.condition}), "
              f"{trial.scene.label}, network block {trial.trace_block}, "
              f"{args.seconds:g}s, {trial.trace.name}")
        print("  Have the participant press A now.")
        result.started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        result.broadcast_id = wait_for_broadcast(
            args.node_url, previous, args.press_timeout)
        # An A press that beat the shaper's arming would run this trial at the
        # link's full rate. The shaper names the broadcast it latched onto, so
        # confirm it is this one and flag the trial if not - an unshaped trial
        # has to be excluded, and that is only knowable now.
        if not marker_appeared(trial.directory / "trace_player.log",
                               f"broadcast {result.broadcast_id} started", 15.0):
            note(result, "trace shaper did not latch this broadcast; the run "
                         "was probably unshaped - exclude it")
        print(f"  running: {result.broadcast_id}")
        deadline = time.monotonic() + args.seconds + args.timeout_slack
        result.ended_by = wait_for_trial_end(
            results_dir, result.broadcast_id, media, deadline,
            args.questionnaire_timeout,
            skip_questionnaire=args.offline_benchmark)
        result.ended_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        print(f"  finished ({result.ended_by})")
        expected_end = "metrics" if args.offline_benchmark else "questionnaire"
        if result.ended_by != expected_end:
            note(result, f"trial ended with {result.ended_by}; check metrics and "
                         "questionnaire storage before using this trial")
    except Exception as error:                      # noqa: BLE001 - recorded below
        result.ended_by = "error"
        note(result, f"{type(error).__name__}: {error}", label="FAILED")
    finally:
        # Disable A first. The Quest will show "preparing" while this trial's
        # processes are torn down and the next one's are brought up.
        try:
            set_study_ready(False)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            note(result, f"could not close the launch gate: {error}")
        stop(shaper, pattern="quest-trace-player.js")
        stop(media, signal_number=signal.SIGTERM, pattern=None)
        if trial.condition == "livo" and livo_package is not None:
            archive_livo_logs(livo_package, trial)
    write_trial_metadata(trial, args, result.broadcast_id, result.ended_by,
                         livo_package, trajectory_source_id)
    archived_results = None
    selections_path = None
    objective_summary_path = None
    integrity_path = None
    try:
        archived_results = archive_broadcast_results(
            results_dir, result.broadcast_id, trial)
        redact_trial_ip_addresses(trial)
        selections_path = normalize_frame_selections(trial)
        objective_summary_path = write_objective_summary(trial, args)
        if objective_summary_path is not None and trial.condition == "vega":
            objective = json.loads(objective_summary_path.read_text(encoding="utf-8"))
            if objective.get("neuralDecodeFps") is not None:
                print("  Vega Quest neural FPS: "
                      f"{float(objective['neuralDecodeFps']):.2f} "
                      f"({int(objective.get('neuralDecodedSplats') or 0):,} "
                      "Gaussian decodes)")
        integrity_path = write_integrity_manifest(trial)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        note(result, f"could not archive/post-process telemetry: {error}")
    broadcast_results = (archived_results if archived_results is not None
                         else results_dir / result.broadcast_id
                         if result.broadcast_id else None)
    questionnaire_path = (broadcast_results / "questionnaire.json"
                          if broadcast_results is not None else None)
    questionnaire = {}
    if questionnaire_path is not None and questionnaire_path.is_file():
        questionnaire = json.loads(questionnaire_path.read_text(encoding="utf-8"))
    result.extra = {
        "broadcast_results": str(broadcast_results) if broadcast_results else "",
        "questionnaire_file": str(questionnaire_path) if questionnaire_path else "",
        "questionnaire": questionnaire,
        "trial_metadata_file": str(trial.directory / "trial_metadata.json"),
        "frame_selections_file": str(selections_path) if selections_path else "",
        "objective_summary_file": (str(objective_summary_path)
                                   if objective_summary_path else ""),
        "integrity_file": str(integrity_path) if integrity_path else "",
    }
    return result


def trajectory_group(trial: Trial) -> tuple[str, str]:
    """A camera path is comparable only within one trace and scene layout."""
    return trial.trace.resolve().as_posix(), trial.scene.key


def publish_offline_trajectory(results_dir: Path, trial: Trial,
                               result: TrialResult) -> str:
    """Publish a stable copy for later Quest trials in this benchmark block."""
    source = trial.directory / "server" / "viewport_trace.csv"
    if not source.is_file():
        raise FileNotFoundError(
            f"the capture trial did not archive a viewport trace: {source}")
    safe_participant = re.sub(
        r"[^A-Za-z0-9._-]+", "-", trial.directory.parents[2].name)
    trajectory_id = (
        f"offline-trajectory-{safe_participant}-network{trial.trace_block}-"
        f"scene-{trial.scene.key}"
    )
    destination = results_dir / trajectory_id
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination / "viewport_trace.csv")
    (destination / "source.json").write_text(json.dumps({
        "schemaVersion": 1,
        "sourceBroadcastId": result.broadcast_id,
        "sourceTrial": trial.index,
        "trace": trial.trace.name,
        "scene": trial.scene.key,
    }, indent=2) + "\n", encoding="utf-8")
    return trajectory_id


def scene_relative_trajectory_payload(frame_log: Path,
                                      source_broadcast_id: str) -> dict:
    """Build a cross-session trajectory from archived Open3D camera extrinsics."""
    epochs: list[list[list[float]]] = [[]]
    for row in jsonl_rows(frame_log):
        elapsed = row.get("playbackElapsedMs")
        extrinsic = (row.get("viewpoint") or row.get("camera") or {}).get("extrinsic")
        try:
            sample = [float(elapsed) / 1000.0,
                      *(float(value) for value in extrinsic)]
        except (TypeError, ValueError):
            continue
        if len(sample) != 17 or sample[0] < 0 or not all(map(math.isfinite, sample)):
            continue
        epoch = epochs[-1]
        if epoch and sample[0] < epoch[-1][0]:
            epoch = []
            epochs.append(epoch)
        if epoch and sample[0] == epoch[-1][0]:
            epoch[-1] = sample
        else:
            epoch.append(sample)
    samples = max(
        epochs,
        key=lambda values: ((values[-1][0] - values[0][0]) if len(values) > 1 else 0,
                            len(values)),
    )
    if len(samples) < 2:
        raise ValueError(f"scene-relative trajectory has fewer than two samples: {frame_log}")
    return {
        "schemaVersion": 2,
        "coordinateSpace": "open3d-camera-extrinsic-column-major",
        "sourceBroadcastId": source_broadcast_id,
        "samples": samples,
    }


def seed_offline_trajectories(source_study_root: Path, source_participant: str,
                              results_dir: Path,
                              plan: tuple[Trial, ...]) -> dict[tuple[str, str], str]:
    """Publish one retained cross-session trajectory for every target block."""
    source_root = Path(source_study_root) / source_participant
    if not source_root.is_dir():
        raise FileNotFoundError(f"offline trajectory participant is missing: {source_root}")
    candidates: dict[tuple[str, int], list[tuple[dict, Path]]] = {}
    for metadata_path in source_root.rglob("trial_metadata.json"):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        trace = metadata.get("networkTrace") or {}
        key = (str(trace.get("sha256") or ""), int(metadata.get("sceneNumber") or 0))
        if (not key[0] or key[1] <= 0
                or metadata.get("completionStatus") != "metrics"):
            continue
        candidates.setdefault(key, []).append((metadata, metadata_path.parent))

    published: dict[tuple[str, str], str] = {}
    safe_participant = re.sub(r"[^A-Za-z0-9._-]+", "-", source_participant)
    for trial in plan:
        group = trajectory_group(trial)
        if group in published:
            continue
        key = (sha256_file(trial.trace.resolve()), trial.scene_number)
        if trial.scene.key.startswith("gtavi-"):
            matches = [entry for values in candidates.values() for entry in values
                       if entry[0]["networkTrace"].get("sha256") == key[0]
                       and entry[0].get("scene") == trial.scene.label
                       and set(entry[0].get("objects", [])) == set(trial.scene.objects)]
        else:
            matches = candidates.get(key, [])
        choices = sorted(matches,
                         key=lambda value: int(value[0].get("trialIndex") or 0))
        selected = next((value for value in choices
                         if (value[1] / "server/baseline_frames.jsonl").is_file()
                         and (value[1] / "server/viewport_trace.csv").is_file()), None)
        if selected is None:
            raise FileNotFoundError(
                f"{source_participant} has no completed trajectory for "
                f"{trial.trace.name}, scene {trial.scene.key}")
        metadata, source_trial = selected
        source_broadcast = str(metadata.get("broadcastId") or "").strip()
        if not source_broadcast:
            raise ValueError(f"trajectory source lacks a broadcast id: {source_trial}")
        trajectory_id = (
            f"offline-trajectory-{safe_participant}-"
            f"network{int(metadata['networkTraceBlock'])}-scene-{trial.scene.key}"
        )
        destination = Path(results_dir) / trajectory_id
        destination.mkdir(parents=True, exist_ok=True)
        viewport = source_trial / "server/viewport_trace.csv"
        frames = source_trial / "server/baseline_frames.jsonl"
        shutil.copy2(viewport, destination / "viewport_trace.csv")
        trajectory = scene_relative_trajectory_payload(frames, source_broadcast)
        (destination / "trajectory.json").write_text(
            json.dumps(trajectory, indent=2) + "\n", encoding="utf-8")
        (destination / "source.json").write_text(json.dumps({
            "schemaVersion": 2,
            "sourceParticipant": source_participant,
            "sourceBroadcastId": source_broadcast,
            "sourceTrial": int(metadata["trialIndex"]),
            "trace": trial.trace.name,
            "traceSha256": key[0],
            "scene": trial.scene.key,
            "coordinateSpace": trajectory["coordinateSpace"],
            "frameLogSha256": sha256_file(frames),
            "viewportTraceSha256": sha256_file(viewport),
        }, indent=2) + "\n", encoding="utf-8")
        published[group] = trajectory_id
    return published


def snapshot_offline_trajectory(results_dir: Path, trajectory_id: str,
                                media_dir: Path) -> None:
    """Make a visual trial self-contained for later pose and pixel replay."""
    source = Path(results_dir) / trajectory_id
    required = {
        "trajectory.json": "offline_trajectory.json",
        "source.json": "offline_trajectory_source.json",
        "viewport_trace.csv": "offline_trajectory_source.csv",
    }
    missing = [name for name in required if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"trajectory {trajectory_id} is incomplete: {', '.join(missing)}")
    media_dir.mkdir(parents=True, exist_ok=True)
    for name, destination in required.items():
        shutil.copy2(source / name, media_dir / destination)


def verify_scene_relative_trajectory_service(
        node_url: str, trajectory_ids: list[str] | tuple[str, ...]) -> None:
    """Refuse to run against a still-running pre-v2 Node process."""
    for trajectory_id in sorted(set(trajectory_ids)):
        payload = http_json(
            f"{node_url}/api/offline-trajectory/{trajectory_id}")
        samples = payload.get("samples") or []
        if (payload.get("schemaVersion") != 2
                or payload.get("coordinateSpace")
                != "open3d-camera-extrinsic-column-major"
                or len(samples) < 2
                or any(not isinstance(sample, list) or len(sample) != 17
                       for sample in samples)):
            raise RuntimeError(
                "Node did not serve the scene-relative p00 trajectory for "
                f"{trajectory_id}; restart system/Server/server.js so the Quest "
                "does not receive the legacy tracking-space path")


def record(study_root: Path, participant: str, index: int,
           args: argparse.Namespace, results: list[TrialResult],
           scenes: tuple[StudyScene, ...] = SCENES) -> Path:
    """Upsert trials into the study CSV and participant session record."""
    columns = ["participant", "design_row", "trial", "blind_label", "scene",
               "skybox", "condition", "ablation_variant",
               "network_trace_block", "trace",
               "network_trace_sha256",
               "display", "broadcast_id", "started_at", "ended_at", "ended_by",
               "seconds", "objects", "visual_quality",
               "geometry_depth_fidelity", "temporal_smoothness", "overall_qoe",
               "artifacts", "questionnaire_seconds", "ratings_page_seconds",
               "artifacts_page_seconds", "questionnaire_file", "frame_selections_file",
               "objective_summary_file", "trial_metadata_file", "integrity_file",
               "trial_dir", "notes"]
    csv_path = study_root / "study.csv"
    version = 2
    while csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as existing:
            header = next(csv.reader(existing), [])
        if header == columns:
            break
        # Preserve already-collected studies when the schema gains fields.
        # Appending a wider row under an old header silently corrupts the CSV.
        csv_path = study_root / f"study_v{version}.csv"
        version += 1
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_rows = []
    for value in results:
        questionnaire = value.extra.get("questionnaire") or {}
        ratings = questionnaire.get("ratings") or {}
        response_timing = questionnaire.get("responseTiming") or {}
        new_rows.append({
                "participant": participant,
                "design_row": index % len(args.conditions),
                "trial": value.trial.index,
                "blind_label": value.trial.blind_label,
                "scene": value.trial.scene.label,
                "skybox": value.trial.scene.skybox,
                "condition": value.trial.condition,
                "ablation_variant": value.trial.ablation_variant,
                "network_trace_block": value.trial.trace_block,
                "trace": value.trial.trace.name,
                "network_trace_sha256": sha256_file(value.trial.trace),
                "display": value.trial.display,
                "broadcast_id": value.broadcast_id,
                "started_at": value.started_at,
                "ended_at": value.ended_at,
                "ended_by": value.ended_by,
                "seconds": args.seconds,
                "objects": " ".join(value.trial.scene.objects),
                "visual_quality": ratings.get("visualQuality", ""),
                "geometry_depth_fidelity": ratings.get("geometryDepthFidelity", ""),
                "temporal_smoothness": ratings.get("temporalSmoothness", ""),
                "overall_qoe": ratings.get("overallQualityOfExperience", ""),
                "artifacts": " ".join(questionnaire.get("artifacts") or []),
                "questionnaire_seconds": response_timing.get("TotalSeconds", ""),
                "ratings_page_seconds": response_timing.get("RatingsPageSeconds", ""),
                "artifacts_page_seconds": response_timing.get("ArtifactsPageSeconds", ""),
                "questionnaire_file": value.extra.get("questionnaire_file", ""),
                "frame_selections_file": value.extra.get("frame_selections_file", ""),
                "objective_summary_file": value.extra.get("objective_summary_file", ""),
                "trial_metadata_file": value.extra.get("trial_metadata_file", ""),
                "integrity_file": value.extra.get("integrity_file", ""),
                "trial_dir": str(value.trial.directory),
                "notes": value.notes,
        })

    existing_rows = []
    if csv_path.is_file():
        with csv_path.open(newline="", encoding="utf-8") as handle:
            existing_rows = list(csv.DictReader(handle))
    replacements = {
        (str(row["participant"]), str(row["trial"])): row for row in new_rows
    }
    merged_rows = []
    for row in existing_rows:
        key = (str(row.get("participant", "")), str(row.get("trial", "")))
        merged_rows.append(replacements.pop(key, row))
    merged_rows.extend(replacements.values())
    csv_tmp = csv_path.with_name(csv_path.name + ".tmp")
    with csv_tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(merged_rows)
    os.replace(csv_tmp, csv_path)

    session = study_root / participant / "session.json"
    session.parent.mkdir(parents=True, exist_ok=True)
    trial_rows = [{
        "trial": value.trial.index,
        "blind_label": value.trial.blind_label,
        "scene": value.trial.scene.label,
        "objects": list(value.trial.scene.objects),
        "skybox": value.trial.scene.skybox,
        "condition": value.trial.condition,
        "ablation_variant": value.trial.ablation_variant or None,
        "network_trace_block": value.trial.trace_block,
        "network_trace": value.trial.trace.name,
        "network_trace_sha256": sha256_file(value.trial.trace),
        "broadcast_id": value.broadcast_id,
        "started_at": value.started_at,
        "ended_at": value.ended_at,
        "ended_by": value.ended_by,
        "notes": value.notes,
        **value.extra,
    } for value in results]
    existing_session = {}
    if session.is_file():
        try:
            payload = json.loads(session.read_text(encoding="utf-8"))
            existing_session = payload if isinstance(payload, dict) else {}
        except (json.JSONDecodeError, OSError):
            existing_session = {}
    existing_trial_rows = existing_session.get("trials", [])
    trials_by_index = {
        int(row["trial"]): row for row in existing_trial_rows if "trial" in row
    }
    trials_by_index.update({int(row["trial"]): row for row in trial_rows})
    session.write_text(json.dumps({
        "schemaVersion": STUDY_SCHEMA_VERSION,
        "protocolVersion": (GTAVI_PROTOCOL_VERSION if getattr(args, "gtavi_sizes", None) is not None
                            else ABLATION_PROTOCOL_VERSION if args.ablation_study
                            else VISUAL_STREAMING_PROTOCOL_VERSION
                            if set(args.conditions) <= set(VISUAL_BASELINE_CONDITIONS)
                            else STUDY_PROTOCOL_VERSION),
        "participant": participant,
        "participantCharacteristics": existing_session.get(
            "participantCharacteristics", participant_characteristics(args)
        ),
        "design_row": index % len(args.conditions),
        "design": ("Williams ablation order; full system excluded from first position"
                   if args.ablation_study
                   else "Williams method order and counterbalanced network order"
                   if set(args.conditions) <= set(VISUAL_BASELINE_CONDITIONS)
                   else "Williams-derived method order and counterbalanced network "
                        "order; Mesh excluded from first position"),
        "seconds_per_trial": args.seconds,
        "networkTraces": [{
            "block": block,
            "filename": trace.name,
            "sha256": sha256_file(trace),
            "durationSeconds": trace_duration_seconds(trace),
        } for block, trace in enumerate(
            ordered_traces(tuple(args.traces), index), 1)],
        "repository": repository_revision(),
        "sessionMode": ("visual-baseline-streaming"
                        if set(args.conditions) <= set(VISUAL_BASELINE_CONDITIONS)
                        else "scalability-benchmark" if args.scalability
                        else "offline-benchmark" if args.offline_benchmark
                        else "ablation-user-study" if args.ablation_study
                        else "user-study"),
        "packetCapturePolicy": (
            "stored-for-baselines; selection logs remain authoritative"
            if args.offline_benchmark
            else "not-stored; replay from logs and server datasets"),
        "questionnaireArtifactSelectionLimit": QUESTIONNAIRE_ARTIFACT_SELECTION_LIMIT,
        "privacy": {
            "pseudonymousParticipantOnly": True,
            "storesRawIpAddresses": False,
            "storesControllerTrajectories": False,
            "storesNamesOrBirthDates": False,
            "headPoseStoredForSelectionReplay": True,
        },
        "scenes": [{
            "key": scene.key,
            "label": scene.label,
            "objects": list(scene.objects),
            "skybox": scene.skybox,
            "livo_quality_cap": scene.livo_quality_cap,
            "nava_quality_cap": scene.nava_quality_cap,
        } for scene in scenes],
        "trials": [trials_by_index[key] for key in sorted(trials_by_index)],
    }, indent=2) + "\n", encoding="utf-8")
    return csv_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one participant's blinded, counterbalanced session")
    parser.add_argument(
        "--participant", required=True,
        help=("e.g. p03; use 'test' to run only ours (mesh), or "
              "'test-nava' to run only NAVA"))
    parser.add_argument("--participant-index", type=int,
                        help="design row; default is the digits in --participant")
    parser.add_argument("--age-range", default="not-provided",
                        choices=("18-24", "25-34", "35-44", "45-54", "55-64",
                                 "65+", "prefer-not", "not-provided"),
                        help="coarse range only; never record a birth date")
    parser.add_argument("--vr-experience", default="not-provided",
                        choices=("none", "occasional", "monthly", "weekly",
                                 "prefer-not", "not-provided"))
    parser.add_argument("--vision-correction", default="not-provided",
                        choices=("none", "glasses", "contacts", "prefer-not",
                                 "not-provided"))
    parser.add_argument("--color-vision", default="not-provided",
                        choices=("no", "yes", "prefer-not", "not-provided"))
    parser.add_argument("--dominant-hand", default="not-provided",
                        choices=("left", "right", "ambidextrous", "prefer-not",
                                 "not-provided"))
    parser.add_argument("--motion-sickness", default="not-provided",
                        choices=("low", "medium", "high", "prefer-not",
                                 "not-provided"))
    parser.add_argument("--quest-ip", help="headset address, for the trace shaper")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS),
                        choices=list(CONDITIONS + ("meshreduce",) + VISUAL_BASELINE_CONDITIONS))
    parser.add_argument(
        "--start-trial", type=int, default=1, metavar="N",
        help=("resume at trial N using the original plan numbering; earlier "
              "trials are skipped"),
    )
    parser.add_argument(
        "--end-trial", type=int, metavar="N",
        help="stop after trial N using the original plan numbering (inclusive)",
    )
    parser.add_argument("--seconds", type=float, default=20.0,
                        help="trial length; content loops to fill it")
    parser.add_argument(
        "--trace", dest="traces", nargs="+", type=Path,
        default=list(DEFAULT_TRACES),
        help=("network trace CSV(s); each trace gets one complete 12-trial "
              "method/scene block (default: nuwave 0-20 and nuwins 60-80)"))
    parser.add_argument("--node-url", default="http://127.0.0.1:3000")
    parser.add_argument("--study-root", type=Path,
                        default=REPO_ROOT / "results/user_study")
    parser.add_argument("--gtavi", dest="gtavi_sizes", nargs="*", type=int, choices=tuple(GTAVI_SCENES),
                        help="use the 60-frame UMA corpus, optionally selecting scene sizes (default: all four)")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--prepared-dir", type=Path)
    parser.add_argument("--vega-quest-dir", type=Path)
    parser.add_argument("--nevo-quest-dir", type=Path)
    parser.add_argument("--livo-package", type=Path,
                        help="existing LiVo index; default is a study-owned one "
                             "matching --seconds")
    # Do not lower this to smooth anything out - it does the opposite. LiVo
    # encodes a whole segment before sending any of it, so a segment buys the
    # client segment_frames/fps of playback for roughly a fixed server cost.
    # At 30 frames that is a second of continuous motion per encode; at 5 it is
    # 167 ms, which plays as a strobe even though the duty cycle is similar.
    parser.add_argument("--livo-segment-frames", type=int)
    parser.add_argument("--nava-algorithm", choices=("dp", "lm"), default="dp")
    parser.add_argument("--baseline-port", type=int, default=12345)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--server-results-dir", type=Path,
                        help="override Node's server_results path")
    parser.add_argument("--startup-timeout", type=float, default=120.0)
    parser.add_argument("--press-timeout", type=float, default=600.0,
                        help="how long to wait for the participant's A press")
    parser.add_argument("--timeout-slack", type=float, default=120.0,
                        help="wall-clock allowance beyond --seconds per trial")
    parser.add_argument("--questionnaire-timeout", type=float, default=600.0,
                        help="seconds to wait for the participant's questionnaire")
    parser.add_argument(
        "--offline-benchmark", action="store_true",
        help=("objective mode: record live motion on the first method in each "
              "scene/trace block, replay it for later methods, and skip questionnaires"),
    )
    parser.add_argument(
        "--ablation-study", "--ablation", action="store_true",
        help=("questionnaire-enabled mesh ablation: full system plus five "
              "single-component removals, using only the nine-object scene "
              "and the NUWave 0-20 s 5G trace"),
    )
    parser.add_argument(
        "--scalability", action="store_true",
        help=("objective mesh scalability mode: run nested prefixes of the "
              "existing cached objects for counts 1 through N; implies "
              "--conditions mesh, --offline-benchmark, and "
              "--mesh-ground-truth-bandwidth, and uses good-wifi when --trace "
              "is not supplied"),
    )
    parser.add_argument(
        "--scalability-max-objects", type=int, default=9, metavar="N",
        help=("largest object count in --scalability mode (default: 9); counts "
              "above 9 cycle the existing cached sources using unique instances"),
    )
    parser.add_argument(
        "--mesh-ground-truth-bandwidth", action="store_true",
        help=("estimator ablation for GTA-VI: use the bandwidth currently "
              "applied by quest-trace-player at every MCKP decision"),
    )
    parser.add_argument(
        "--offline-trajectory-participant",
        help=("replay all scene/trace paths from this completed offline participant "
              "instead of recording new paths"),
    )
    parser.add_argument(
        "--offline-trajectory-study-root", type=Path,
        default=REPO_ROOT / "results/user_study",
        help="study root containing --offline-trajectory-participant",
    )
    parser.add_argument("--confirm-each", action="store_true",
                        help="optionally require host Enter before preparing each trial; "
                             "normally the participant advances with A alone")
    parser.add_argument("--no-confirm", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan and change nothing")
    args = parser.parse_args(argv)
    gtavi = args.gtavi_sizes is not None
    if gtavi and (args.scalability or args.ablation_study):
        parser.error("--gtavi selects fixed UMA layouts for the baseline comparison")
    if gtavi and len(set(args.gtavi_sizes)) != len(args.gtavi_sizes):
        parser.error("--gtavi scene sizes must be distinct")
    args.dataset_root = args.dataset_root or (GTAVI_DATA / "GTAVI_datasets_pcd" if gtavi else DEFAULT_DATASET_ROOT)
    args.prepared_dir = args.prepared_dir or (args.dataset_root / "prepared" if gtavi else DEFAULT_PREPARED_DIR)
    args.vega_quest_dir = args.vega_quest_dir or (GTAVI_EXPORT / "vega" if gtavi else REPO_ROOT / "results/vega-quest")
    args.nevo_quest_dir = args.nevo_quest_dir or (GTAVI_EXPORT / "nevo-proxy" if gtavi else REPO_ROOT / "results/nevo-quest")
    if gtavi and args.livo_package is None:
        args.livo_package = GTAVI_DATA / "GTAVI_datasets_rgbd/prepared"
    if args.livo_segment_frames is None:
        args.livo_segment_frames = 5 if gtavi else 30
    if args.scalability_max_objects < 1:
        parser.error("--scalability-max-objects must be positive")
    if not args.scalability and args.scalability_max_objects != 9:
        parser.error("--scalability-max-objects requires --scalability")
    if args.ablation_study:
        if args.scalability or args.offline_benchmark:
            parser.error("--ablation-study cannot be combined with objective modes")
        if args.mesh_ground_truth_bandwidth:
            parser.error("--ablation-study uses causal goodput; do not add "
                         "--mesh-ground-truth-bandwidth")
        args.conditions = list(ABLATION_VARIANTS)
        args.traces = [FIVE_G_TRACE]
    elif args.scalability:
        args.conditions = ["mesh"]
        args.offline_benchmark = True
        args.mesh_ground_truth_bandwidth = True
        if args.traces == list(DEFAULT_TRACES):
            args.traces = [GOOD_WIFI_TRACE]
    elif args.participant.casefold() == TEST_PARTICIPANT_ID:
        args.conditions = ["mesh"]
    elif args.participant.casefold() == NAVA_TEST_PARTICIPANT_ID:
        args.conditions = ["nava"]
    if set(args.conditions) & set(VISUAL_BASELINE_CONDITIONS):
        if not gtavi and set(args.conditions) - set(VISUAL_BASELINE_CONDITIONS):
            parser.error("Vega/NeVo streaming is an isolated mode; do not mix it "
                         "with the normal four study conditions")
        if not args.offline_benchmark:
            parser.error("Vega/NeVo streaming requires --offline-benchmark")
    if args.offline_trajectory_participant and not args.offline_benchmark:
        parser.error("--offline-trajectory-participant requires --offline-benchmark")
    if args.mesh_ground_truth_bandwidth and "mesh" not in args.conditions:
        parser.error("--mesh-ground-truth-bandwidth requires the mesh condition")
    args.scenes = ((SCENES[-1],) if args.ablation_study
                   else scalability_scenes(args.scalability_max_objects)
                   if args.scalability else SCENES)
    if gtavi:
        args.scenes = tuple(GTAVI_SCENES[n] for n in (args.gtavi_sizes or GTAVI_SCENES))
    args.trials = len(args.conditions) * len(args.scenes) * len(args.traces)
    if not 1 <= args.start_trial <= args.trials:
        parser.error(f"--start-trial must be between 1 and {args.trials}")
    if args.end_trial is not None and not args.start_trial <= args.end_trial <= args.trials:
        parser.error(
            f"--end-trial must be between --start-trial ({args.start_trial}) "
            f"and {args.trials}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    conditions = tuple(args.conditions)
    scenes = tuple(args.scenes)
    args.trials = len(conditions) * len(scenes) * len(args.traces)
    index = participant_index(args.participant, args.participant_index)
    plan = build_plan(args.participant, index, conditions, args.study_root,
                      scenes=scenes, traces=tuple(args.traces))
    run_plan = tuple(
        trial for trial in plan
        if trial.index >= args.start_trial
        and (args.end_trial is None or trial.index <= args.end_trial))
    frames = int(round(args.seconds * args.fps))

    print(f"participant {args.participant} (design row {index % len(conditions)}), "
          f"{len(run_plan)} remaining of {len(plan)} x {args.seconds:g}s, "
          f"{len(args.traces)} network traces")
    if args.offline_benchmark:
        if args.offline_trajectory_participant:
            print("offline benchmark: every method replays scene-relative trajectories "
                  f"from {args.offline_trajectory_participant}; questionnaires are disabled")
        else:
            print("offline benchmark: first method per scene/trace records the shared "
                  "viewpoint; remaining methods replay it; questionnaires are disabled")
    if args.scalability:
        print("scalability mode: mesh only; cached source instances from 1 to "
              f"{args.scalability_max_objects} objects")
    if args.ablation_study:
        print("ablation user study: full system plus five component removals; "
              "nine objects; NUWave 0-20 s 5G trace; questionnaires enabled")
    if args.start_trial > 1:
        print(f"resuming at trial {args.start_trial}; trials "
              f"1-{args.start_trial - 1} will not run")
    for block, trace in enumerate(ordered_traces(tuple(args.traces), index), 1):
        print(f"network block {block}: {trace.name}")
    for scene_number, scene in enumerate(scenes, 1):
        print(f"scene {scene_number}: {scene.label}, {scene.skybox}; "
              f"{', '.join(scene.objects)}; LiVo cap {scene.livo_quality_cap}; "
              f"NAVA cap {scene.nava_quality_cap}")
    for trial in run_plan:
        print(f"  {trial.index:02d} {trial.blind_label}: "
              f"network {trial.trace_block}, {trial.scene.label:<10} "
              f"{trial.display:<12} -> {trial.directory}")
    if args.dry_run:
        print("\ndry run: nothing started, no files written")
        return 0
    if not args.quest_ip:
        raise SystemExit("--quest-ip is required (the trace shaper needs it)")

    # The media servers' startup fallback bandwidth and the client's are the same
    # number, so both read it from the launch profile the operator maintains.
    abr_mbps = float(json.loads(QUEST_LAUNCH.read_text(encoding="utf-8"))
                     .get("baselineAbrBandwidthMbps", 100.0))
    pipeline_conditions = tuple(dict.fromkeys(trial.condition for trial in plan))
    livo_package = (ensure_livo_package(args, frames, abr_mbps, args.study_root)
                    if "livo" in pipeline_conditions else None)
    health = preflight(args, pipeline_conditions, scenes, livo_package)
    results_dir = Path(args.server_results_dir or health["resultsDir"])

    keepalive = cache_sudo(args.dry_run)
    backup = QUEST_LAUNCH.read_bytes()
    results: list[TrialResult] = []
    trajectory_sources: dict[tuple[str, str], str] = {}
    if args.offline_trajectory_participant:
        trajectory_sources = seed_offline_trajectories(
            args.offline_trajectory_study_root,
            args.offline_trajectory_participant,
            results_dir,
            plan,
        )
        verify_scene_relative_trajectory_service(
            args.node_url, tuple(trajectory_sources.values()))
        print(f"published {len(trajectory_sources)} retained scene-relative trajectories "
              f"from {args.offline_trajectory_participant}")
    if (args.offline_benchmark and args.start_trial > 1
            and not args.offline_trajectory_participant):
        # Resume inside a block by republishing its already archived capture.
        for trial in plan:
            if trial.index >= args.start_trial:
                break
            key = trajectory_group(trial)
            if key in trajectory_sources:
                continue
            archived = trial.directory / "server" / "viewport_trace.csv"
            if archived.is_file():
                metadata = json.loads(
                    (trial.directory / "trial_metadata.json").read_text(
                        encoding="utf-8"))
                source_broadcast_id = str(metadata.get("broadcastId") or "").strip()
                if not source_broadcast_id:
                    raise SystemExit(
                        f"cannot resume offline trajectory: {trial.directory} "
                        "has no archived broadcastId")
                previous = TrialResult(trial, broadcast_id=source_broadcast_id)
                trajectory_sources[key] = publish_offline_trajectory(
                    results_dir, trial, previous)
    try:
        for trial in run_plan:
            if args.confirm_each and not args.no_confirm:
                input(f"\nPress Enter when the participant is ready for "
                      f"condition {trial.blind_label} "
                      f"({trial.index}/{len(plan)}), Ctrl-C to stop: ")
            group = trajectory_group(trial)
            source_id = trajectory_sources.get(group, "")
            results.append(run_trial(
                trial, args, results_dir, frames, abr_mbps, livo_package,
                trajectory_source_id=source_id))
            if (args.offline_benchmark and not source_id
                    and results[-1].ended_by == "metrics"):
                try:
                    trajectory_sources[group] = publish_offline_trajectory(
                        results_dir, trial, results[-1])
                    print(f"  shared trajectory ready: {trajectory_sources[group]}")
                except (OSError, ValueError) as error:
                    note(results[-1], f"could not publish shared trajectory: {error}",
                         label="FAILED")
                    results[-1].ended_by = "error"
            if results[-1].ended_by == "error":
                print("stopping the session: a trial could not be set up, and "
                      "the rest would fail the same way")
                break
    except KeyboardInterrupt:
        print("\ninterrupted; recording the trials that finished")
    finally:
        if keepalive is not None:
            keepalive.set()
        QUEST_LAUNCH.write_bytes(backup)
        print(f"restored {QUEST_LAUNCH}")
        if results:
            print(f"wrote {record(args.study_root, args.participant, index, args, results, scenes)}")
    expected_end = "metrics" if args.offline_benchmark else "questionnaire"
    incomplete = [value for value in results if value.ended_by != expected_end]
    return 1 if incomplete or len(results) != len(run_plan) else 0


if __name__ == "__main__":
    raise SystemExit(main())
