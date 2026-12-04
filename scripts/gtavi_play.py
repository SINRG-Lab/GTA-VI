"""Run one GTAVI Quest baseline with a live or repeatable recorded camera."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import stat
import sys
import tempfile
import time

from scripts.user_study import (
    DEFAULT_TRACE, GTAVI_DATA, GTAVI_EXPORT, GTAVI_SCENES, QUEST_LAUNCH,
    VISUAL_BASELINE_CONDITIONS, cache_sudo, http_json, lowest_level_manifest,
    quest_media_command, scene_relative_trajectory_payload, spawn, spawn_trace_player, stop, wait_for_marker,
)


# The six performers form a subset of the nine-object recording in the same venue.
_THREE_CAMERA = "gtavi-3-quest3_20261201-160755"
_NINE_CAMERA = "gtavi-9-quest3_20261202-135741"
MANUAL_CAMERAS = {3: _THREE_CAMERA, 6: _NINE_CAMERA, 9: _NINE_CAMERA}
CAMERA_DIR = Path(__file__).resolve().parents[1] / "system/Server/trajectories"


def camera_for_play(size, mode, hold):
    if mode == "live":
        return ""
    if hold:
        raise ValueError("The UMA0 hold diagnostic uses live head tracking.")
    if mode == "replay":
        if size not in MANUAL_CAMERAS:
            raise ValueError("Bundled cameras are available for 3, 6, and 9 objects.")
        return MANUAL_CAMERAS[size]
    if not re.fullmatch(r"quest3_[0-9]{8}-[0-9]{6}", mode):
        raise ValueError("--camera expects live, replay, or a Quest broadcast ID.")
    return "gtavi-capture-" + mode


def publish_capture(results_dir, broadcast_id, camera_id):
    run = results_dir / broadcast_id
    if not (run / "metrics.json").is_file():
        raise ValueError(f"No completed camera recording found for {broadcast_id}.")
    metadata = json.loads((run / "run.json").read_text())
    if not str(metadata.get("scene", "")).startswith("GTAVI"):
        raise ValueError(f"{broadcast_id} is not a GTAVI recording.")
    log_name = ("render_frames.jsonl" if metadata["pipeline"] in ("mesh", "meshreduce")
                else "baseline_frames.jsonl")
    metrics = json.loads((run / "metrics.json").read_text())
    samples = metrics.get("sessionCameraSamples")
    if samples and len(samples) >= 2:
        payload = {"schemaVersion": 2, "coordinateSpace": "open3d-camera-extrinsic-column-major",
                   "sourceBroadcastId": broadcast_id, "samples": samples}
    else:
        payload = scene_relative_trajectory_payload(run / log_name, broadcast_id)
    target = results_dir / camera_id / "trajectory.json"
    target.parent.mkdir(exist_ok=True)
    atomic_write(target, (json.dumps(payload, allow_nan=False) + "\n").encode())
    return payload


def verify_replay_camera(node_url, camera_id):
    if camera_id.startswith("gtavi-capture-"):
        results = Path(http_json(f"{node_url}/api/health")["resultsDir"])
        expected = publish_capture(results, camera_id.removeprefix("gtavi-capture-"), camera_id)
    else:
        expected = json.loads((CAMERA_DIR / f"{camera_id}.json").read_text())
    try:
        served = http_json(f"{node_url}/api/offline-trajectory/{camera_id}")
    except OSError as error:
        raise RuntimeError(f"Cannot load camera {camera_id} from {node_url}. "
                           "Restart scripts/gtavi_quest.sh server and retry.") from error
    if served != expected:
        raise RuntimeError(f"The server's camera samples differ from the recording for {camera_id}.")
    return len(served["samples"])


def atomic_write(path: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
        try:
            temp.write(data)
            temp.flush()
            if path.exists():
                os.fchmod(temp.fileno(), stat.S_IMODE(path.stat().st_mode))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def prepare_uma0_hold(source: Path, destination: Path) -> None:
    """Serve exactly the original keyframe bytes and its view-dependent network."""
    catalog = json.loads((source / "catalog.json").read_text())
    if catalog.get("format") != "vs4d-nevo-rerf-quest" or catalog.get("version") != 3:
        raise ValueError("UMA0 diagnostic requires a v3 ReRF export")
    obj, = (obj for obj in catalog["objects"] if obj["name"] == "UMA0")
    entry = obj["frames"][0]
    if entry["frame"] != 0 or entry["offset"] != 0 or entry["encodedBytes"] <= 0:
        raise ValueError("Invalid UMA0 keyframe index")
    with (source / entry["file"]).open("rb") as segment:
        data = segment.read(entry["encodedBytes"])
    if len(data) != entry["encodedBytes"] or data[:8] != b"RRF1\0\0\0\0":
        raise ValueError("Incomplete or invalid UMA0 keyframe")
    keyframe = "frame-0.rrf"
    (destination / keyframe).write_bytes(data)
    (destination / "model.bin").write_bytes((source / obj["model"]).read_bytes())
    obj.update(model="model.bin", segments=[keyframe], frames=[dict(entry, file=keyframe)])
    catalog.update(format="vs4d-nevo-rerf-hold", frameCount=1, evaluationFrameLimit=1, objects=[obj])
    (destination / "catalog.json").write_text(json.dumps(catalog))


def wait_for_traced_play(node_url, previous, results_dir, shaper, media, trace_log, nevo_proxy=False):
    """Keep the shaper alive until the headset uploads this broadcast's metrics."""
    broadcast = None
    while True:
        if shaper.poll() is not None:
            raise RuntimeError(f"Trace player exited during playback setup or streaming. See {trace_log}")
        if media and media.poll() not in (None, 0):
            raise RuntimeError(f"Media server exited with code {media.returncode}")
        if broadcast is None:
            current = http_json(f"{node_url}/api/health").get("currentBroadcastId")
            if current and current != previous:
                broadcast = results_dir / current
        if broadcast and (broadcast / "metrics.json").is_file():
            if not (broadcast / "ground_truth_bandwidth.jsonl").is_file():
                raise RuntimeError(f"No applied trace samples recorded for {broadcast.name}. See {trace_log}")
            print(f"Quest saved metrics and trace samples in {broadcast}", flush=True)
            return broadcast.name
        if nevo_proxy and broadcast and not (broadcast / "baseline_session.json").exists():
            log = broadcast / "client_log.jsonl"
            if log.is_file() and b"InvalidDataException: unsupported NeVo Quest catalog" in log.read_bytes():
                raise RuntimeError(
                    f"{broadcast.name}: the headset rejected the NeVo v4 catalog before playback. "
                    "Build and install the APK from QuestClient-GTAVI-NeVo-ReRF-streaming.zip, "
                    f"then repeat this command. Quest log: {log}")
        time.sleep(0.25)


def verify_media_capture(run, pipeline):
    """Confirm each displayed frame has a complete logged packet for offline replay."""
    directory = run / "media"
    segments = pipeline == "livo"
    decisions = directory / ("server_segments.jsonl" if segments else "server_frames.jsonl")
    captured = set()
    with (directory / "packets.v4ds").open("rb") as packets, decisions.open() as rows:
        size = os.fstat(packets.fileno()).st_size
        header_size = int.from_bytes(packets.read(4), "big")
        if not 0 < header_size < size - 4:
            raise ValueError(f"Missing packet header in {directory}")
        packets.seek(header_size, os.SEEK_CUR)
        for line in rows:
            row = json.loads(line)
            length = int.from_bytes(packets.read(4), "big")
            if not length or length + 4 != row["payload_bytes"] or packets.tell() + length > size:
                raise ValueError(f"Incomplete packet for {row.get('segment_id', row.get('frame_id'))} in {directory}")
            packets.seek(length, os.SEEK_CUR)
            if segments:
                start = row["master_start_frame"]
                captured.update(range(start, start + row["frame_count"]))
            else:
                captured.add(row["frame_id"])
    with (run / "baseline_frames.jsonl").open() as log:
        displayed = {row["frameId"] for row in map(json.loads, log) if row.get("frameId") is not None}
    if not displayed or not displayed.issubset(captured):
        raise ValueError(f"Packet log does not cover all displayed frames in {run}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipeline", nargs="?", default="mesh",
                        choices=("mesh", "meshreduce", "livo", "vivo", "nava", "vega", "nevo"))
    parser.add_argument("--objects", "--object", type=int, choices=tuple(GTAVI_SCENES), default=None)
    parser.add_argument("--trace", type=Path, help="network trace CSV path or name from system/Client/traces")
    parser.add_argument("--camera", default="live", metavar="live|replay|BROADCAST_ID",
                        help="use live head tracking (default), the layout’s fixed path, or a saved run")
    parser.add_argument("--quest-ip", default=os.environ.get("QUEST_IP"),
                        help="headset IPv4 address for trace shaping (default: QUEST_IP)")
    parser.add_argument("--baseline-port", type=int, default=12345)
    parser.add_argument("--hold-first-frame", action="store_true",
                        help="NeVo diagnostic: hold UMA0 ReRF frame 0 with live head tracking")
    args = parser.parse_args()
    if args.trace is not None:
        if not args.trace.is_file() and args.trace.parent == Path("."):
            name = args.trace.name
            args.trace = DEFAULT_TRACE.parent / (name if name.endswith(".csv") else name + ".csv")
        if not args.trace.is_file():
            parser.error(f"trace file does not exist: {args.trace}")
        args.trace = args.trace.resolve()
        if not args.quest_ip:
            parser.error("--trace requires --quest-ip or QUEST_IP")
    if args.hold_first_frame and (args.pipeline != "nevo" or args.objects is not None):
        parser.error("--hold-first-frame selects NeVo UMA0 and requires play nevo without --objects")
    if not 1 <= args.baseline_port <= 65535:
        parser.error("--baseline-port must be between 1 and 65535")
    size = args.objects or 3
    try:
        camera_id = camera_for_play(size, args.camera, args.hold_first_frame)
    except ValueError as error:
        parser.error(str(error))
    scene = GTAVI_SCENES[size]
    if args.hold_first_frame:
        scene = replace(scene, label="GTAVI UMA0", objects=("UMA0",))
    # Use the same 20-second GTAVI presentation and source loops as the Quest
    # launcher. The offline flag on the headset suppresses the questionnaire.
    seconds = 20
    args.fps = 30
    args.python = sys.executable
    args.dataset_root = GTAVI_DATA / "GTAVI_datasets_pcd"
    args.prepared_dir = args.dataset_root / "prepared"
    args.vega_quest_dir = GTAVI_EXPORT / "vega"
    args.nevo_quest_dir = GTAVI_EXPORT / ("nevo-rerf" if args.hold_first_frame else "nevo-proxy")
    args.nava_algorithm = "dp"
    livo_package = GTAVI_DATA / "GTAVI_datasets_rgbd/prepared"
    visual = args.pipeline in VISUAL_BASELINE_CONDITIONS
    profile = {
        "pipeline": args.pipeline, "scene": scene.label, "sceneObjects": list(scene.objects),
        "skybox": scene.skybox, "baselinePort": args.baseline_port,
        "offlineTrajectoryBroadcastId": camera_id,
        "plannedDurationSeconds": seconds, "offlineBenchmarkMode": True,
        "visualBaselineStreamingMode": visual, "fullBandwidthMode": False,
        "viewportPredictionEnabled": visual, "orbitViewCullingEnabled": visual,
    }
    if args.hold_first_frame:
        profile.update(baselineDatasetManifest="nevo-rerf/uma0-hold/catalog.json",
                       plannedDurationSeconds=0, viewportPredictionEnabled=False,
                       orbitViewCullingEnabled=False, viewportTraceEnabled=False)
    if args.pipeline in ("vivo", "nava", "livo"):
        dataset = livo_package.parent if args.pipeline == "livo" else args.dataset_root
        profile["baselineDatasetManifest"] = str(lowest_level_manifest(dataset))
    if args.pipeline in ("vivo", "nava"):
        profile["baselineTileCatalog"] = str(args.prepared_dir / "catalog.json")
    visual_root = args.nevo_quest_dir if args.pipeline == "nevo" else args.vega_quest_dir
    if visual and not (visual_root / "catalog.json").is_file():
        parser.exit(1, f"Missing {args.pipeline} Quest export under {visual_root}\n")

    if args.pipeline == "nevo":
        catalog = json.loads((visual_root / "catalog.json").read_text())
        expected = ("vs4d-nevo-rerf-quest", 3) if args.hold_first_frame else ("vs4d-nevo-rerf-proxy", 4)
        if (catalog.get("format"), catalog.get("version")) != expected:
            parser.exit(1, f"Expected {expected[0]} v{expected[1]} at {visual_root}\n")

        if not args.hold_first_frame and catalog.get("streamIdentity") != "placement":
            parser.exit(1, f"Rebuild {visual_root} for independent NeVo placement streams.\n")

    node_url = f"http://127.0.0.1:{os.environ.get('PORT', '3000')}"
    url = f"{node_url}/api/quest-launch"
    try:
        http_json(url)
        if args.pipeline in ("mesh", "meshreduce"):
            stream = http_json(f"{node_url}/api/health")["streamConfig"]
            segments = stream["totalSegments"]
            duration = segments * stream["segmentDuration"]
            slots = segments * stream["framesPerSegment"]
            if abs(duration - seconds) > 1e-6 or slots != seconds * args.fps:
                parser.exit(1, f"Mesh server is configured for {duration:g} seconds and {slots} slots. "
                            f"Restart the GTAVI server with {seconds} seconds at {args.fps} fps.\n")
    except OSError as error:
        parser.exit(1, f"Start scripts/gtavi_quest.sh server first ({error}).\n")
    if camera_id:
        count = verify_replay_camera(node_url, camera_id)
        print(f"Camera replay: {camera_id} ({count} recorded poses)", flush=True)
    else:
        print("Camera: live headset tracking", flush=True)
    output = QUEST_LAUNCH.parent / "play"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "play.lock").open("a") as lock, ExitStack() as resources:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "Another GTAVI play session is active. Stop it with Ctrl-C first.\n")
        backup = QUEST_LAUNCH.read_bytes()
        data = (json.dumps(profile, indent=2) + "\n").encode()
        if args.hold_first_frame:
            temp = resources.enter_context(tempfile.TemporaryDirectory(dir=output))
            args.nevo_quest_dir = Path(temp)
            prepare_uma0_hold(visual_root, args.nevo_quest_dir)
        media = None
        shaper = None
        published = None
        capture = bool(args.trace and args.pipeline in ("nava", "vivo", "livo"))
        media_dir = output / "media"
        try:
            if args.trace:
                keepalive = cache_sudo(False)
                resources.callback(keepalive.set)
                preparing = json.dumps(dict(profile, studyReady=False)).encode()
                atomic_write(QUEST_LAUNCH, preparing)
                published = preparing
                if http_json(url).get("studyReady") is not False:
                    raise RuntimeError("Node did not close the Quest launch gate. Use scripts/gtavi_quest.sh server.")
                health = http_json(f"{node_url}/api/health")
                results_dir = Path(health["resultsDir"])
                if not results_dir.is_dir():
                    raise RuntimeError(f"Cannot read Quest results directory {results_dir}")
                if capture:
                    media_dir = Path(tempfile.mkdtemp(prefix=f".{args.pipeline}-capture-", dir=results_dir))
            command = quest_media_command(args.pipeline, args, scene, media_dir, seconds * args.fps,
                                          100, livo_package, loop_livo=True, save_packets=capture)
            if capture and args.pipeline == "livo":
                command.extend(["--output-dir", str(media_dir)])
            if command:
                log = output / f"{args.pipeline}.log"
                media = spawn(command, log)
                marker = "Serving HTTP on" if visual else "listening on"
                wait_for_marker(log, marker, media, 120, f"{args.pipeline} media server")
            if args.trace:
                trace_log = output / "trace_player.log"
                shaper = spawn_trace_player(args.trace, args.quest_ip, node_url, trace_log)
                wait_for_marker(trace_log, "armed;", shaper, 120, "trace player")
                print(f"Armed {args.trace.name} for one broadcast. Trace log: {trace_log}", flush=True)
            atomic_write(QUEST_LAUNCH, data)
            published = data
            live = http_json(url)
            if (any(live.get(k) != v for k, v in profile.items())
                    or live.get("studyTrial")
                    or not live.get("studyReady")):
                raise RuntimeError("Node is serving a different profile. Use scripts/gtavi_quest.sh server.")
            print(f"{args.pipeline} ready for {scene.label}. Press A on the Quest. Ctrl-C ends play mode.",
                  flush=True)
            if shaper:
                broadcast_id = wait_for_traced_play(node_url, health.get("currentBroadcastId"),
                                                    results_dir, shaper, media, trace_log,
                                                    nevo_proxy=args.pipeline == "nevo" and not args.hold_first_frame)
                if capture:
                    stop(media, signal_number=signal.SIGTERM)
                    media = None
                    run = results_dir / broadcast_id
                    media_dir.rename(run / "media")
                    verify_media_capture(run, args.pipeline)
                    print(f"Verified packet capture in {run / 'media'}", flush=True)
                if not camera_id and not args.hold_first_frame:
                    print(f"Reuse this live camera path with --camera {broadcast_id}", flush=True)
                return
            if media:
                return media.wait()
            signal.pause()
        finally:
            try:
                stop(shaper, pattern="quest-trace-player.js")
            finally:
                try:
                    stop(media, signal_number=signal.SIGTERM)
                finally:
                    if published is not None and QUEST_LAUNCH.read_bytes() == published:
                        atomic_write(QUEST_LAUNCH, backup)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
