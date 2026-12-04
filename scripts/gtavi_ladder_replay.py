"""Replay a captured GTA-VI ladder and Quest ABR with recorded per-segment inputs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def replay(run, work):
    import open3d as o3d
    from vstream.ladder.create_ladder import compute_object_weight, normalize_weights
    from vstream.rendering import object_view_stats
    from vstream import config
    from vstream.ladder import ladder_service
    from vstream.ladder.encoded_rates import encoded_mbps
    from vstream.object_instances import source_object_name

    metadata = read(run / "run.json")
    cfg = metadata["clientConfiguration"]
    if (metadata["pipeline"] != "mesh" or cfg.get("orbitViewCullingEnabled")
            or cfg.get("ablationVariant") or cfg.get("groundTruthBandwidthMode")):
        raise ValueError("Replay expects the regular GTA-VI mesh controller in causal bandwidth mode")
    count = metadata["streamConfig"]["totalSegments"]
    selections = [read(run / "selections" / f"selection_{i:04}.json") for i in range(count)]
    archived = [read(run / "manifests" / f"segment_{i:04}.json") for i in range(count)]
    feedback = subprocess.run(
        ["node", "-e", """
          const {ladderBandwidth} = require('./system/Server/ladder-bandwidth');
          const rows = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
          console.log(JSON.stringify(rows.map(s => ladderBandwidth({
            bandwidthBudget: s.bitrateBudget, safeSceneMbps: s.safeSceneMbps, estimatedBandwidth: s.estimatedBandwidth,
            inflightSegmentsAtSelection: s.inflightSegmentsAtSelection
          }))));
        """], input=json.dumps(selections), capture_output=True, text=True, check=True, cwd=ROOT)
    budgets = json.loads(feedback.stdout)
    project = ROOT / "scripts/quest_abr_replay/Replay.csproj"
    build = work / "build"
    subprocess.run(["dotnet", "build", str(project), "--artifacts-path", str(build),
                    "-p:NuGetAudit=false", "--nologo"], check=True)
    executable = build / "bin/Replay/debug/Replay.dll"

    def choose(menus):
        payload = [dict(manifest=menu, selection=sel) for menu, sel in zip(menus, selections, strict=True)]
        path = work / "decisions.json"
        path.write_text(json.dumps(payload))
        return json.loads(subprocess.check_output(["dotnet", str(executable), str(path)], text=True))

    old = choose(archived)
    for decision, selection in zip(old, selections):
        expected = {n: v["repId"] for n, v in selection["objects"].items() if v["decision"] == "download"}
        if decision["selected"] != expected:
            raise ValueError(f"Quest replay differs from the recorded selection in segment {decision['segment']}")
    # Start from the actual bootstrap menu. Its pose file can subsequently be
    # replaced by the segment-0 selection pose, and initial state can predate the run.
    # The bootstrap candidate set is recorded; reprice it before the first decision.
    menus = [archived[0]]
    ladder_service._load_once()
    # Historical bootstraps can offer geometry that the current controller
    # excludes. Rebuild those with the earliest recorded pose and no feedback.
    if any(rep["knobs"]["qp"] < config.GTAVI_MESH_MIN_QP
           for obj in menus[0]["objects"].values() for rep in obj["representations"]):
        bootstrap = ladder_service.handle_request(dict(
            current_seg_id=0, last_seg_id=-1, view_seg_id=0,
            objects=metadata["sceneObjects"], view_dir=str(run / "viewpoints"),
            state_path=str(work), files_root=str(work),
            requests_path=str(run / "bitrate_intervals.jsonl")))
        menus[0] = read(Path(bootstrap["mpd_path"]))
    if config.QUALITY_ESTIMATOR == "foreground-ssim":
        import pandas as pd
        for obj in menus[0]["objects"].values():
            reps = obj["representations"]
            qualities = ladder_service.CTX.q_model.predict(pd.DataFrame([rep["knobs"] for rep in reps]))
            for rep, quality in zip(reps, qualities, strict=True):
                rep["predicted"]["quality"] = float(quality)
    if config.USE_ENCODED_RATES:
        menus[0]["bitrateSource"] = "encoded"
        for name, obj in menus[0]["objects"].items():
            spec = config.OBJECT_SPECS[source_object_name(name)]
            for rep in obj["representations"]:
                k = rep["knobs"]
                rep["predicted"]["bitrate_mbps"] = encoded_mbps(
                    spec, obj["start_number"], config.N_FRAMES, config.FPS,
                    k["resolution"], k["crf"], k["qp"])
    bootstrap_state = work / "state_0000.json"
    if not bootstrap_state.exists():
        state = {"prev_kept_ids": {n: [r["id"] for r in obj["representations"]]
                                   for n, obj in menus[0]["objects"].items()}}
        bootstrap_state.write_text(json.dumps(state))
    for t in range(1, count):
        result = ladder_service.handle_request(dict(
            current_seg_id=t, last_seg_id=t-1, view_seg_id=t-1,
            objects=metadata["sceneObjects"], view_dir=str(run / "viewpoints"),
            state_path=str(work), files_root=str(work),
            requests_path=str(run / "bitrate_intervals.jsonl"), **budgets[t-1]))
        menu = read(Path(result["mpd_path"]))
        if menu["qualityEstimator"] != config.QUALITY_ESTIMATOR:
            raise ValueError("Generated manifest used a different quality model")
        if set(menu["objects"]) != set(metadata["sceneObjects"]):
            raise ValueError(f"Replay layout differs at segment {t}")
        # Validate against this pose with only active sources participating in
        # occlusion. Historical subset menus also raycast absent performers.
        names = metadata["sceneObjects"]
        sources = {source_object_name(n) for n in names}
        context = ladder_service.CTX
        active = [(name, scene) for name, scene in zip(context.object_templates, context.scenes, strict=True)
                  if name in sources]
        cam = o3d.io.read_pinhole_camera_parameters(str(run / "viewpoints" / f"segment_{t-1:04}.json"))
        distances, portions = object_view_stats([scene for _, scene in active], cam,
                                               config.VIEW_RAYCAST_W, config.VIEW_RAYCAST_H)
        raw = {name: compute_object_weight(portion, distance)
               for (name, _), distance, portion in zip(active, distances, portions, strict=True)}
        expected = normalize_weights({name: raw[source_object_name(name)] for name in names})
        if any(abs(menu["objects"][n]["weight"] - expected[n]) > 1e-5 for n in names):
            raise ValueError(f"Active camera weight mismatch in segment {t}")
        menus.append(menu)
    fixed = choose(menus)
    return dict(broadcast=run.name, qualityEstimator=config.QUALITY_ESTIMATOR, bitrateSource="encoded bytes" if config.USE_ENCODED_RATES else "model", trajectory=cfg.get("offlineTrajectoryBroadcastId"),
                protocol="Recorded request budgets, overlap, buffer levels and viewpoints. Production ladder and Quest MCKP selector.",
                originalDecisionsMatched=len(old), segments=[
                    dict(segment=t, budgetMbps=sel["bitrateBudget"],
                         previousFeedback=budgets[t-1] if t else None,
                         previous=before["selected"], fixed=after["selected"],
                         previousSelectedMbps=before["selectedMbps"], fixedSelectedMbps=after["selectedMbps"])
                    for t, (sel, before, after) in enumerate(zip(selections, old, fixed, strict=True))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("broadcast")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = ROOT / "system/Server/server_results" / args.broadcast
    with tempfile.TemporaryDirectory(prefix="gtavi-ladder-") as tmp:
        # Configure every packaging and state path before the first vstream import.
        os.environ["VS4D_FILES_ROOT"] = tmp
        result = replay(run, Path(tmp))
    directory = "ladder-replay-encoded" if result["bitrateSource"] == "encoded bytes" else "ladder-replay"
    if result["qualityEstimator"] == "foreground-ssim":
        directory += "-foreground-ssim"
    output = args.output or ROOT / "results/gtavi-quest" / directory / (run.name + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Matched {result['originalDecisionsMatched']} archived selections. Wrote {output}")


if __name__ == "__main__":
    main()
