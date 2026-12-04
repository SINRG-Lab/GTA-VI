# MeshReduce rate control for GTA-VI

The opt-in Quest pipeline is `meshreduce`. A scene-level classifier takes fixed-view RGB-D complexity features and the Quest client's causal segment budget. It selects one geometry–texture setting for every object. The server returns the existing Draco geometry and HEVC texture clips for that setting. The Quest adaptation shares transport, decoders, warm geometry and transfer accounting with the mesh player. It queues files in neutral object-name order and commits one scene frame only when all performers have a matching decoded texture and mesh. On a miss, the last complete scene stays on screen while the 20-second presentation clock advances. Earlier captures used independent performer playback.

To regenerate the six-condition scene-level Figure 9 comparison from the existing shared-player results, build and run the replay from the repository root at commit `eb6ce9c` in the CUDA scoring environment.

```bash
dotnet build scripts/quest_abr_replay/Replay.csproj --artifacts-path /tmp/gtavi-scene-replay-build -p:NuGetAudit=false
python -m analysis.gtavi_figure9_scene_meshreduce --dll /tmp/gtavi-scene-replay-build/bin/Replay/debug/Replay.dll
```

The comparison directory ends in `-closed-loop-scene-meshreduce` and contains the updated figure, per-condition deltas, and the held and rescored slots. The replay assumes warm geometry and ideal decoding. The original shared-player results are kept alongside it.

## Run the trained GTAVI scenes

On the training host, use the prepared launcher from the repository root. The argument selects a held-out UMA layout with 3, 6, 9, or 10 objects. The default is the ten-placement scene. The launcher uses a separate files root containing the fitted scene packages and the geometry warm-up plan.

```bash
bash results/meshreduce/gtavi60/start-quest.sh 10
```

The local [training report](../../results/meshreduce/gtavi60/report.json) records the candidate catalog size, training and tuning layouts, selected SVM parameters, and offline diagnostics. The [run bundle](../../results/meshreduce/gtavi60/) also contains the full model, measured profiles, runtime packages, and reproduction script. Results use the mounted 60-frame GTAVI corpus.

## Run the local pilot

The pilot uses the baked GTAVI corpus and a two-object held-out scene, UMA3 and UMA4. From the repository root, after building the updated Quest client, start Node with the pilot's launch profile and prepared file root.

```bash
VS4D_FILES_ROOT="$PWD/files" \
VS4D_QUEST_LAUNCH="$PWD/results/meshreduce/pilot/quest-launch.json" \
node system/Server/server.js
```

Connect the Quest to this server and start the session. The profile sets adaptive bandwidth estimation. The pilot model, profiles, and held-out diagnostics are generated local artifacts. To recreate them in another checkout, use the commands below. The server reports the published scene keys in `/api/health`.

## Prepare and train

Use the repository's mesh-processing Python environment with NumPy, SciPy, scikit-learn, scikit-image, Open3D, trimesh, PIL and OpenCV. The profiler runs on CPU and invokes `draco_decoder` from PATH, or the binary supplied with `--decoder`. Point GTA-VI at the same baked and compressed corpus used for playback. These are the paths for the pilot on this machine.

```bash
export VS4D_BAKED_ROOT=datasets/GTAVI_datasets
export VS4D_COMPRESSED_ROOT=datasets/GTAVI_datasets_compressed
export VS4D_OBJECT_CATALOG="$VS4D_COMPRESSED_ROOT/object_catalog.json"
pilot=results/meshreduce/pilot
settings=(--candidate 240,35,5 --candidate 240,35,12
          --candidate 720,23,5 --candidate 720,23,12)

profile_scene() {
  local out="$1"
  shift
  python -m baselines.MeshReduce.profile --objects "$@" \
    "${settings[@]}" --frames 3 --views 3 --size 128 --output "$pilot/$out.json"
}

profile_scene UMA0 UMA0
profile_scene UMA1-UMA2 UMA1 UMA2
profile_scene UMA0-UMA1-UMA2 UMA0 UMA1 UMA2
profile_scene UMA3-UMA4 UMA3 UMA4

python -m baselines.MeshReduce.controller train \
  --profiles "$pilot/UMA0.json" "$pilot/UMA1-UMA2.json" "$pilot/UMA0-UMA1-UMA2.json" \
  --budgets 8 10 12 15 18 22 25 30 35 40 45 50 55 60 65 70 80 90 100 120 150 180 250 \
  --model "$pilot/model.json"

python -m baselines.MeshReduce.controller validate --model "$pilot/model.json" \
  --profiles "$pilot/UMA3-UMA4.json" --output "$pilot/heldout.json"

python -m baselines.MeshReduce.controller publish --model "$pilot/model.json" \
  --profile "$pilot/UMA3-UMA4.json" --files-root "$PWD/files"
```

Set the Node launch JSON to `{"pipeline":"meshreduce","sceneObjects":["UMA3","UMA4"],"fullBandwidthMode":false}` when creating a new pilot. Each scene package pins a model fingerprint, per-segment classifier coefficients, source frame starts, representation IDs, and measured media sizes. Published geometry and texture links point to the existing corpus. Keep the corpus mounted while serving. Use a separate files root when changing corpora.

## Experimental protocol

- **Candidates.** The tuple order is texture width, HEVC CRF, Draco position-quantization bits. Omitting `--candidate` enumerates the catalog before viewport pruning and applies GTA-VI's headset limits. The pilot deliberately crosses two geometry settings with two texture settings. For a paper experiment, use the common supported catalog, representative training scenes and bandwidths, and the same sampling protocol for training and validation.
- **Features and labels.** The profiler places a fixed camera ring around the baked scene and renders the source meshes against a black background. It computes block-DCT energy of luminance and metric depth, temporal energy from sampled-frame differences, and their spatial/temporal summary statistics. It scores each decoded scene with RGB SSIM averaged across sampled frames and cameras. Payload costs include every geometry frame, the geometry bundle header, and both texture clips. The label is the highest-scoring setting that fits the budget. Below the scene floor, the label is the cheapest setting.
- **Model.** Training fits standardized one-versus-rest RBF SVMs using the ten scene features and log-transformed target Mbps. Publication precomputes the scene-dependent part of the kernel. Node evaluates the remaining budget term at request time. The Quest requests all objects at the predicted setting, including when actual bytes exceed the target. Selection logs and archived manifests record the decision. The validation report gives the SSIM gap, overshoot, and whether any candidate could fit.
- **Scope.** This implements the feature-based controller described in MeshReduce §4 with newly trained weights. The original system controls a merged mesh, supports decimation, and uses H.264. This adaptation uses one shared setting across separately encoded objects, Draco position precision, and HEVC. The equal-surplus GTA-VI ablation is a separate policy. [MeshReduce paper](https://taojin-6.github.io/assets/pdf/MeshReduce_Paper.pdf)
- **Study replay.** Publish a package for each object set in the selected study and provide the same files root to Node. The runner accepts `--conditions mesh meshreduce --offline-benchmark` and supports its existing trajectory-replay option. The analyzer accepts `--quality-conditions mesh meshreduce` and renders both through its mesh path. MeshReduce records uniform object weights for its playback statistics, so use common-view rendered quality, transferred bytes, and scene stalls for comparisons. Its bootstrap manifest initializes playback. Each actual selection uses the live request budget.
