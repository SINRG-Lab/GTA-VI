# GTA-VI

Artifact for paper **TriVo: Revisiting Triangle Meshes for Practical and Efficient Volumetric Video Streaming.**

The repository contains the data-preparation and encoding pipeline, 
learned RD predictor, global adaptation, a Node.js server, 
one Unity client for Quest 3 and Android phones, evaluation scripts, and the MeshReduce, LiVo, NAVA, NeVo, Vega, and ViVo baselines used for comparison.

GTA-VI author and contact details are omitted. Third-party code retains its original citations and license notices.

## Repository layout

- `vstream/`: compression, feature extraction, model training, ladder optimization, and evaluation.
- `system/Server/`: streaming server and experiment orchestration.
- `system/QuestClient/`: shared Unity project for Quest 3 (OpenXR) and Android phones (touch).
- `scripts/`: dataset preparation, experiments, and figure generation.
- `baselines/`: baseline implementations and method-specific instructions.

Experiment datasets, encoded streams, model checkpoints, run logs, and participant records are external. Configure external data locations with environment variables. The Unity project includes its startup scene and static preview assets.

## Requirements

- Python 3.10 or newer
- Node.js and npm
- Unity 6000.5.6f1 with Android Build Support, SDK, NDK, OpenJDK, and the project’s OpenXR packages
- FFmpeg, Draco, and VCA
- Python packages: `open3d`, `pymeshlab`, `pulp`, `joblib`, `scikit-learn`, `lightgbm`, `opencv-python`, `scikit-image`, `imageio`, `matplotlib`, `seaborn`, `pandas`, `trimesh`, and `tqdm`
- `lpips` for perceptual-quality evaluation

Install the Node.js dependencies from the repository root:

```bash
npm ci --prefix system/Server
```

## Configuration

Run the commands below from the repository root. The server and Python pipeline use the existing `VS4D_` environment variables. The main settings are:

| Variable | Default |
|---|---|
| `VS4D_FILES_ROOT` | `<repo>/files` |
| `VS4D_RESULTS_ROOT` | `<repo>/results` |
| `VS4D_DATASETS_ROOT` | `<repo>/datasets` |
| `VS4D_BAKED_ROOT` | `<datasets-root>/baked` |
| `VS4D_COMPRESSED_ROOT` | `<datasets-root>/compressed` |
| `VS4D_MODELS_ROOT` | `<compressed-root>/models` |
| `VS4D_DRACO_BUILD` | `<repo>/third_party/draco/build` |
| `VS4D_VCA_BIN` | `<repo>/third_party/VCA/build/source/apps/vca/vca` |
| `VS4D_SYSTEM_ROOT` | `<repo>/system` |

See `vstream/config.py` for the complete set of runtime parameters. Network addresses and dataset paths in the Quest and server configuration files are placeholders and must be set for the target environment.

## Core pipeline

1. Place the baked GTA-VI mesh and texture sequences under `datasets/baked/<object>/`. Select the paper’s 60-frame object catalog and encode the geometry and textures:

   ```bash
   export VS4D_OBJECT_CATALOG="$PWD/vstream/gtavi_objects.json"
   export VS4D_GTAVI_CORPUS=1
   VS4D_DO_DECODE=1 bash scripts/compress_geometry_all.sh
   VS4D_DO_DECODE=1 bash scripts/compress_texture_all.sh
   python -m vstream.features.megamanifest --out_dir "${VS4D_COMPRESSED_ROOT:-${VS4D_DATASETS_ROOT:-$PWD/datasets}/compressed}"
   ```

2. Extract features, collect rate-distortion data, and train the models:

   ```bash
   bash scripts/extract_features_all.sh
   bash scripts/collect_data_all.sh
   bash scripts/prepare_data_all.sh
   bash scripts/train_all.sh
   ```

3. Start the streaming server. The GTA-VI launcher uses measured encoded rates and the bundled foreground-SSIM calibration by default. It keeps its media cache under `results/meshreduce/gtavi60/runtime` unless `VS4D_FILES_ROOT` is set.

   ```bash
   PYTHON_BIN=/path/to/python bash scripts/gtavi_quest.sh server
   ```

4. Set `serverUrl` in `system/QuestClient/Assets/Resources/quest-client.json` to the server’s LAN address and set `baselineHost` when using a TCP baseline. From `system/QuestClient`, set `ANDROID_NDK_HOME` to Unity’s NDK and run `bash Native~/build_android.sh --use-bundled-livo`. Open that same folder in Unity and switch the build platform to Android. Leave `displayMode` at `auto`.

   | Device | Unity menu | Output |
   |---|---|---|
   | Quest 3 | VS4D → Build Development APK | `Builds/QuestClient.apk` |
   | Android phone | VS4D → Build Flatscreen APK | `Builds/FlatscreenClient.apk` |

   Both targets use the same server, streaming code, and asset tree. Each build command selects its own manifest and XR settings. See the [Unity client guide](system/QuestClient/README.md) for device setup and touch controls.

5. Evaluate a recorded run:

   ```bash
   python -m vstream.evaluation.QoE_full \
     --run-dir system/Server/server_results/<run-id> \
     --output-dir results/<run-id>
   ```

Detailed baseline instructions are provided in each directory under `baselines/`.

## Verification

Run the lightweight server checks with:

```bash
node system/Server/test_quest_trace_player.js
node system/Server/test_offline_trajectory.js
```

Python and Unity tests are located beside their respective implementations. Full experiments additionally require the external datasets, tools, models, and target hardware described above.
