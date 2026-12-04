# NeVo (ORBIT adaptation)

An offline, trace-driven simulator for evaluating the streaming quality of

> Nan Wu, Bo Chen, Ruizhi Cheng, Klara Nahrstedt, Bo Han.
> **"NeVo: Advancing Volumetric Video Streaming with Neural Content
> Representation."** ACM MobiCom 2025.

NeVo itself has no released code. What it streams does:
[ReRF](https://github.com/aoliao12138/ReRF) (CVPR 2023), the streamable-NeRF
representation the paper builds on and benchmarks against, is vendored
unmodified under `rerf/` and is what every stage here loads, renders and
measures. `rerf/PATCHES.md` records exactly what was and was not touched.

NeVo streams NeRF content rather than point clouds or meshes, so unlike every
other baseline in this repo it needs a *neural* volumetric video to stream.
ReRF's own dataset is licence-gated, so we train ReRF ourselves on
`ORBIT_datasets_gaussian` -- see `rerf/DATA.md`, and note the NeVo paper does
the same substitution for two of its six datasets.

### GTAVI Quest 3 evaluation decision · 2026-12-01

GTAVI playback uses version-4 bundles of pre-rendered 320 × 320 RGBA views. Each placement has its own model URL and two one-second segment URLs. Each segment bundle has the exact HTTP body size of the corresponding native ReRF segment and contains that placement’s display views. When both copies of a subject are selected, the Quest downloads both streams. Each placement fetches its model on first use and its own first segment when entering the second half of a loop without a buffered predecessor. Display yaw affects only which PNG the Quest decodes. Earlier version-2 sessions transferred individual PNG files.

Build the media from the matching GTAVI exports with `python -m baselines.NeVo.orbitnevo.quest_proxy results/gtavi-quest/nevo results/gtavi-quest/nevo-rerf results/gtavi-quest/nevo-proxy`.

Three-object on-device ReRF playback stalled in run `quest3_20261201-174819`. We isolated UMA0 and held frame 0 with head tracking enabled. The headset wrote the following checkpoints to each run’s `client_log.jsonl` (wall time, ms).

| Quest run | Buffer allocation | CPU decode | Scratch allocation | GPU submit | Upload through GPU readback | First draw |
|---|---:|---:|---:|---:|---:|---|
| `quest3_20261201-180135` | 0.36 | 47.81 | 0.04 | 4.35 | 273.45 | Fence query failed |
| `quest3_20261201-180145` | 0.16 | 45.82 | 0.03 | 3.87 | 39.89 | Fence query failed |

Both keyframes reconstructed on the headset. The first-draw probe raised a Unity `NotSupportedException` when polling an async-compute fence, and the diagnostic exited. First-draw latency and the cause of the three-object stall remain unknown. We chose PNG replay because we did not obtain sustained end-to-end playback with the evaluated implementation. The paper describes an edge GPU renderer and headset reprojection. Our standalone test and PNG fallback are implementation choices for this evaluation.

**Decision records.** For each presentation, the Quest writes the logical and active segment, selected objects and yaw indices, displayed frame, pose, and repeat/drop decisions to `server_results/<broadcast-id>/baseline_frames.jsonl`. The evaluation harness archives the catalog and asset hashes and writes `frame_selections.jsonl` with the selected PNG paths. GTAVI quality replay uses the recorded performer selection, displayed frame, and continuous head pose to reconstruct the original compressed ReRF content on the PC. The recorded PNG yaw identifies the mobile view. For v4, `rerfRequiredSegmentBytes` records nominal model and segment demand per requested logical window, including dependency fetches. Dividing by the requested source duration yields demand at 30 fps. `rerfCompletedAndPartialBytes` counts network body bytes observed for models and segments, including canceled transfers. `questAssetBytes` records the selected PNGs decoded for presentation. The headset timing includes preview decoding and display. Original ReRF decode and ray-march times are measured only by the native diagnostic.

**Methods wording (LaTeX)**

> For NeVo~\cite{wu2025nevo}, our standalone Quest~3 implementation did not sustain end-to-end playback of the selected ReRF content at the evaluated quality settings. The headset played pre-rendered PNG views. For offline quality evaluation, we decoded the corresponding selected ReRF content on a workstation and rendered each displayed source frame from the recorded headset pose.

## Status

Built and verified so far -- **steps 1 and 2 of the pipeline, the importance
CDF, and a basic offline evaluation**, which is the evidence the rest of the
design rests on:

1. **Load** a ReRF feature voxel grid and its motion vectors (`nevo/sequence.py`).
2. **Score** every feature voxel's neural visibility by instrumenting ray
   marching to emit `T_i * alpha_i` per sample and scatter-maxing it into a
   per-voxel buffer (`nevo/importance.py`), then take the CDF (`nevo/cdf.py`).
3. **Reward viewpoint-aware selection** by measuring the fraction of actual-
   viewport neural visibility retained by blocks chosen at the predicted
   viewport (`nevo/viewpoint_reward.py`). This is bounded in `[0, 1]` and
   penalises a miss in proportion to its real contribution to the rendered
   image rather than treating every voxel or every degree equally.

Plus a viewer (`orbitnevo/render_frames.py`, `orbitnevo/live_demo.py`,
`orbitnevo/report.py`) that plays the trained sequence back with the filtering
switchable, and two things needed to know whether step 2 is worth building
on:
`nevo/render.py` renders a reloaded frame against its training image (does
step 1 rebuild the checkpoint correctly?), and `nevo/filtering.py` +
`orbitnevo/filter_sweep.py` drop the sub-threshold voxels and score the result
(does the metric actually identify what is safe to discard?).

Not built yet, deliberately, pending the verification below:

4. Packetize surviving voxels (contiguous-block vs. interleaved mapping).
5. Simulate arrival: bandwidth trace -> queueing delay, loss trace -> drops,
   plus RTT/2, with a 33 ms deadline.
6. Recover missing voxels (VRM: 3D CNN over 3x3x3 neighbours x 9 history
   frames -> LSTM, with an availability-mask channel).
7. Render at the trace viewport; SSIM and LPIPS against the unfiltered grid.

## What the verification says

Full write-up in `RESULTS.md`; look at it before building on the paper's
numbers. The short version:

- The instrumentation is faithful: our marched weights match ReRF's own
  forward pass exactly, and reloaded frames render within a dB of what the
  trainer logged.
- The long tail is real and the mechanism works, at roughly the scale claimed.
  At the SSIM >= 0.98 bar the paper uses, filtering by neural visibility drops
  **49-56%** of the non-empty feature voxels at ReRF's own 8^3 codec block
  (two objects), **64%** at a 4^3 unit, and **69%** on a better-reconstructed
  version of the same subject.
- **Caveat that matters for step 3:** the SSIM >= 0.98 bar those figures use
  passes renders with plainly visible 8^3 block artefacts. SSIM forgives
  spatially coherent error, which is exactly what dropping a block produces.
  Fit the threshold against LPIPS, not SSIM alone.
- The specific figure "~60% of voxels below 0.025" is *not* an invariant. It
  slides from 42% to 77% purely with the granularity at which a "feature
  voxel" is defined, which the paper does not pin down -- and the paper itself
  fits its threshold to an SSIM target rather than fixing it at 0.025 (on this
  content the fitted value is 0.2, eight times the quoted one). Treat the
  quality bar as the claim and the threshold as an output.

## Layout

```
rerf/                  vendored ReRF, unmodified (see rerf/PATCHES.md)
  configs/nevo/        generated training configs
nevo/                  the simulator, no ORBIT or harness dependencies
  rerf_env.py          make `import lib.dvgo` work outside upstream's wrapper
  cameras.py           rig geometry and the world -> normalised transform
  sequence.py          step 1: feature voxel grids + motion vectors
  blocks.py            ReRF's 8^3 codec block geometry and occupancy
  importance.py        step 2: instrumented ray marching -> per-voxel weights
  viewpoint_reward.py  predicted-vs-actual viewport reward
  viewports.py         synthetic viewports and 6DoF trace decoding
  cdf.py               streaming CDF accumulation and the Figure 7 plot
  render.py            render a loaded frame; check it reloaded correctly
  filtering.py         drop the sub-threshold voxels and score what changed
orbitnevo/             ORBIT-corpus adapters and CLIs
  prepare.py           ORBIT -> ReRF-trainable NHR corpus
  train.py             drive ReRF training over a corpus
  importance_cdf.py    steps 1-2 end to end
  filter_sweep.py      what each threshold drops, and what it costs in SSIM
  render_frames.py     render the plain-ReRF and visibility-filtered conditions
  live_demo.py         stream those frames to a browser as MJPEG
  offline_evaluation.py summarize the fixed 30-frame runs and viewpoint reward
  export_quest.py       transparent 30-frame Quest sprite export
  rerf_cli.py          run ReRF's own compress.py / rerf_render.py
  rd_sweep.py          bytes (real encoder) against quality, per threshold
  report.py            static page: the viewer, plus every other output
nevo_tests/            unit tests; the model-dependent ones skip without a run
```

## Environments

This baseline needs **two**, and that is not incidental. ReRF's entropy coder
`ac_dc/` ships only as a CPython 3.8 binary with no sources, and importing
`lib.dvgo` pulls it in — so anything touching a ReRF model runs on 3.8, while
this repo itself requires 3.10+.

| Stage | Environment | Why |
| --- | --- | --- |
| `orbitnevo/prepare.py` | repo env (`conda activate pytorch`, 3.10) | reuses DeltaStream's nvdiffrast rasteriser and this repo's 3.10-only type syntax |
| everything else | `conda activate nevo` (3.8) | ReRF's `ac_dc` binary |

Creating the `nevo` environment:

```bash
conda create -y -n nevo python=3.8
conda activate nevo
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install torch_scatter -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
pip install "numpy<2" "mmcv==1.7.2" imageio imageio-ffmpeg opencv-python-headless \
            tqdm ipdb lpips pytorch_msssim bitarray scipy matplotlib einops pandas pytest
```

Torch 2.4.1 is the newest release that still builds for Python 3.8 *and* has
`sm_89` kernels for this box's RTX 4090s; upstream's pinned torch 1.12.1+cu116
predates Ada and will not run here at all. `mmcv==1.7.2` is for `mmcv.Config`,
which `run.py` uses (mmcv 2.x moved it to mmengine).

## Usage

Build a ReRF-trainable corpus from `ORBIT_datasets_gaussian` (repo env). With
no `--objects` it prepares the scene configured in `vstream/config.py`, like
every other baseline here:

```bash
conda activate pytorch
python -m baselines.NeVo.orbitnevo.prepare --output-dir ~/nevo_data_g
```

30 frames x 8 calibrated views per object, cropped to the subject's silhouette
and resampled to 1280x960. The crop matters: the corpus frames the whole
60-degree stage, so a standing subject is only ~25% of the frame height and
~6% of the pixels, and ReRF trains at 960x720. Cropping to the silhouette
union (3550x2662 for `basketball`) lifts that to ~9% of pixels and ~72% of
frame height without touching the calibration -- the crop goes into the
intrinsics.

There is a second source, `--source mesh`, which rasterises ORBIT's textured
OBJ sequences on an arbitrary rig (48 views over four elevations by default)
using DeltaStream's nvdiffrast renderer. Better training data -- the prepared
corpus puts all 8 views on one horizontal ring, which leaves a NeRF free to
invent geometry above and below the subject -- but no longer the same pixels
the other baselines see. `RESULTS.md` reports both.

Train the ReRF sequence (nevo env), one object at a time:

```bash
conda activate nevo
python -m baselines.NeVo.orbitnevo.train \
    --corpus ~/nevo_data_g/basketball --expname basketball --frames 24
```

Score the voxels and build the CDF:

```bash
python -m baselines.NeVo.orbitnevo.importance_cdf \
    --config baselines/NeVo/rerf/configs/nevo/basketball.py \
    --out ~/nevo_results/basketball --viewports 300 --block-size 8 --verify
```

`--verify` checks that this module's transcription of ReRF's ray marching
returns exactly the weights the vendored model does; `--block-size` chooses
the granularity a "feature voxel" means (8 is ReRF's codec block, 1 is a
single grid entry).

Sweep the filtering threshold against the quality bar:

```bash
python -m baselines.NeVo.orbitnevo.filter_sweep \
    --config baselines/NeVo/rerf/configs/nevo/basketball.py \
    --out ~/nevo_results/basketball
```

### ReRF's own codec and renderer

The baseline NeVo is measured against is plain ReRF, and upstream can produce it
end to end: `codec/compress.py` writes the compressed bitstream and
`rerf_render.py` decodes it and renders a 360-degree orbit. `orbitnevo/rerf_cli.py`
runs either one with the environment already set up, so no `LD_LIBRARY_PATH`
incantation is needed:

```bash
python -m baselines.NeVo.orbitnevo.rerf_cli codec/compress.py \
    --model_path ~/nevo_runs/g_basketball --expr_name rerf \
    --quality 99 --pca --pca_chs 7,13 --frame_num 30
python -m baselines.NeVo.orbitnevo.rerf_cli rerf_render.py \
    --config configs/nevo/g_basketball.py \
    --compression_path ~/nevo_runs/g_basketball/rerf \
    --render_360 30 --render_views 8 --pca --pca_chs 7,13
```

Three things worth knowing:

- **`--pca` enables PCA during compression.** The shared decoder reads the
  channel groups and motion files produced by the encoder.
- **`--render_360` must not exceed the number of compressed frames.** Frame ids
  wrap on `cfg.frame_num`, but the decode stream is pulled sequentially, so
  asking for more exhausts the iterator.
- **`--render_views 8` renders a real yaw ring for every temporal frame.** The
  output is time-major under `render_views_rerf_30x8`: files 0-7 are the eight
  yaws of frame 0, 8-15 are frame 1, and so on. Upstream's original loop tied
  angle to time and covered only 0-29 degrees in a 30-frame clip.
- **The bitstream is the whole deliverable.** A 30-frame object is ~25 MB of
  `.rerf` files plus a 90 kB colour MLP, against ~19 GB of training checkpoints
  -- roughly 800x. It decodes and renders without them, so the checkpoints can be
  deleted once an object is compressed. NeVo's sequence loader reads the published `rerf/` stream
  when the training checkpoints are absent. Keep the effective config and camera
  metadata alongside it. Image-quality comparisons also use reference images.
  To score the decoded representation while both copies exist, pass
  `--stream-dir <run>/rerf` to `orbitnevo.filter_sweep`. Its dropped-block
  fraction measures selection, while transmitted bytes depend on encoding.

Two upstream calls fail against modern dependencies and are patched at runtime by
`nevo/rerf_env.py:patch_dependencies` rather than by editing more of `rerf/`:
`np.bool` (removed in numpy 1.24) in `codec.compress_utils.decode_pca`,
which every decode goes through, and `imageio.imwrite` on the single-channel depth
maps `rerf_render.py` writes. Without the first, `compress.py` truncates the
bitstream to one frame; without the second, rendering dies after the first frame.

### Watch it

Build and serve the page:

```bash
python -m baselines.NeVo.orbitnevo.render_frames \
    --config baselines/NeVo/rerf/configs/nevo/g_basketball.py
python -m baselines.NeVo.orbitnevo.report --out ~/nevo_report --serve 8752
```

`render_frames.py` writes the conditions the page compares -- plain ReRF and each
visibility-filtered threshold, plus the captured camera -- and `live_demo.py`
streams them as MJPEG (`--nevo-only` for just NeVo's output).

Nothing renders NeRF in a browser and this simulator has no live path by
design, so the page indexes into precomputed renders along the two axes a viewer
moves along, time and viewpoint.

Below the player the same page carries the diagnostics: the prepared views and
their mattes, each trained frame rendered from its reloaded checkpoint beside
its training image, a novel viewpoint the rig never saw, the filtering
difference amplified, and the CDF plots and threshold tables with the numbers
behind them. Pass `--skip-render` to build only the parts that need no GPU;
`--clean` rebuilds the thumbnails and leaves the playback grid alone.

Tests:

```bash
conda activate nevo
python -m pytest baselines/NeVo/nevo_tests -q
```

The model-dependent cases skip unless a trained sequence is present; point
`NEVO_TEST_CONFIG` at one to override which.

### Fixed 30-frame offline evaluation

The nine supplied runs are consumed in place; nothing is copied into the repo
and this command does not touch the Quest launch profile or user-study plan:

```bash
python -m baselines.NeVo.orbitnevo.offline_evaluation \
  --run-root datasets/nevo_runs \
  --output-dir results/nevo-offline
```

Each `g_<object>` directory must contain the compressed `rerf/` stream and 30
RGB/depth pairs under `render_360_rerf_30/`. The JSON/CSV report counts the real
ReRF frame payloads and one-time colour-network/header payload rather than the
much smaller JPEG previews.

Viewpoint reward uses the `scores_<frame>.npy` matrices optionally written by
`orbitnevo.importance_cdf`. Point `--importance-root` at their parent directory
to add oracle, mean cross-view, fifth-percentile, and worst-case reward to the
same report:

```bash
python -m baselines.NeVo.orbitnevo.offline_evaluation \
  --importance-root /path/to/nevo_importance \
  --output-dir results/nevo-offline
```

This is an offline robustness measurement, not a claim that the supplied JPEG
orbit is a free-viewpoint client. The actual renderer remains ReRF; the JPEGs
are verification output only.

### Quest sprite playback (version 2)

The original mobile exporter uses eight yaw renders per temporal frame as
cropped RGBA sprites and places them at the object's real corpus world bounds.
At each one-second request, Quest downloads the yaw nearest the predicted
headset position and turns that sprite toward the live stereo camera. It gives
correct fronts/backs, scene layout, head-tracked perspective and occlusion, but
no within-object parallax. Telemetry records the corresponding compressed ReRF size and the portable PNG bytes separately.

Generate the eight-view renders for each trained object first (repeat with each
config/run name):

```bash
conda activate nevo
python -m baselines.NeVo.orbitnevo.rerf_cli rerf_render.py \
  --config datasets/nevo_runs/g_basketball/config.py \
  --compression_path datasets/nevo_runs/g_basketball/rerf \
  --render_360 30 --render_views 8 \
  --output_dir "$PWD/results/nevo-renders/g_basketball/render_views_rerf_30x8" \
  --pca --pca_chs 7,13
```

Export all nine objects:

```bash
conda activate pytorch
python -m baselines.NeVo.orbitnevo.export_quest \
  --run-root datasets/nevo_runs \
  --render-root results/nevo-renders \
  --corpus-root datasets/nevo_data_g \
  --output-dir results/nevo-quest
```

Serve the generated assets on the port in the isolated launch profile:

```bash
python -m http.server 12347 --directory results/nevo-quest
```

In another terminal, start Node with NeVo's profile. This leaves the normal
`system/Server/quest-launch.json` untouched:

```bash
VS4D_QUEST_LAUNCH="$PWD/baselines/NeVo/quest-launch.offline.json" \
  node system/Server/server.js
```

Build/install the Quest client after adding this baseline, launch it, and press
A. The client downloads `nevo-quest/catalog.json`, prebuffers all selected
objects, hides their mesh previews, and plays exactly 30 frames at 30 fps.
Edit `sceneObjects` in `quest-launch.offline.json` to test a smaller set; using
one object is useful for the first headset smoke test.

### Fixed-quality 20-second Quest streaming

`visualBaselineStreamingMode` changes the mobile path from a one-time prebuffer
to rolling one-second delivery. Segment zero is the startup buffer; while its
30 frames play, the next 30-frame segment is fetched. Source frames loop every
second for the configured 20-second presentation window. There is deliberately
no ABR: selected objects always use the one exported quality, and a segment that
misses its deadline produces measured repeated frames.

Before every segment request, the Quest combines its live and one-second-ahead
predicted frusta, downloads only conservatively visible scene objects, and for
each object downloads only the nearest of eight ReRF yaws. This is an object-
and-view mobile approximation of NeVo's viewpoint-aware neural visibility
selection. It does **not** turn the RGBA export into the paper's feature-voxel
bitstream or run ReRF on Android.

For one manual three-object smoke test, serve `results/nevo-quest` and start
Node with `quest-launch.streaming.json`. For the complete, isolated Vega/NeVo
experiment (three scenes x two network traces x two methods), use:

```bash
# Node must use system/Server/quest-launch.json; the runner updates and restores it.
node system/Server/server.js

# In a second terminal. The runner starts/stops the static media server and shaper.
python scripts/visual_baseline_streaming.py \
  --participant vn00 --participant-index 0 --quest-ip 192.0.2.2
```

No separate static-server or export command is needed for this mode. On its
first invocation the runner checks the version-2 eight-yaw catalog, renders
only missing scene objects across the two GPUs, exports the Quest assets, and
then runs the normal twelve-trial schedule. Later invocations reuse that work.

The run contains twelve 20-second trials and skips questionnaires. Both methods
replay the matching retained `p00-offline` trajectory in every scene/trace
pair; neither records a new path. Press A when the host marks the trial ready.
The scene-relative Open3D camera path then drives the Quest rig for 20 seconds,
independent of the current tracking-space origin. Results go under
`results/visual_baseline_streaming/<participant>/`.

Each trial retains normalized presentation selections, its catalog snapshot,
the source trajectory JSON/provenance/viewport CSV, its actually applied Quest
viewpoints, and SHA-256 hashes for all scene assets; it intentionally has no
`packets.v4ds`. The following packet-free evaluation command uses the analysis tools at commit `eb6ce9c`.

```bash
python analysis/offline_benchmark.py \
  --study-root results/visual_baseline_streaming \
  --participant vn00 --quality --require-lpips
```

The default NeVo quality path does not grade the pre-rendered sprites. It
sequentially decodes the compressed ReRF data in `nevo_runs`, renders each
selected object at the displayed source frame and the shared Quest center-eye
pose, and caches transparent full-viewport renders under the benchmark output.
This preserves the trial's logged object availability, freezes, and timing while
evaluating NeVo's neural representation at the real headset trajectory. Pass
`--recorded-viewpoints` to use each method's own logged trajectory instead of
the default first-trial shared trajectory. Pass `--nevo-render-mode quest-assets`
only when the objective is to reproduce the pixels of the Android nearest-yaw
approximation.

## What this deliberately does not do

- **No live NeRF decoding on Quest.** The Quest path streams the portable 2.5D
  rendering approximation. Exact ReRF rendering is performed offline from the
  retained Quest poses; it is not a decoder running on Android or a condition in
  the normal four-method `scripts/user_study.py` plan.
  The paper's own headset client does not exist here.
- **No 3DGS.** The paper explicitly scopes it out (section 2.2) on the grounds
  that 3DGS needs more bandwidth than NeRF for comparable quality; this repo's
  `baselines/Vega` covers 3DGS streaming.
