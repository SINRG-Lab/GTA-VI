# Vega (ORBIT adaptation)

A lean baseline implementing the core techniques of:

> Gunjoong Kim, Seonghoon Park, Jeho Lee, Chanyoung Jung, Hyungchol Jun, Hojung Cha.
> **"Vega: Fully Immersive Mobile Volumetric Video Streaming with 3D Gaussian Splatting."**
> ACM MobiCom 2025.

Vega is a 3D Gaussian Splatting (3DGS) volumetric video system, structurally
different from every other baseline in this repo (which stream Draco-encoded
point clouds or HEVC-encoded RGBD video). This directory only implements the
paper itself, driven by the real ORBIT corpus:

- **Mobile-friendly 3DGS video encoding** (paper §5): Group-of-Volumes (GOV)
  key/residual structure, hierarchical color encoding (Instant-NGP-style big
  hash for key frames / tiny hash for residual frames + a shared MLP),
  dynamicity-based object filtering (Eq. 1-4), and a greedy GOV
  rate-distortion optimizer (Eq. 5-7).
- **View-adaptive rendering pipeline** (paper §6): object-level early culling
  against the view frustum, and priority-based task scheduling across
  simulated CPU/GPU/NPU processors under a per-frame deadline (Eq. 8-9),
  using per-task latencies **actually measured** on this workstation's GPU/CPU
  (see `vega/profiling.py`) rather than a real mobile SoC.

## Quest scope

Vega now has a deliberately bounded Quest client for objective evaluation.
It is available only as `pipeline: "vega"` with `offlineBenchmarkMode: true`.
The offline profile plays exactly 30 prebuffered frames; the separate streaming
profile loops rolling one-second segments for 20 seconds. Both skip the
questionnaire and neither is a condition in the normal `scripts/user_study.py`
plan. The existing user-study pipelines are therefore unchanged.

The Quest renderer implements a basic version of the paper's mobile rendering
path: object-bounding-box frustum culling happens before neural decode, visible
objects are approximately ordered by depth, and every eye projects the full
anisotropic 3D covariance from its live viewpoint. A Vulkan compute pipeline
evaluates the original 12-level big/tiny hash grids, degree-4 tcnn SH encoding,
and shared 40x48x48x3 MLP from the live center-eye pose on every Unity frame.
The trained hash parameters use their tcnn fp16 inference precision and the
PyTorch MLP remains fp32. Gaussian positions use bbox-relative UNORM16 rather
than absolute fp16: both occupy six bytes, but the relative encoding avoids
jumping across fine hash-grid cells and producing false colour bands. A second
compute pass places Gaussians into 1,024
back-to-front center-eye depth bins at the 30 Hz content rate. Both eyes reuse
the neural colours and order and render with premultiplied alpha.

This is still a basic port rather than Vega's proprietary Android stack: it
uses Unity Vulkan compute instead of Tiny-CUDA plus TFLite/QNN, center-eye bins
instead of per-eye radix sorting, and no CPU/GPU/NPU priority scheduler. Its
measured FPS is therefore the performance of this reproducible Quest port, not
a claim about the paper authors' optimized application. The old
`orbitvega.export_quest` `.vgs` baked-colour renderer remains available only as
an explicit approximation/audit mode; the study runner now defaults to the
neural GOV path.

## Layout

```
vega/            vendored engine (see vega/ENGINE_README.md for full detail)
  datasets/orbit_gaussian.py   loader for ORBIT_datasets_gaussian (default)
  datasets/orbit.py            loader for ORBIT_datasets_rgbd
vega_tests/       the engine's own unit/integration tests
orbitvega/
  prepare.py       offline step: encode ORBIT objects into a Vega bitstream
  export_quest.py  30-frame portable export for the Quest client
  export_quest_neural.py original GOV tensors for live Quest neural decode
  live_demo.py      live demo: encode -> serve -> render -> MJPEG stream
citation.txt
```

## Usage

From the repo root, in an environment with torch+CUDA, tinycudann,
`diff_gaussian_rasterization`, and `simple_knn` (this project used the
`open4d-gs` conda env already present on the GPU machine):

```bash
pip install -e .   # registers baselines.Vega.vega as an importable package

# Offline: encode one or more ORBIT objects into a Vega bitstream
python -m baselines.Vega.orbitvega.prepare \
  --output-dir results/vega-run/prepared \
  --objects basketball

# Live: encode + stream to a browser on another machine
python -m baselines.Vega.orbitvega.live_demo \
  --scene basketball --n-frames 30 --mjpeg-port 8767
# then open http://<this-machine-ip>:8767/ in a browser
```

### Quest offline evaluation

Export the supplied trained sequence and serve the original neural assets.
This converts tensors only; it does not pre-render any viewpoints:

```bash
python -m baselines.Vega.orbitvega.export_quest_neural \
  --prepared-dir results/vega-gaussian/prepared-final \
  --output-dir results/vega-neural-quest
python -m baselines.Vega.orbitvega.offline_evaluation \
  --prepared-dir results/vega-gaussian/prepared-final \
  --output-dir results/vega-offline
python -m http.server 8768 --directory results/vega-neural-quest
```

Start Node with the isolated launch profile (this does not edit the normal
`system/Server/quest-launch.json` used by the study):

```bash
VS4D_QUEST_LAUNCH="$PWD/baselines/Vega/quest-launch.offline.json" \
  node system/Server/server.js
```

Set `baselineHost` in a copied profile if the HTTP request hostname is not the
media host. Set `sceneObjects` to a subset for a smaller scene, or leave it
empty for all nine. Press A on Quest; the client prebuffers all 30 frames before
starting its fixed one-second playback and uploads objective metrics.

### Fixed-quality looping stream experiment

The separate `scripts/visual_baseline_streaming.py` mode streams Vega and NeVo
for three scenes and both standard 20-second network traces. Each Vega request
uses the live plus predicted Quest frustum for object-level early culling, then
downloads the full exported quality for the selected objects; there is no ABR.
The 30 source frames form a one-second segment and loop for 20 seconds. Late
segments freeze on the most recent rendered frame and are counted in telemetry.

Start ordinary Node (without `VS4D_QUEST_LAUNCH`, because the runner owns the
temporary launch profile), then run:

```bash
node system/Server/server.js
python scripts/visual_baseline_streaming.py \
  --participant vn00 --participant-index 0 --quest-ip 192.0.2.2
```

Use `quest-launch.streaming.json` for a manual three-object smoke test.

The experiment archives a catalog snapshot, normalized viewpoint selections,
and a SHA-256 manifest of the `.vnm` model and `.vnf` frame files instead of
`packets.v4ds`. Every
trial uses the matching scene/network trajectory retained under
`results/user_study/p00-offline`; pressing A starts the 20-second replay and
disables live locomotion. The trial also snapshots that scene-relative
trajectory, its source metadata/viewport CSV, and the viewpoints actually
applied on this Quest. The following joint replay command uses the analysis tools at commit `eb6ce9c`.

```bash
python analysis/offline_benchmark.py \
  --study-root results/visual_baseline_streaming \
  --participant vn00 --quality --require-lpips
```

## Input corpus

Both entry points detect the input format from the dataset index. Use
`--dataset-format` to select it explicitly.

| format | root (default on this machine) | geometry |
| --- | --- | --- |
| `gaussian` | `datasets/ORBIT_datasets_gaussian` | 8 calibrated RGB views per frame, no depth — geometry from silhouette carving + a short photometric fit |
| `rgbd` | `datasets/ORBIT_datasets_rgbd/level_1` | 4 RGBD cameras per frame — geometry unprojected from depth |
| `trained-ply` | `datasets/GTAVI_datasets_GS_independent_20261130` | Full-resolution trained splats with degree-three SH, placed in GTAVI world space |

For the GTAVI input, pass `--frames 60` to `orbitvega.prepare` to select all
capture frames. Each placement has a separate object ID and uses an identity
model transform at playback. The PLY reader uses the `plyfile` package.

`gaussian` is the default because `ORBIT_datasets_gaussian` is the corpus this
project built *for* Gaussian training: per object, 30 frames x 8 views of
4096x3072 RGB on a black background, with OpenCV intrinsics/extrinsics in
nerfstudio-style `transforms.json` files, and no depth or point clouds at all
(`contains_depth: false`, `contains_pointclouds: false`).

Since there is no depth to unproject, `vega/datasets/orbit_gaussian.py`
recovers each frame's geometry from the 8 silhouettes:

1. threshold the black background into per-view foreground masks;
2. carve a visual hull on a voxel grid inside the object's known bounding box
   (`--grid-res`, default 224 voxels along the longest axis, ~8 mm/voxel for a
   standing person);
3. keep the hull's *surface* voxels only — interior Gaussians are invisible
   from every camera but would still cost bitrate;
4. colour each point with the mean of the views it is visible from, z-buffered
   against the hull so the back of the subject isn't painted with its front;
5. initialize Gaussians from that colored point cloud (the same
   point-to-Gaussian initialization the RGBD path uses), then optionally run
   `--refine-iters` (default 200) iterations of photometric 3DGS fitting
   against the 8 real views using the paper's own loss (Eq. 2).

An 8-view coplanar ring cannot carve concavities that are only visible from
above or below (under a chin, an arm held against a torso); the photometric
refinement mops up some of that, and a full 3DGS training run with
densification would do better — deliberately out of scope, since the point
here is Vega's encoder and rendering pipeline, not a reconstruction
contribution.

Everything Vega itself contributes — segmentation, GOV key/residual
structure, hierarchical color encoding, dynamicity filtering, view-adaptive
rendering — runs downstream of the loader and is identical for both corpora.

## Scene objects

Both corpora carry the same object names (`dancer`, `basketball`, `mitch`,
`thomas`, `UMA0`-`UMA4`), matching `vstream.config.OBJECTS` exactly. Vega's own
internal "object-level selective computation" (paper §4.1 — segmenting a
scene into semantically meaningful Gaussian clusters, e.g. a basketball
player's limbs vs. the ball vs. the court) operates *within* each of these
scene objects and isn't exposed at that granularity here; each configured
scene object gets its own independently-encoded GOV sequence.

GTAVI temporal Vega uses the native GOVs in `datasets/GTAVI_datasets_GS/prepared` and the corresponding Quest payloads in `stream/` under the same dataset. The five 60-frame fits are instanced in ten placements. Quest catalog version 3 supplies the capture-to-world transform for each placement.
