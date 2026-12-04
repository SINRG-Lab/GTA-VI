# LiVo baseline for ORBIT and Quest

This directory keeps the upstream LiVo release and adds the maintained
`orbitlivo` on-demand path. ORBIT replaces the live Kinect capture source, but
keeps LiVo's feedback-driven, server-side cull-and-encode pipeline:

```text
ORBIT RGB-D -> headset-frustum pixel cull -> HEVC color/depth -> Quest -> points
```

## GTAVI per-object input

The GTAVI package contains ten placed instances from five 60-frame UMA captures.
Each subject uses ten calibrated training cameras. The stage and offstage copies
share the same RGB and depth PNGs. Each instance has its own camera-to-world
transforms and is reconstructed independently. The static venue is rendered
separately. Each instance uses ten cells of a four-column, three-row RGB-D mosaic.

Run the prepared package from the repository root:

```bash
python -m baselines.LiVo.orbitlivo.server --package-dir datasets/GTAVI_datasets_rgbd/prepared
```

To reproduce the source data, run
`python -m baselines.LiVo.orbitlivo.build_uma_objects --pointcloud-root <pcd-root> --capture-root results/uma_60x5 --layout <scene_layout.json> --output <rgbd-root>`.
The live GTAVI profile uses per-camera depth ranges and encodes depth in Y and
silhouette in Cb of one lossy 10-bit 4:4:4 HEVC mosaic. The LDS1 payload starts
with its dimensions, frame and camera counts, and the per-view millimetre ranges.
The calibrated encoder targets at level 1 are 24 Mbps depth and 11.25 Mbps color
per placement. Each five-frame segment uses fresh pose and bandwidth feedback.
The offline bake adjusts the shared depth/color split using errors measured on
decoded color and metric depth. At playback the sender selects one level for the scene.

To create a new index for the ten-placement scene, run
`python -m baselines.LiVo.orbitlivo.prepare --dataset-root <rgbd-root> --output-dir <new-index> --serve-indexed-objects --frames 60 --segment-frames 5 --lossy-depth-silhouette --split-mode adaptive --depth-split 0.68085106383 --bandwidth-mbps 391.6666667`.
Depth uses GStreamer's `nvcudah265enc` with the P4 low-latency CBR preset.
The active index specifies the local NVENC plugin directory and GPU element.
The Quest build includes a dedicated ARM64 HEVC depth decoder.
To bake the reusable full-view segments for all levels, run
`python -m baselines.LiVo.orbitlivo.prepared_media <new-index> <new-index>/lossy_silhouette_media`
and set `prepared_silhouette_media` to `lossy_silhouette_media` in the index.
When this index is configured, the server sends the saved color and depth bytes directly.
For each segment it tests the world-space bounds of each placement against the latest
headset frustum. A placement touching the view is sent in full. A placement wholly
outside the view is omitted, even if another instance of the same capture is visible.
A segment with no visible placements carries only the framed timeline header. Clients
providing bandwidth without a usable frustum receive all placements. The server counts
the actual bytes for the transmitted placements, including packet
framing, and selects the highest common level within the headset bandwidth estimate
times the package safety factor. GTAVI trials enable all six levels. If none fit,
the server sends the least expensive allowed level and logs the budget miss.
The segment log lists transmitted records in `objects` and omitted placements in `culled_objects`. Encoder targets and the
color/depth split were fixed during the bake. A missing clip is an error.
Use `--prepared-only` to require this mode. The requested duration must end on a
baked clip boundary. Source-only packages retain the live encoding path.

The builder pairs recorded masked color with depth projected from each subject's
2 mm UMA visual hull. The six resolutions share the same camera poses and held-out stream000.

## Legacy ORBIT object input

There is no object-level culling. Every configured object has a color/depth
record in every segment. Visibility is decided independently for every valid
depth pixel.

## Runtime flow for source-only packages

1. Quest connects and receives ORBIT camera calibration.
2. Quest immediately sends headset position, forward/up vectors, vertical FOV,
   aspect ratio, and near/far planes.
3. The server applies a 0.9 safety factor to Quest's bandwidth estimate and
   chooses one common RGB-D level for the complete scene. It also caps quality
   to Quest's reconstruction and decoded-segment budgets, so a fast LAN cannot
   force a headset into an unsustainable level. Every object is present at that
   same level; ABR changes scene resolution only.
4. For segment zero, the server waits for the initial frustum. Every later
   segment consumes the next fresh feedback sample without waiting for the
   preceding segment to display, so source preparation and encoding continue
   while Quest decodes and renders.
5. The server loads every object from the selected ORBIT level. For each nonzero depth
   pixel, it unprojects the pixel with its source-camera intrinsics, transforms
   it into world space, and applies LiVo's exact `NORMAL_CULLING` frustum test.
   It zeros both RGB and depth outside the headset frustum.
6. The server prepares all objects concurrently, then runs the 18 independent
   color/depth x265 jobs through a bounded shared executor. On a 48-thread host,
   the default is 18 simultaneous jobs with two x265 threads each. OpenCV is
   held to one thread per object worker to prevent nested thread oversubscription.
   The server encodes the masked RGB-D and sends the resulting media segment.
7. Quest decodes it and reconstructs a point cloud. Zeroed depth pixels produce
   no points, so Quest does not repeat the visibility test.

One current headset frustum is held for all frames in a segment. Use shorter
segments for fresher culling; longer segments amortize MP4 and MediaCodec setup.
A predictor can later provide the frustum for the segment's future display
time without changing the culling or wire format.

## What is streamed

For each object and temporal segment, the server sends the common representation
ID and two complete HEVC MP4 payloads in one length-prefixed LiVo message:

1. **Color:** the masked camera images in a row-major mosaic sized for the calibrated rig.
2. **Depth:** masked millimetre depth scaled into a 15-bit payload above a large
   validity guard. Two base-220 digits are placed side-by-side as exact legal
   video-range luma values, making the depth video twice the color mosaic width.

Both use HEVC Main 8-bit `yuv420p`, which Quest can decode in hardware. The
depth byte-plane representation keeps both bytes within a MediaCodec-compatible
profile. In adaptive mode the server first encodes full-precision depth with lossless
libx265. With `--full-precision-depth` it always sends these original depth codes
and reports any budget overrun. With adaptive depth precision, if the clips exceed the scene budget, it rounds valid depth codes at a
common spacing and losslessly encodes them again. It selects the finest tested
precision that fits both the depth allocation and the remaining scene budget after
color and framing. The allowed spacings are 1, 44, 110 and 220 codes. Zero remains
invalid at every spacing. At a 3 m range, even the coarsest rounding introduces
at most about 10 mm of camera-Z error. If all candidates exceed the budget, it
sends the smallest tested depth payload and logs the overrun. NVENC can encode color;
adaptive depth uses CPU libx265.
All objects in a segment have the same MP4 dimensions and representation ID.

## Quest decoding

For each object record, Quest:

1. writes the received color and depth MP4 payloads to its temporary cache;
2. decodes them in parallel using Android MediaExtractor/MediaCodec;
3. retains tightly packed NV12 frames and removes the temporary MP4 files;
4. reads RGB from the color NV12 frame and combines the two depth luma planes;
5. scales the highest-level transmitted intrinsics to the record's decoded
   dimensions, converts depth back to metres, unprojects pixels, and transforms
   them with each camera-to-world matrix;
6. draws LiVo point splats with a fixed world-space radius of 3.68 mm at all six levels.
   For each object and eye, the renderer finds the nearest surface. Each source
   camera contributes its closest color at a pixel if its depth is within 10 mm
   of that surface. The renderer averages sRGB colors with angular weights
   `exp(6 * (cos(theta) - 1))`, then composites the result with the scene depth.
   This stage runs from the current eye pose even when a decoded frame is repeated.

No mesh, Draco point cloud, or object bounding box is sent.

## Index the ORBIT source

First validate the dataset and FFmpeg:

```bash
python -m baselines.LiVo.orbitlivo.inspect
```

Create the lightweight runtime source index:

```bash
python -m baselines.LiVo.orbitlivo.prepare \
  --dataset-root datasets/ORBIT_datasets_rgbd \
  --frames 600 --segment-frames 30 \
  --bandwidth-mbps 100 \
  --output-dir results/livo-all-levels
```

Preparation does not encode a trajectory and does not require a pose trace. It
copies each calibration/timeline manifest and records the selected objects,
level ladder, frame range, bitrate split, codec settings, and source locations.
By default it indexes every `level_*` and every object, which is what the server
then selects the configured scene from. Use, for example,
`--levels level_3 level_4 level_5 level_6` or `--objects dancer basketball`
only when intentionally restricting the available ladder or indexed scene.

`--bandwidth-mbps` defines the target for all objects together at the highest
indexed level. Lower-level scene costs scale with pixel count. At runtime LiVo
selects the highest common level whose total target fits the live bandwidth
estimate and the Quest compute/memory cap. There is no object-level quality
allocation. If the lowest level is over budget, it still sends every object at
that level and logs `abr_budget_satisfied=false`. In adaptive mode the encoder
can use the available network budget up to the configured ceiling even when the
Quest workload cap limits the resolution.

New packages use `--split-mode adaptive`. All objects use the same initial depth
share (`--depth-split`, default 0.875). Every third frame, the sender compares
the culled source with the decoded color and millimetre depth, pooling squared
pixel errors across all real camera tiles in the scene. When the two RMSEs
differ by more than 1, the controller moves 0.005 toward the stream with greater
error, keeping the depth share between 0.50 and 0.90. The encoder applies the
result to every object at the next segment boundary. This adapts LiVo's sampled
feedback rule to independently encoded MP4 segments. [LiVo, §3.3](https://taojin-6.github.io/assets/pdf/LiVo_Paper.pdf#page=11)

`server_segments.jsonl` records the shared level, applied depth share
(`depth_split`), per-sample errors and decisions (`split_updates`), and the share
for the next segment (`next_depth_split`). It also records the applied
`depth_quantization_step`, `depth_budget_satisfied`, and `wire_budget_satisfied`
for the actual transmitted payload. Older packages without `split_mode`
retain a fixed split. Use `--split-mode fixed` to recreate that profile, which
uses lossless depth with the CPU libx265 encoder.

## Stream to Quest

Start the feedback-driven server:

```bash
python -m baselines.LiVo.orbitlivo.server \
  --package-dir results/livo-all-levels \
  --host 0.0.0.0 --port 12345
```

The served scene is the enabled object set in `vstream/config.py` — the same
list our mesh pipeline reads — so one edit there changes every system in a
comparison run. The package may index more objects than the scene does: the
server selects from it and refuses to start when a configured object was never
indexed. Add `--objects dancer mitch` to override the configured scene for one
run. `--bandwidth-mbps` stays a whole-scene target, so a smaller scene gives
each object proportionally more bits.

Quest quality is capped by default at 1.6 million reconstructed source pixels
per frame and 256 MiB of decoded NV12 per segment. With five four-camera
objects, the normal six-level ladder therefore starts at `level_5` even on a
fast LAN; bandwidth can still select a lower level. Override these safeguards
with `--quest-pixel-budget` and `--quest-decoded-segment-mib` (zero disables a
bound). The startup profile and every segment log record the effective cap and
whether it limited the bandwidth-only choice.

For fixed scene profiles, set the cap directly with, for example,
`--quest-quality-cap level_4`. This overrides the automatic compute/memory cap,
but bandwidth can still move to `level_5` or `level_6`. The same value can be
stored as `"quest_quality_cap": "level_4"` in the LiVo package manifest; the
command-line value takes precedence.

`--encoder auto` is the default. It selects the parallel x265 path when the
host has at least two logical CPUs per color/depth stream; that is substantially
faster for very short segments because it avoids CUDA-context startup for every
MP4. On a smaller CPU with an NVENC-enabled FFmpeg, auto selects `hevc_nvenc`.
To choose explicitly:

```bash
# Threadripper/large CPU: all 18 streams at once
python -m baselines.LiVo.orbitlivo.server \
  --package-dir results/livo-all-levels \
  --encoder libx265 --preset superfast \
  --object-workers 9 --encode-workers 18 --cpu-threads-per-encode 2

# Dual NVIDIA GPUs: driver-safe bounded queue, streams split across GPUs 0 and 1
python -m baselines.LiVo.orbitlivo.server \
  --package-dir results/livo-all-levels \
  --ffmpeg /path/to/nvenc-enabled/ffmpeg \
  --encoder hevc_nvenc --gpus 0,1 --encode-workers 8 --nvenc-preset p1
```

The startup line prints the effective encoder, GPU list, object/encode worker
counts, and x265 threads per encode. The same fields and separate source,
color-encode, and depth-encode timings are recorded per segment.

Set `pipeline` to `livo` in `system/Server/quest-launch.json`, with matching
`baselineHost` and `baselinePort`. Keep the Node HTTP server on its normal port
for launch and telemetry.

Rebuild the Quest native plugin because LiVo adds RGB-D reconstruction symbols:

```bash
cd system/QuestClient
ANDROID_NDK_HOME=/path/to/Unity/PlaybackEngines/AndroidPlayer/NDK \
  bash Native~/build_android.sh
```

The server writes:

- `client_feedback.jsonl`: every complete headset frustum received from Quest;
- `server_segments.jsonl`: the feedback frame used, execution profile,
  per-object source/kept pixel counts and preparation/encode timings, selected
  level, ABR budget, encoded bytes, total encoding time, and send time for every
  segment.

## Legacy source

`Multiview`, `Scripts`, `Metrics`, and `data` are the upstream live release and
are excluded from the default CMake build. Configure with
`-DLIVO_BUILD_LEGACY_LIVE=ON` only for source-level reproduction of the original
Kinect/WebRTC implementation. The maintained ORBIT path uses dataset frames as
its source but retains live viewpoint feedback, culling, and encoding.

Paper: https://doi.org/10.1145/3768981
