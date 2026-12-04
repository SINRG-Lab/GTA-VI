# Objective offline benchmark

The paper-analysis commands below use the code at commit `eb6ce9c`. For mesh evaluation in the current checkout, see the [core pipeline](../README.md#core-pipeline).

`analysis/offline_benchmark.py` turns the logs a Quest study retains into
objective tables and the paper's PDF/PNG figures. See
[quest-user-study.md](quest-user-study.md) for how those logs are produced.
Outputs land in `results/offline_benchmark/<participant>/`.

## Invocations

```bash
# Fast pass: FPS, freezes, startup, throughput, and plots.
python analysis/offline_benchmark.py --participant p00

# Common-view reconstruction: adds PSNR, SSIM, LPIPS, and objective QoE.
python analysis/offline_benchmark.py --participant p00 --quality --require-lpips

# Vega/NeVo trials: packet-free Vega replay plus exact compressed-ReRF NeVo
# pose replay.
python analysis/offline_benchmark.py \
  --study-root results/visual_baseline_streaming \
  --participant vn00 --quality --require-lpips
```

The six-method table is built in two passes, so the mesh rows are evaluated
once and reused:

```bash
# 1. re-render the three packet baselines with Quest-matched circular
#    billboards, keeping the already evaluated Mesh rows.
cp -a results/offline_benchmark/p00-offline \
  results/offline_benchmark/p00-offline-corrected-renderers
python analysis/offline_benchmark.py \
  --study-root results/user_study --participant p00-offline \
  --output-dir results/offline_benchmark/p00-offline-corrected-renderers \
  --quality --quality-conditions nava livo vivo --require-lpips \
  --save-images --comparison-figures

# 2. reuse that evaluation and reconstruct only the vn00 Vega/NeVo trials.
python analysis/offline_benchmark.py \
  --study-root results/visual_baseline_streaming --participant vn00 \
  --output-dir results/offline_benchmark/p00-offline-six-method \
  --base-results-dir results/offline_benchmark/p00-offline-corrected-renderers \
  --quality --quality-conditions vega nevo --require-lpips \
  --save-images --comparison-figures
```

With `--base-results-dir` the existing objective and raw quality rows are read
directly, incoming condition rows replace any same-named base conditions, and
only the incoming trials are reconstructed. Combined summaries use the exact
presentation-slot intersection shared by every included method.

`--refresh-existing` recomputes objective telemetry, object-weighted stall QoE,
tables and plots from an existing combined evaluation, reusing cached quality
frames — no mesh, point or neural rendering:

```bash
python analysis/offline_benchmark.py \
  --output-dir results/offline_benchmark/p00-offline-six-method-new-nevo \
  --refresh-existing
```

## How each method is rendered

The reference image is always the original highest-quality textured mesh,
rendered at the same source slot and camera.

| Method | Default replay |
|---|---|
| Mesh (ours) | selected representations, recorded camera |
| NAVA / ViVo / LiVo | perspective-scaled circular billboards matching the Quest client's 0.006 m half-size, not fixed pixel squares |
| Vega | the original trained GOV representation under `results/vega-gaussian/prepared-final` — the Quest log supplies displayed frame/object availability and pose, the workstation reconstructs the saved non-colour state, evaluates the big/tiny hash grids and shared colour MLP, and runs the anisotropic CUDA 3DGS rasterizer |
| NeVo | GTAVI PNG trials decode the corresponding compressed ReRF performers and displayed frames on the PC and render at the recorded center-eye pose of each sampled presentation. Historical ORBIT trials and native-volume trials render compressed ReRF at the evaluation pose on the workstation. |

The default `--nevo-render-mode trial` selects the replay above. For a sprite trial, pass `--nevo-render-mode quest-assets` to replay downloaded images or `--nevo-render-mode rerf` for desktop source-quality evaluation. Each quality row identifies its actual reconstruction mode. See the [GTAVI Quest 3 evaluation decision](../baselines/NeVo/README.md#gtavi-quest-3-evaluation-decision--2026-12-01).

### Replay GTA-VI quality selection without a headset

Use the workstation GTAVI environment and .NET 9 SDK to replay a recorded mesh run.

```bash
scripts/gtavi_quest.sh replay-ladder quest3_20261202-182237
```

The replay verifies the original Quest selector's decisions against the saved
manifests. It then starts from the recorded bootstrap menu, rebuilds subsequent
menus using the production ladder service and each previous segment's camera
pose and bandwidth feedback, and runs the same C# selector again. The
comparison uses the recorded download overlap, request budgets, and buffer
levels. GTA-VI prices each representation from the segment's Draco frame sizes
and MP4 clip sizes, divided by the segment duration. This applies to the server
ladder and the rates published to the Quest selector. The GTA-VI quality
estimator interpolates measured foreground SSIM (0–100 scale) over log texture
width, CRF and geometry precision. All performers share this table. Viewpoint
weights continue to determine each performer's contribution. The replay
rescores the archived bootstrap candidates and writes decisions to
`results/gtavi-quest/ladder-replay-encoded-foreground-ssim/`. Set
`VS4D_GTAVI_QUALITY=legacy` for the previous quality estimator, and additionally
`VS4D_USE_ENCODED_RATES=0` to replay the old bitrate predictor. Each mode writes
to a separate results directory. Restart the running GTA-VI server to load
updated code and the table. New GTA-VI menus identify the estimator in
`qualityEstimator`.

With the Figure 9 reference and ownership renders available, run
`scripts/gtavi_quest.sh score-quality-model` on the GPU workstation. The test
holds each recorded pose, source frame, and performer's visibility mask fixed,
changes that performer's encoding, and compares the ladder's predicted ranking
against foreground SSIM. Per-representation measurements and within-case
rankings are saved in `results/gtavi-quest/quality-model-ranking-foreground-ssim/`
with the calibrated model and `quality-model-ranking/` with the legacy model.
The calibration workflow uses `scripts/gtavi_quest.sh calibrate-quality` with
`train-renders`, `test-renders`, `fit`, and `validate` in order. It fits 72
grid points on 3- and 6-object scenes and evaluates separate 9-object poses and
animation phases against the independently trained 3DGS reference.

To render Figure 9 with the calibrated GTA-VI decisions, run
`python -m analysis.gtavi_figure9_fixed_timing --calibrated`. For the
exact-size replays with the legacy quality estimator, run
`python -m analysis.gtavi_figure9_fixed_timing --encoded` in the GPU
environment. Each trial uses its original callback times, common scoring slots
and stall penalty. If the new selector skips a previously downloaded performer,
the replay holds its last displayed frame, or leaves it absent before its
first upload. The figure and per-trial metrics are written to
`results/offline_benchmark/gtavi-figure9-20261202-object-weighted-encoded-fixed-timing-replay/`.

### Replay nine-object Wi-Fi download deadlines

Run `python -m analysis.gtavi_trace_deadlines --score` in the workstation GPU
environment. The replay uses the NUwave bandwidth steps, captured request
launches, and packaged file sizes. It compares the archived policies and the
calibrated GTA-VI selections with a counterfactual that admits six additional
performers at 240 pixels, CRF 36 and 4-bit geometry in segment 1. Results in
`results/gtavi-quest/trace-deadlines-nine-wifi/` include segment download
deadlines and frame-due foreground SSIM on the common Figure 9 scoring slots.
These estimates assume warm geometry, immediate texture preparation and a
30 FPS display clock. The remaining decisions and request launches are fixed.

### Evaluate a standalone GTAVI NeVo run

For a version-4 ReRF-sized GTAVI run, use `scripts/gtavi_quest.sh score-nevo BROADCAST_ID`. A study trial directory is also accepted. The report in `results/gtavi-quest/quality/<broadcast>/ssim.json` includes the stream identity, required Mbps per requested source second, transferred ReRF-equivalent body bytes, content FPS, and foreground SSIM. Current GTAVI runs count each selected placement as an independent stream, including stage and offstage copies of one performer. Each of the 600 playback slots uses the ideal per-frame 3DGS scene as its reference. The prediction renders the actual displayed ReRF frame and selected placements at the same center-eye pose. Missing poses between callbacks use camera-to-world interpolation. SSIM averages the RGB 7 × 7 map over reference pixels with opacity above 0.5, then averages across slots with visible reference foreground. Startup is reported separately in the run metrics.

For historical version-2 PNG runs, from the repository root in the workstation PyTorch environment, use a Quest broadcast directory containing `run.json` and `baseline_frames.jsonl`:

```bash
python -m analysis.offline_benchmark \
  --nevo-broadcast system/Server/server_results/quest3_20261201-180916 \
  --frame-step 1 --width 640 --height 360 --nevo-gpus 0 1
```

Set `--frame-step 1` to score every logged presentation, including holds. Larger steps sample by presentation slot. Add `--save-images` to keep the composited ReRF and textured-mesh reference images. The default output is `results/gtavi-quest/nevo-offline/<broadcast>/` with per-presentation `quality.csv`, input hashes in `provenance.json`, and cached per-performer ReRF renders. A partial run evaluates only recorded slots. For standalone sessions the evaluator reads the prepared GTAVI PNG catalog, or the directory supplied with `--nevo-quest-dir`. Study trials use their archived catalog. The evaluator verifies its source fingerprints against the original trained streams and uses the GTAVI dataset placement for each performer instance.

PNG yaw selection is part of the mobile playback log. The PC renders the selected performer and displayed source frame from the continuous recorded pose, including a new pose when a frame is held. PSNR, SSIM, and available LPIPS scores measure the reconstructed ReRF against the placed textured meshes at that same pose. Quest network and stall measurements come from the PNG session.

## Provenance

Written to `provenance.json`. The `p00-offline` run retains exact
NAVA/ViVo/LiVo packet captures; older `p00` sessions without packets require the
explicit `--pre-codec-baselines` proxy. Existing p00 trials predate trajectory
replay: the script can impose a common camera when rendering them, but their
online representation selections were still influenced by different live paths,
so use a new `--offline-benchmark` run for the paper's causal method comparison.

## Figure 2 — representation trade-offs

```bash
python analysis/benchmark_representation_tradeoffs.py   # 30 matched frames, nine objects
python analysis/plot_representation_tradeoffs.py        # SSIM default; --quality psnr
```

Figure 2 and its per-object tables are written to
`results/representation_tradeoffs_30frames/`.

### Figure 9 playback QoE

The closed-loop Figure 9 reports an objective playback index on a 0–100 scale. Each
trial uses the same definition, including deliberate freezes. The advance share is
the fraction of the 600 scheduled slots in which performers advanced, weighted by
their reference visibility. A missed callback contributes zero. For mesh replay,
each performer advances independently. For the point-cloud baselines the recorded
advance applies to the scene; for the neural baselines it applies to the performers
selected on that callback. A new but delayed frame receives credit according to
its similarity to the reference frame due.

The score is 100 times the advance share times the mean foreground SSIM of
advancing performers. The fidelity estimate uses the seven-method common slots
and their reference object weights. Negative or undefined object SSIM earns
zero credit. Between common slots the evaluator linearly interpolates the
reference weights for the advance share. A completely frozen trial receives
zero; perfect fidelity with continuous playback receives 100. The model does
not assign utility to a held pose, even if it visually matches a later animation
loop. It evaluates the presentation window and excludes pre-playback startup.

Run `python -m analysis.gtavi_figure9_closed_loop` to regenerate the figure from
the recorded per-object image scores and saved replay decisions. The trial CSV
includes both factors, the number of sampled slots containing advances, and
`qoe_legacy` for comparison with the earlier additive formula. This index has
not been calibrated against subjective ratings.
