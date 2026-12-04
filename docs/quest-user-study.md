# User study on the Quest

`scripts/user_study.py` runs one participant through all four systems (ours,
LiVo, NAVA, ViVo) in each of three scenes under two network traces (24 trials
total: 12 per trace) in a single headset session. The defaults are the rebased
0–20 s window of `nuwave_trace.csv` and the rebased 60–80 s window of
`nuwins_trace.csv`. Network-block order is counterbalanced by participant
number and is hidden from the participant. Node re-reads
`system/Server/quest-launch.json` on every A press, so the driver switches
condition from the host between trials — no APK rebuild, no adb, and the
participant never takes the headset off. After a trial, the host prepares the
next condition in the background and the Quest enables A when it is ready; no
host Enter press is required.

```bash
# Node must serve trials of the same length as the study: 20 s / 2 s segments.
cd system/Server && \
  VS4D_LADDER_MIN_GEOMETRY_QP=7 \
  VS4D_LADDER_MAX_TEXTURE_RESOLUTION=960 \
  VS4D_TOTAL_SEGMENTS=10 PYTHON_BIN=<env-python> node server.js

python scripts/user_study.py --participant p03 --dry-run          # show the order
python scripts/user_study.py --participant p03 --quest-ip 192.0.2.2
python scripts/user_study.py --participant test-nava --quest-ip 192.0.2.2
# Resume with the same participant/config, starting at the indicated trial.
python scripts/user_study.py --participant p03 --start-trial 9 --quest-ip 192.0.2.2
```

For the GTA-VI estimator ablation, `--mesh-ground-truth-bandwidth` replaces the
causal goodput estimate at each MCKP decision with the rate currently installed
by `quest-trace-player.js`. The normal 0.85 request-budget safety factor remains
enabled. The mode is recorded in the trial metadata, selection logs, and
`ground_truth_bandwidth.jsonl`; it applies only to mesh trials.

## Component ablation user study

`--ablation-study` runs six blinded mesh conditions: the full system and one
condition each without geometry/texture adaptation, global allocation, priority
object scheduling, fast mid-segment recovery, or the startup frame buffer. It is
a questionnaire-enabled user study, not the bandwidth-estimator oracle above.
The mode fixes the experiment to the existing nine-object scene and the rebased
0--20 s NUWave 5G trace, producing six trials per participant. A Williams order
is selected from the numeric participant id, with the full system kept out of
the first position.

```bash
python scripts/user_study.py --participant abl01 --ablation-study --dry-run
python scripts/user_study.py --participant abl01 --ablation-study \
  --quest-ip 192.0.2.2
```

The removals have executable definitions: no G/T adaptation locks each object
to its first-manifest middle-bitrate representation; no global allocation gives
each object its floor plus an equal share of surplus bandwidth; no scheduling
uses deterministic object-name FIFO with equal decode priority; no fast
switching delays view recovery to a segment boundary; and no frame buffer begins
playback immediately while requesting only the current segment. The selected
variant and all five effective booleans are stored in the launch profile, trial
metadata, selection records, and final Quest metrics. Final metrics also include
mean/longest view-recovery latency, peak Unity allocation, and peak resident
decoded-texture bytes for the Recovery and Memory columns of the ablation table.
Rebuild and reinstall the Quest client after pulling this change; Node can then
switch all six conditions without another APK rebuild.

Per trial it points the launch profile at that condition, starts its media
server, arms `quest-trace-player.js` (re-armed every trial so every method and
scene gets the same 20 s within its network block), and holds the final trace
rate if a slow pipeline finishes after 20 s. It then waits for the A press, the run's
`metrics.json`, and the participant's questionnaire, then archives the logs
LiVo would otherwise overwrite. Order is
a Williams balanced Latin square keyed on the participant number, so
first-order carryover is balanced within each scene; participants hear only the
scene-position labels `1A` through `3D`.
Results land in `results/user_study/study.csv` (or the next `study_vN.csv` when
an older incompatible header already exists). Each row maps the blinded label
to the pipeline, broadcast id, four ratings, and selected artifacts.
User-study trials retain selection/feedback logs and replay from the server
datasets; they do not duplicate baseline payloads in `packets.v4ds`.

Quest metric schema 3 reports `presentationCallbackFps`, strict all-object
`contentAdvanceFps`, `perObjectAdvanceFps`, and
`weightedContentAdvanceFps`. Mesh weighting uses the normalized viewpoint
weights published for the corresponding presentation segment. Baseline frames
are scene-atomic, so all baseline objects advance or hold together and their
weighted rate correctly equals their content-advance rate.

After every clip, the Quest presents C1-C4 together as a one-to-five-star page,
then C5 as a second-page artifact checklist. Point with the right Quest
controller's OpenXR/XRI pointer and pull its index trigger to select stars,
Continue, checklist items, Back, or Submit. Choosing “None of the above” clears
other artifacts. On the checklist, participants select at most two of the seven
issues and are instructed to choose the most severe ones.
The completed response is saved both on the Quest and as
`system/Server/server_results/<broadcast-id>/questionnaire.json`; the next
condition is not prepared until that server copy exists.

## Objective offline benchmark mode

For a fair objective comparison, every method must see the same camera path.
Use `--offline-benchmark`: within each scene × network-trace block, the first
method is controlled normally and records a playback-aligned 6DoF path; the
remaining three methods replay that path on the Quest. Replay is aligned to
source playback time rather than connection time, so different startup delays
do not shift the viewpoint relative to the video. The mode skips the rating and
artifact questionnaire and advances as soon as `metrics.json` is stored. It
also retains each baseline's transmitted `packets.v4ds` stream for codec-level
auditing; ordinary user-study sessions continue to omit this large artifact.

```bash
python scripts/user_study.py \
  --participant p02-offline --participant-index 2 \
  --offline-benchmark --quest-ip 192.0.2.2
```

Do not wear the headset during the three replay trials: the virtual camera is
driven by the recorded trajectory and intentionally ignores new physical head
motion. A separate trajectory is captured for every scene and trace, since a
path suitable for one scene layout is not automatically meaningful in another.

## Object-count scalability benchmark

`--scalability` runs the mesh system from one object through
`--scalability-max-objects N`. The first nine are nested prefixes of the
existing cached scene; later counts cycle those sources as unique logical
instances, so count 10 adds `UMA0__copy2` and count 18 finishes the second copy
of all nine. Alias manifests point back to the original media and Quest geometry
cache rather than requiring `thomas_01`--`thomas_09`. The mode implies objective
mode, the mesh condition, ground-truth applied bandwidth, and a single
high-capacity `good-wifi.csv` block when no explicit trace is supplied.

Restart `system/Server/server.js` after updating the repository so each trial's
`manifest_events.jsonl` includes the detailed adaptation `solve_ms` telemetry.
The alias cache mapping also changes the Quest client, so rebuild and reinstall
the Quest application before collecting these trials.

```bash
python scripts/user_study.py \
  --participant scale01 --scalability --scalability-max-objects 18 \
  --quest-ip 192.0.2.2
```

Run complete repetitions as `scale02`, `scale03`, and so on. Once all sweeps
finish, the plotting script at commit `eb6ce9c` generates the two figures and their trial-level and summary CSV files.

```bash
python analysis/plot_scalability_results.py --max-objects 18
```

The plotting command rejects incomplete 1--N sweeps, excludes bootstrap segment
0 from solver timing, reduces each trial's later segments to one median
`solve_ms`, and then computes mean ± SEM across independent sweeps. Rendering
FPS comes from the Quest's `achievedRenderFps` and is validated against the
30-FPS source cap.

Vega and NeVo are separate 30-frame offline-only baselines and are intentionally
not added to this four-method study plan. See `baselines/Vega/README.md` for
Vega's Quest export and isolated launch profile, and `baselines/NeVo/README.md`
for NeVo's ReRF bitstream, viewpoint-aware neural-visibility reward, and offline
report plus isolated Quest rendering path.

Their separate fixed-quality streaming experiment reuses the same three scenes,
two network traces, 20-second timing, and common-view trajectory protocol while
leaving the normal study condition list unchanged:

```bash
python scripts/visual_baseline_streaming.py \
  --participant vn00 --participant-index 0 --quest-ip 192.0.2.2
```

This is the only Vega/NeVo study command. It starts and stops each method's
static media server and the trace shaper. On the first run it exports Vega's
original trained GOV tensors to the Quest-readable neural format (no viewpoint
pre-rendering) and detects/renders only missing NeVo 30x8 multi-view assets.
Node still needs to be running, as it does for the normal user-study runner.

All twelve trials replay the six retained scene-relative trajectories from
`results/user_study/p00-offline` (one per scene and network trace). Press A once
the launch gate is ready: playback begins immediately after startup buffering;
head movement is ignored during the 20-second replay. Open3D camera extrinsics,
rather than Quest room coordinates, keep both methods on the same content-space
view even when a new headset session has a different tracking origin.

Each 30-frame clip is streamed as a one-second segment and loops for 20 seconds.
There is no ABR; live/predicted-view object selection controls what is requested,
and missed segment deadlines appear as freezes in the metrics. Vega evaluates
its fp16 big/tiny hashes, SH direction encoding, and fp32 MLP on Quest from the
applied center-eye pose every Unity frame; `.vgs` is not used. These two methods
do not write `packets.v4ds`. Every trial instead snapshots the catalog, p00
trajectory JSON and source provenance/viewport CSV, and stores a SHA-256
manifest for every referenced `.vnm`/`.vnf` or RGBA asset.

## Scenes and per-baseline ceilings

The three scene definitions live in `SCENES` at the top of
`scripts/user_study.py`. The NAVA quality ceiling is `level_2` for all three
scenes; the LiVo ceilings are `level_3`, `level_4` and `level_4`. The runner
sends the same object subset to all four systems and to the Quest preview
scene. All nine study objects stay enabled process-wide in `vstream/config.py`,
and a 20 s trial plays one complete corpus cycle: every baseline resolves
frames through `ObjectSequence.source_frame()`, so only the per-condition frame
budget differs and the driver sets it (including rebuilding LiVo's index, whose
length is fixed at prepare time). Preflight refuses to start if Node's run
length, the trace length, or a baseline's corpus does not match the study.
