# Meta Quest 3 client

This folder is a standalone Unity/OpenXR replacement for `system/Client` on a
Quest 3. Its mesh mode uses the existing Node server and Python ladder service.
The same project also builds a flat-screen Android client for an ordinary phone
or tablet; see [Android phone or tablet](#4-android-phone-or-tablet-flat-screen-build).
The app keeps the MCKP selector, per-object buffers,
freeze/stall semantics, real segment network traffic, viewpoint feedback, and
server result uploads on the headset.

The same APK also supports the ORBIT point-stream baselines. Set `pipeline` in
`system/Server/quest-launch.json` to `metastream`, `deltastream`, `vivo`,
`nava`, or `livo`, and set `baselineHost`/`baselinePort`. HTTP still
creates the broadcast and uploads telemetry; only media moves to the baseline
TCP server. `pipeline: "mesh"` is the default and preserves the behavior above.

The APK also contains separate Vega and NeVo objective renderers. Their default
profiles run one prebuffered 30-frame clip; `visualBaselineStreamingMode: true`
instead delivers rolling one-second segments for the profile's fixed duration.
In both cases `pipeline` must be `vega` or `nevo` and `offlineBenchmarkMode`
must be true. Their portable assets are
exported and served as described in `baselines/Vega/README.md` and
`baselines/NeVo/README.md`. Neither enters the four-condition user-study driver
or questionnaire flow. The separate `scripts/visual_baseline_streaming.py`
runner supplies the normal three scenes and two traces. GTAVI NeVo defaults to the eight-view PNG replay. The UMA0 diagnostic loads the on-device ReRF decoder. Vega's neural mode evaluates the original fp16 big/tiny
hash grids, SH view encoding, and fp32 shared MLP from the live center-eye pose
on every Unity frame. It then performs a 1,024-bin center-eye GPU depth sort at
30 Hz and uses the resulting order for premultiplied-alpha stereo rendering.
The legacy `.vgs` baked-colour path remains readable but is not selected by the
visual-baseline runner.
The runner gives both methods the same six scene-relative camera trajectories
retained from `p00-offline`. Pressing A loads the matching path and starts the
trial; the client moves the XR rig by playback time and logs the applied pose
for later replay/evaluation while ignoring physical head motion.

Mesh-mode ladder updates use the 6DoF viewport predictor configured by
`viewportPredictionEnabled`, `viewportHistoryWindowSec`,
`viewportPredictionWindowSec`, and `viewportSampleRateHz`. Prediction affects
the viewpoint sent for future ORBIT ladder selection and anticipatory mesh-mode
culling; render telemetry and all point-stream baseline feedback continue to
report the live camera pose. These settings are owned by
`system/Server/quest-launch.json`, which Node rereads when A starts a run, so
changing them needs neither an APK rebuild nor a Node restart after installing
a client with server-policy support. For a smooth no-prediction/no-culling A/B:

```json
{
  "viewportPredictionEnabled": false,
  "orbitViewCullingEnabled": false
}
```

The default prediction horizon is 0.5 seconds.

`viewportTraceEnabled` records actual and matured predicted poses at the same
timestamp under `Application.persistentDataPath/viewport-traces/`. The app logs
the absolute path when it opens the trace. Pull and plot it with:

```bash
adb pull /sdcard/Android/data/com.vstream.questclient/files/viewport-traces ./viewport-traces
python system/QuestClient/Tools/plot_viewport_traces.py viewport-traces/ \
  --out results/viewport --streaming-only
```

The tool prints per-feature MAE/RMSE/P95 and creates actual-vs-predicted,
prediction-error CDF, and top-down trajectory plots. It requires `numpy` and
`matplotlib`. Each CSV has a `.meta.json` sidecar with the prediction settings
and final mean absolute errors.

During a mesh run the Quest also uploads matured evaluation rows in bounded
batches. The Node server stores them at
`system/Server/server_results/<broadcastId>/viewport_trace.csv`, regenerates the
same plots under `viewport_evaluation/`, and serves a live, auto-refreshing page:

```text
http://<server-host>:3000/viewport-evaluation
http://<server-host>:3000/viewport-evaluation/<broadcastId>
```

The first URL follows the active or newest trace. The server-side plotter uses
the configured `PYTHON_BIN` and needs the same `numpy` and `matplotlib`
dependencies; failure to draw never interrupts streaming or discards the CSV.
Plots refresh at most every 10 seconds so matplotlib does not compete
continuously with ladder generation and media service. Set
`VS4D_VIEWPORT_PLOT_INTERVAL_MS` to a positive millisecond interval to change
that cadence.

Mesh-mode view culling is controlled by `orbitViewCullingEnabled`,
`orbitCullMaxDistanceMetres`, and `orbitCullFovMarginDegrees`. Object bounds are
tested conservatively against both the live and predicted Quest frusta, so a
prediction overshoot cannot freeze a currently visible object. Culling begins
only after playback and only for an object with playable content; the object is
policy-frozen on its last complete mesh/texture frame rather than removed. Its
unplayed buffer is preserved, and live/predicted view re-entry releases the
freeze at the viewport sampling cadence instead of waiting for the next segment
selection. TCP point-stream baselines are unaffected.

Baseline mode requires rebuilding the Android Draco plugin after any change to
`Native~/draco_unity.cpp`:

```bash
ANDROID_NDK_HOME=/path/to/unity/ndk Native~/build_android.sh
```

LiVo uses Android MediaCodec for color. Its dedicated ARM64 FFmpeg decoder reads both full-resolution 10-bit HEVC planes for lossy depth and silhouette, then passes metric depth to `libvs4d_draco.so` for unprojection. Legacy depth clips still use MediaCodec. LiVo selects one common resolution for all objects in a
segment; native reconstruction scales calibration to the decoded media
dimensions. See
`baselines/LiVo/README.md` for its package and server commands.

The Unity APK command now rejects a missing or stale plugin so an APK cannot
silently ship the old mesh-only native ABI.

The tracked project is entirely contained here. Unity caches, APKs, and native
build inputs are ignored.

## GTAVI on Quest

Use the updated Android player for the 60-frame UMA recordings. Build it with the project's Unity 6000.5.6f1 editor and Android Build Support using **VS4D > Build Development APK**. The build stages the ten GTAVI first-frame previews and shared venue. Install the resulting `Builds/QuestClient.apk` on the test headset.

The ten startup meshes share five 1440 × 1440 performer atlases. The preview PNGs in
`meshes/` extend the colors at UV island edges into the gray gutters before Unity
generates mipmaps. During adaptive mesh playback, the Quest uploads each decoded
video frame at the selected stream resolution, with no client-side padding or mipmaps.

For standalone playback, keep the GTAVI server running in one terminal and select a pipeline in another. For example, to play LiVo with the three onstage performers, run the following commands in separate terminals.

```bash
scripts/gtavi_quest.sh server
scripts/gtavi_quest.sh play livo --objects 3
```

Press **A** on the Quest when the launcher reports ready. Playback defaults to the live headset pose, including runs with a network trace. The headset skips the questionnaire. Choose `mesh`, `meshreduce`, `livo`, `vivo`, `nava`, `vega`, or `nevo` and a layout of 3, 6, 9, or 10 objects. Plain `play` selects mesh with three objects. Ctrl-C in the play terminal restores the previous launch profile. ViVo and NAVA exit after serving one connection.

To replay a network trace for one standalone run, pass a CSV path or a trace name from `system/Client/traces` and the headset IPv4 address. For example, with `QUEST_IP` set to the headset address, run

```bash
scripts/gtavi_quest.sh play mesh --object 3 --trace nuwins-60-80
```

Choose the camera independently for each run. Omit `--camera` (or pass `--camera live`) to record your own movement. A completed traced run prints its broadcast ID. Pass that ID to replay the same camera across baselines, for example `--camera quest3_20261201-160755`. Completed untraced GTAVI runs also retain their poses under their broadcast ID in the server results directory.

Use `--camera replay` to select the bundled 20-second path. Three objects use the 3-object LiVo recording, and six and nine objects share the 9-object mesh recording. Both replay options work with or without a network trace. The selected replay ID is stored in the broadcast's `run.json`. The UMA0 hold diagnostic uses live head tracking.

You can also pass `--quest-ip` directly. The launcher uses sudo to shape all outgoing traffic on the interface routed to the headset. Press **A** when ready to start the trace clock. The final rate holds until the headset uploads its metrics or you press **Ctrl-C**. The launcher then removes shaping and restores the previous profile. Check `results/gtavi-quest/play/trace_player.log` for shaper output and the broadcast's `ground_truth_bandwidth.jsonl` for the applied rates. Run the command again to replay from the start.

Standalone Vega and NeVo fetch one-second segments over Wi-Fi. GTAVI NeVo uses version-4 display bundles. Each selected placement has its own model URL and one-second bundles sized to the corresponding compressed ReRF segments. Stage and offstage copies download independently. Each placement fetches its own model on first use and its own predecessor on a cold entry halfway through a loop. The Quest extracts the selected PNG yaw locally and holds the displayed frame while the next segment is unavailable.

For offline scoring of a manual run, commit `eb6ce9c` provides `scripts/gtavi_quest.sh score-nevo BROADCAST_ID` for ReRF bandwidth demand, content FPS and timeline foreground SSIM. The command renders compressed ReRF at the recorded pose and compares it with the independent per-frame 3DGS scene due in each playback slot. The source package for the headset must support `vs4d-nevo-rerf-proxy` version 4.

Manual GTAVI runs use the study playback clock. The Quest records startup delay separately and measures 20 seconds of playback (600 presentation slots at 30 Hz). A repeated frame consumes a slot and lowers content FPS. For example, five seconds of startup followed by two seconds of held frames gives about 25 seconds to the end of playback, 540 advances, and 27 content FPS if every other slot advances. Live camera capture and replay start at playback time zero. The launcher may take additional time to save results.

To diagnose a NeVo freeze on the headset, install a build containing the UMA0 hold diagnostic, start the GTAVI server, and run:

```bash
scripts/gtavi_quest.sh play nevo --hold-first-frame
```

Face UMA0 and press **A**. The Quest downloads its network weights and original keyframe once and keeps drawing the volume from the current eye poses. **B** returns to the start screen. The Node terminal prints each checkpoint and saves it immediately in `system/Server/server_results/<broadcast-id>/client_log.jsonl` with `diagnostic="rerf-hold"`. The last started stage narrows down a freeze. Allocation measures host time in the buffer calls. CPU entropy decode, scratch allocation, and GPU submission have separate timers. GPU decode measures wall time from upload through the final occupancy-mask readback. First draw measures wall time from enabling the volume through observing the XR camera’s post-transparent GPU fence. Both GPU measurements include queueing and Unity callback or polling latency. The preceding `wait_for_view` stage allows time to turn toward UMA0. On the tested Quest 3, the fence query failed on both attempts. See the GTAVI evaluation decision in `baselines/NeVo/README.md`.

For study collection, use the following commands in separate terminals. Replace the example participant label and Quest IP.

```bash
scripts/gtavi_quest.sh server
scripts/gtavi_quest.sh study --participant gtavi01 --quest-ip <QUEST_IP>
```

The launcher selects GTA-VI, adapted MeshReduce, LiVo, ViVo, NAVA, Vega, and NeVo. The four layouts match the published MeshReduce packages. Use `--gtavi 10` for just the ten-object scene, or `--gtavi 3 6 9` for the three smaller scenes. Add `--dry-run` to print the trial plan. Within each scene and trace, the first method records the path and the remaining methods replay it. The two visual methods fetch one second of frames per request, alternate frames 0–29 and 30–59, and record the displayed source frame across loop boundaries. The 60-frame offline mode prebuffers both halves. GTAVI NeVo records selected objects and yaw indices, displayed source frames, holds, and center-eye poses. The PC uses the selected ReRF objects and frames with those poses for offline quality evaluation. See the [standalone evaluation command](../../docs/offline-benchmark.md#evaluate-a-standalone-gtavi-nevo-run).

GTAVI temporal Vega requires the placement-aware player in this project. Its version-3 catalog carries the transform for each of the ten placements. The packed frames and neural color tables use performer-local coordinates. The active media directory points to `datasets/GTAVI_datasets_GS/stream`.

The workstation serves the exported Vega model and frame files and the NeVo display bundles from `results/gtavi-quest/{vega,nevo-proxy}`. The optional UMA0 diagnostic reads the separate `nevo-rerf` volume export. To regenerate either export using the prepared GTAVI data, run the corresponding command below with the workspace PyTorch interpreter.

```bash
python -m baselines.Vega.orbitvega.export_quest_neural --frames 60 \
  --prepared-dir datasets/GTAVI_datasets_GS/prepared --output-dir results/gtavi-quest/vega
python -m baselines.NeVo.orbitnevo.export_gtavi_quest \
  --dataset datasets/GTAVI_datasets_nerf --output-dir results/gtavi-quest/nevo \
  --rerf-python /path/to/nevo/bin/python
python -m baselines.NeVo.orbitnevo.export_rerf_quest \
  --dataset datasets/GTAVI_datasets_nerf --output-dir results/gtavi-quest/nevo-rerf
python -m baselines.NeVo.orbitnevo.quest_proxy \
  results/gtavi-quest/nevo results/gtavi-quest/nevo-rerf results/gtavi-quest/nevo-proxy
```

## 1. Prepare the server media

Nothing Quest-specific is required. The ladder packages canonical textures as
MP4-wrapped HEVC Main / `yuv420p`, tagged `hvc1` with `+faststart`, which Quest's
hardware decoder opens directly. There is no companion transcode: the headset
downloads the same bytes as the desktop client, so texture network volume is the
measured volume.

Start the existing server normally:

```bash
cd system/Server
PYTHON_BIN=/path/to/vstream/python node server.js
```

The generic `/files` static route serves the media; there is no Quest-specific
process or endpoint.

> Textures must stay 4:2:0. `vstream/config.py` pins `PIX_FMT = "yuv420p"`
> because HEVC 4:4:4 needs Range Extensions, which mobile decoders do not
> implement. Setting it back to `yuv444p` will produce files the headset cannot
> decode.

## 2. Set up Unity on the Mac

Install Unity `6000.5.6f1` in Unity Hub with Android Build Support, Android SDK
and NDK tools, and OpenJDK. Open this folder as the Unity project. Packages are
pinned in `Packages/manifest.json`.

Build the ARM64 native plugins. In a terminal, point `ANDROID_NDK_HOME` to
the NDK installed with Unity and run:

```bash
cd system/QuestClient
ANDROID_NDK_HOME="/path/to/Unity/PlaybackEngines/AndroidPlayer/NDK" \
  bash Native~/build_android.sh
```

The script builds pinned Draco 1.5.7 and FFmpeg 7.1.4 for ARM64 and writes the native libraries.

- `Assets/Plugins/Android/libvs4d_draco.so` — geometry.
- `Assets/Plugins/Android/libvs4d_livo_depth.so` — LiVo depth and silhouette. Git supplies the ARM64 binary. When changing its native code, commit the rebuilt library and `Native~/livo_depth.sha256` together with the source.
- `Assets/Plugins/Android/libvs4d_video.so` — texture chunks. Only the NDK media
  APIs, so it needs no third-party source.

Re-run it after changing the native sources. The `.so.meta` files are committed
and already pin the plugins to Android/ARM64; without the video library every
texture decode throws at run time and objects render untextured.

In Unity:

1. Switch the active platform to Android.
2. Open **Edit > Project Settings > XR Plug-in Management** once and select the
   Android tab so Unity creates its settings asset.
3. Run **VS4D > Configure Quest Project**. This enables OpenXR and configures
   Vulkan, IL2CPP, ARM64, the Unity Activity entry point, API 32 minimum/API 35
   target, the new Input System, Internet access, and the package ID
   `com.vstream.questclient`. It also copies the startup models from `meshes/`
   into the generated `Assets/StreamingAssets/Vs4dStartup/` build staging
   directory. Run **VS4D > Sync Startup Environment Assets** by itself after
   replacing a model and before testing an already-configured project.
4. In OpenXR settings, resolve any validation warnings and confirm **Meta Quest
   Support**, **Oculus Touch Controller Profile**, and **Meta Quest Touch Plus
   Controller Profile** are enabled. The configure command refreshes and enables
   these features for Android; OpenXR selects the supported controller profile
   on the headset.
5. Run **VS4D > Build Development APK**. The APK is written to
   `Builds/QuestClient.apk`.

For a different default server address, edit
`Assets/Resources/quest-client.json` before building. Viewpoint policy and
pipeline selection belong in `system/Server/quest-launch.json`. The address can
also be changed in the headset: press **X** while idle, enter the URL with the
Quest system keyboard, and confirm it. The configure command enables Meta's
keyboard overlay feature, and the value persists across launches.

## 3. Install and run

Enable Developer Mode for the Quest, connect it by USB, accept the debugging
prompt, then use Meta Quest Developer Hub or:

```bash
adb install -r Builds/QuestClient.apk
```

Always use `install -r` for development APK updates. Android replaces the APK
while keeping the existing data directory, so the decoded geometry cache stays
at exactly the same `Application.persistentDataPath` location. Do not run a
plain `adb uninstall` or `adb shell pm clear`; both can remove the cache. If a
full package removal is unavoidable, retain its data explicitly before
installing the new APK:

```bash
adb uninstall -k com.vstream.questclient
adb install Builds/QuestClient.apk
```

The Android manifest also sets `android:hasFragileUserData="true"`. When Quest's
UI offers to keep application data during uninstall, select **Keep app data**.
The package ID remains `com.vstream.questclient` on every configured build; a
different package ID gets a different data directory and cannot see this cache.

The Quest must be able to reach the server's port 3000. Launch **4D Video
Streaming Quest** and press **A** to start.

The decoded geometry cache is picked up automatically. On launch the client
checks for All-files access, which is what lets it read the pre-warmed cache in
shared storage, and opens the system settings screen once if it is missing.
Toggle it there and return: the cache root is re-resolved in place, so the
relaunch that used to be required is gone, and an already-populated cache is
verified automatically (about a second). A cache with no entries is *not* warmed
automatically, because a cold warm-up is roughly twenty minutes of decoding —
press **B** to start that deliberately. **B** also cancels a warm-up in progress.
 The status panel shows the server,
broadcast ID, download progress, object count, failures, and completion. It
shrinks to the bottom of the view and hides after the first streamed object is
ready. Press the left-controller **Y** button at any time to cycle between
**Kloppenheim Night**, **Moonlit Golf**, and **Evening Field**. The HUD returns
briefly to confirm the selection, and the choice persists across launches.
The outdoor venue, grass ground, selected HDR panoramic skybox, and the
representative textured OBJ frames under `meshes/` load automatically while the app
waits. Each representative frame disappears as soon as its streamed object is
staged; the venue, grass, and skybox remain. At startup, this complete Open3D
scene is anchored once to the first valid Quest head pose. The streamed objects
then stay fixed in world space. Anchoring applies yaw only: Open3D's Y axis
remains aligned with Quest gravity, so the venue floor and thumbstick motion
stay level even when the reference camera or headset begins pitched. Physically
turn or walk within the guardian
boundary to inspect them from another viewpoint. The left thumbstick moves
within the stage-front viewing area (12 m left/right and 5--25 m in front of the
stage); the right thumbstick provides smooth turning at 45 degrees per second.
The boundary is applied to the headset position, including physical room-scale
movement. Head pose plus locomotion is converted back to the Open3D
pinhole-camera JSON used by the ladder service.

The ground is a four-vertex 4 km square at Open3D `Y=-0.015`, just below the
venue's `Y=0` base so it does not z-fight with the stage. Its boundary remains
beyond the camera's 1 km far clip. From 180 m to 650 m, the ground shader fades
directly into the corresponding direction of the selected HDR panorama; beyond
650 m it renders only that panorama sample. This removes a square edge and
matches every selectable skybox without relying on one approximate fog color.
Texture coordinates are derived in metres, so enlarging the plane does not
stretch the materials. The
broad lawn uses the short,
dense Grass004 material. Grass Path 3 covers the full venue footprint
(`+/-9 m X`, `+/-7 m Z`) and blends back into the lawn across the surrounding
3 m, adding compacted dirt, gravel, stones, and wear around stage equipment.
The Quest ground shader uses both materials' diffuse, OpenGL normal, roughness,
and displacement maps plus Grass004's AO. Since the uploaded Grass Path 3 set
has no separate AO file, its displacement map also supplies conservative
crevice occlusion. The height maps drive height-aware material blending rather
than tessellation, which keeps the four-vertex ground inexpensive on Quest.

Ground textures under `Assets/Resources/StartupEnvironment/Ground/` are limited
to 1024 px; color and normal maps use ASTC while scalar maps use R8. The three
HDR panoramas under `StartupEnvironment/Skyboxes/` are limited to 2048 px in
RGBAHalf format. Runtime model loading supports the project's baked textured OBJ files,
binary little-endian vertex-color PLY files, and this venue's uncompressed glTF
2.0 GLB. The GLB base-color textures are reduced to at most 1024 px at load time
to avoid retaining its 4K source textures in headset memory.

Geometry is created at runtime rather than imported into the Unity project.
Raw `.drc` and MP4 requests are written below `Application.temporaryCachePath`
and removed after each segment is prepared. Decoded geometry is quantized into
a GPU-ready UNorm16 vertex/index stream and cached below
`Application.persistentDataPath/decoded-geometry-cache/v1`. The path is Android
application storage in a Quest build; it is not stored in the Unity project or
on the development Mac. The default 80 GB LRU budget is configured by
`geometryCacheGb` in `Assets/Resources/quest-client.json`. A cold entry is
decoded from Draco once and written atomically; later segments and later app
runs read it from the headset instead of decoding the downloaded Draco files.
Playable split texture files remain below
`Application.persistentDataPath/representation-cache/v3`. Each object gets a
runtime `GameObject`, `MeshFilter`, `MeshRenderer`, and `VideoPlayer`.
The mesh material uses the project-owned
`Assets/Resources/Vs4dQuestUnlitTexture.shader`. Keeping it in `Resources`
ensures Unity includes it in the APK instead of stripping a shader found only
by name at runtime.

If the headset sleeps or the app briefly loses focus during a mesh run, Unity
suspends presentation and the active experiment resumes with the same broadcast
when the app regains focus. The predictor history is reset so it never fits
motion across the sleep gap, and the segment clock re-anchors instead of issuing
catch-up requests. Server-retained client logs record both lifecycle
transitions. TCP baselines retain their stop-on-pause behavior because their
sender connection clocks cannot be resumed reliably after Android suspends the
socket.

## 4. Android phone or tablet (flat-screen build)

Quest 3 already runs Android, so the media pipeline needs nothing new for a
phone: the same ARM64 Draco and NDK-media plugins, the same HEVC `yuv420p`
textures, the same MCKP ABR, the same broadcast and telemetry API. What a phone
does not have is a headset, and the client used to wait for head tracking
forever without one. Two things therefore change: which XR support the APK
ships, and where the camera pose and the idle actions come from.

`displayMode` in `Assets/Resources/quest-client.json` picks the display:

| Value | Behaviour |
|---|---|
| `auto` (default) | Streams in VR whenever an XR device comes up, and falls back to the flat-screen client if none has after two seconds. One config for both builds. |
| `xr` | Pins VR. Use it if a headset is slow enough starting OpenXR that `auto` could misfire. |
| `flatscreen` | Pins the touch client. Previews it in the Editor, or on a headset, without a rebuild. |

Because `/sdcard/Vs4dQuest/quest-client.json` overrides the baked file, the mode
can be changed on a device that is already installed. An auto-detected
flat-screen run logs a warning rather than an info line, so a headset that
misdetects is visible in that run's `client_log.jsonl`.

### Install on a Pixel 9 from macOS

1. From the GTA-VI repository root, run `cd system/QuestClient`. This is the same Unity project used for Quest 3.

2. In Unity Hub install **6000.5.6f1** with **Android Build Support**, **Android SDK & NDK Tools**, and **OpenJDK**. Add the `system/QuestClient` folder as a project. Install the Xcode Command Line Tools and CMake 3.22 or newer if they are missing.

3. From the project folder, build the ARM64 geometry and video plugins. This command uses the default Unity Hub location and the LiVo decoder included in this project. If Unity is installed elsewhere, use the NDK path shown in **Unity > Settings > External Tools**.

   ```bash
   export ANDROID_NDK_HOME="/Applications/Unity/Hub/Editor/6000.5.6f1/PlaybackEngines/AndroidPlayer/NDK"
   bash Native~/build_android.sh --use-bundled-livo
   ```

4. On the Pixel, tap **Settings > About phone > Build number** seven times. Enable **Settings > System > Developer options > USB debugging**, connect the unlocked phone with a USB data cable, and accept the debugging prompt.
5. In Unity, open **File > Build Profiles**, switch the active platform to **Android**, and select the Pixel under **Run Device**. Choose **VS4D > Build and Run Flatscreen APK**. Unity configures the touch client, builds `Builds/FlatscreenClient.apk`, and installs and launches `com.vstream.flatclient`. To save the APK for later, choose **VS4D > Build Flatscreen APK**.
6. With the workstation streaming server running and reachable from the phone, tap **SERVER URL**, enter `http://<workstation-LAN-IP>:3000`, and tap **START STREAM** when the server is ready. For a TCP baseline, its configured media host and port must also be reachable. Drag one finger to look and two fingers to walk.

The Android manifest is part of that swap. Unity merges exactly one
`Assets/Plugins/Android/AndroidManifest.xml`, and the headset and the phone
cannot share it: the Quest manifest requires
`android.hardware.vr.headtracking` and launches through
`com.oculus.intent.category.VR`, neither of which a phone satisfies, so a phone
build carrying it is filtered off every non-headset device. The two sources are
committed in `Manifests~/`:

| Source | Installed by |
| --- | --- |
| `Manifests~/AndroidManifest.quest.xml` | `Configure Quest Project` |
| `Manifests~/AndroidManifest.flatscreen.xml` | `Configure Flatscreen Project` |

Edit those, never `Assets/Plugins/Android/AndroidManifest.xml` - that path is
generated and gitignored, so whatever it holds is just whichever target was
configured last.

The two packages get separate app-scoped storage, so results and questionnaires
saved on the device do not mix. `geometryCacheRoot` is in shared storage,
though, so the flat-screen build reads whatever geometry a Quest already
decoded (and vice versa) once All-files access is granted. Minimum SDK stays at
API 32, i.e. Android 12L or newer.

### Run it

The startup HUD is the same panel,
moved closer so it fills a phone screen, and the four idle actions the Quest
puts on A, B, X, and Y appear as buttons along the bottom edge:

| Quest | Flat screen |
|---|---|
| A | **START STREAM** |
| X | **SERVER URL** (same system keyboard) |
| Y | **SKYBOX** |
| B | **WARM CACHE** while idle, **STOP HOLD** during the NeVo first-frame diagnostic |
| Head and body movement | One finger drag looks around |
| Left thumbstick | Two finger drag walks |
| Right thumbstick | (folded into the one-finger look) |
| Right trigger on the questionnaire | Tap |

Mouse drag and WASD do the same thing, which is what makes the touch client
previewable in the Editor. Look is a per-frame displacement; walking is measured
from where the two-finger gesture started, so holding the fingers displaced
keeps walking instead of needing a continuous swipe. The stage-front viewing
area, the 45 deg/s turn rate, the standing eye height, and the questionnaire
itself are unchanged - only the pointer plumbing behind the questionnaire
differs, because a screen-space tap needs the ordinary `GraphicRaycaster` rather
than XRI's tracked-device one.

Flat-screen runs also pin two things a compositor handles for free in VR: the
screen is kept awake for the whole run, and rendering is capped at the display
refresh rate so an idle startup scene cannot thermally throttle the decoder
before the first segment is requested.

### What to retune

The defaults in `quest-client.json` are sized for a Quest 3 and are the first
thing to look at on a phone:

- `geometryCacheGb: 80` - almost certainly more than the device has free.
- `textureMemoryBudgetMb: 1800` - derived from nine objects at res960 on a
  headset with 8 GB; exceeding what a phone will give the process is an OOM
  kill, not a stall.
- `maxVideoDecoders: 4` - the measured knee on Quest's decoder, not on this
  SoC's. `scripts/quest_variant.sh` sweeps it from the server with no rebuild.

`quest-trace-player.js --quest-ip <device-ip>` shapes server egress by address,
so it needs no change for a phone, and `scripts/user_study.py` drives the flat
client through the same launch profile, START press, `metrics.json`, and
questionnaire. Whether ratings collected on a handheld screen belong in the same
analysis as headset ratings is a separate question from whether the driver runs.

## Runtime behavior

- Up to 64 file requests are kept in flight across the segment; at most two
  logical segments overlap.
- Every selected representation still downloads its Draco frames so the
  experiment traffic and client bandwidth estimator see the complete media
  transfer. The server length-prefixes an object's 60 Draco files into one HTTP
  response to avoid small-request under-utilization; a cold client extracts
  the same Draco bytes before decoding. Cache hits bypass Draco
  decoding/preparation and can stage after their texture parts arrive while
  those geometry bundles continue. Up to two cached object files are read
  ahead at once.
- Geometry entries are shared by representations with the same object, source
  frame range, and geometry QP; texture resolution and CRF do not duplicate
  geometry. The cache fills on demand and uses an 80 GB LRU budget by default.
- A clip is accepted when at least 90% of its geometry and 90% of all requested
  files arrive. Missing frames hold their nearest successfully downloaded
  neighbor.
- A starved or intentionally frozen object holds its last displayed frame.
- A new clip replaces the visible clip only after its geometry is ready, every
  texture part is prepared, and the first matching texture frame has arrived.
  The prior textured frame is held during that handoff; gray geometry is never
  intentionally presented.
- Volumetric geometry advances at 30 Hz; OpenXR continues presenting at the
  headset refresh rate.
- Results are uploaded through the existing server API and also saved under the
  app's persistent `results/` directory.

## Tests and diagnostics

Run portable media-tool tests from the repo root:

Run C# edit-mode tests from Unity's Test Runner. Before a full experiment,
verify a short run that creates
`server_results/<broadcast-id>/render_frames.jsonl`, `client_log.jsonl`,
`metrics.json`, selections, viewpoints, and download telemetry.

The headset has one USB-C port and it carries ethernet during a run, so `adb
logcat` is not available while streaming. The client relays its own Unity log to
the server instead: warnings and errors from any source, plus every info line
the client itself writes (they are all prefixed `Quest `). They appear in the
Node server's output under `[CLIENT]` at their original level and are retained
in `server_results/<broadcast-id>/client_log.jsonl`. This is the only view of
renderer-side diagnostics - clip transitions, decoder starvation, dropped
backlogs, wedged clips - while a run is live.

The server's `[RENDER]` line condenses each uploaded batch of presented frames
into per-object playback truth and warns when an object is not advancing:

```
[WARN][RENDER] frames=30 playing=4/5 UMA1[ok=30 advanced=0/29 seg=6 frame=41]
```

`advanced` is what matters. In the textured path the presented frame is the
video decoder's last delivered frame, so an object keeps reporting `ok` while
`SourceFrame` never moves - a freeze invisible to both the state field and the
client's buffer accounting, which credits a segment when it *stages* rather than
when it is *shown*.

The client emits one cache inventory line per segment; those arrive as `[CLIENT]
Quest ... geometry cache ...` lines in the server log.

The Node server's `[DOWNLOAD]` line also reports `geometry-cache=hits/selected`,
used GB, and the uncached object/key list. The complete `geometryCacheCached`
and `geometryCacheUncached` arrays are retained in
`server_results/<broadcast-id>/download_complete.jsonl`. On a development APK,
the exact persistent files can be listed directly:

```bash
adb shell run-as com.vstream.questclient find files/decoded-geometry-cache -type f
adb shell run-as com.vstream.questclient du -sh files/decoded-geometry-cache
```

At connection time, a 32 MB bulk probe seeds the bandwidth estimate. Look for
`Quest bulk bandwidth probe` in logcat. `fullBandwidthMode: true` keeps that
probe result as the stable ladder budget; short low-bitrate media downloads
cannot create a downward feedback loop. For controlled trace experiments, set
`"fullBandwidthMode": false` in `system/Server/quest-launch.json`. Node sends
the setting when A is pressed, so changing it needs neither adb nor a Node
restart. The APK must include the server-launch-profile support described here.

The existing `system/Client/trace-player.js` shapes the desktop client's
ingress and therefore does not affect a Quest downloading directly from the
server. Quest itself needs no `tc`, root access, or helper application. Run the
egress shaper on the Linux server. It installs a root token bucket on the NIC
routed to Quest, covering both ORBIT HTTP media on port 3000 and
ViVo/MetaStream/DeltaStream TCP media on port 12345. The startup HUD shows the
required `Quest IP` above the server URL:

```bash
sudo node system/Server/quest-trace-player.js \
  --quest-ip 192.0.2.2 \
  --wait-for-broadcast \
  system/Client/traces/lte.csv
```

Start Node before this command. The shaper installs the trace's first rate,
prints `armed`, then starts the trace clock when pressing A creates the next
broadcast. It auto-detects the routed server interface; pass `--interface
<server-nic>` only when that detection is wrong. Ctrl-C and normal trace
completion remove the root qdisc. Add `--hold` only when the final trace rate
must remain active. Each rate line reports the preceding interval's actual NIC
egress, drops, backlog, and cumulative shaped bytes; `root TBF verified`
confirms that the kernel shaper was installed instead of merely printing
requested rates. The token bucket has a 128 KiB floor so a 64 KiB TSO/GSO
packet can always leave the qdisc. A smaller bucket can wedge permanently
behind an offloaded packet while `overlimits` rises and egress stays at zero.
The player detects that signature and rebuilds the qdisc so TCP can retransmit
instead of losing the remainder of the experiment.

The CSV columns are `time,bandwidth`, in seconds and Mbps. Baseline ABR uses
`baselineAbrBandwidthMbps` as its initial estimate, then measures only the TCP
payload transfer; the wait for ViVo's next paced frame is excluded. Its TCP
reader runs independently from ordered point-cloud reconstruction, preventing
decode work from letting later frames accumulate in the socket buffer and
produce false memory-speed samples. The bounded queue drops no dependency
frames and eventually propagates sustained decode pressure through TCP
backpressure. Quest sends the raw DV/VV/OV priorities and the baseline server
fits them against exact current-frame tile sizes and the one global frame
budget. ORBIT's estimator
uses its measured HTTP segment goodput when `fullBandwidthMode` is false. Thus
the trace is the actual link cap for both paths, rather than an ABR hint. To
avoid unreliable destination classifiers on multiqueue NICs, the root token
bucket shapes **all egress on the selected server interface**, not only Quest
packets. Use a dedicated experiment NIC or avoid unrelated bulk transfers
while it is active. Normal completion and Ctrl-C restore the default qdisc.
