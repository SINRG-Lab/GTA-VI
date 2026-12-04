# ViVo ORBIT adaptation

The original `Assets` folder contains the Unity scripts from the reproduction.
The original point-cloud segmentation program uses PCL, and the `.unitypackage`
is the packaged Unity plug-in.

That reproduction reused the PLY reader from
[keijiro/Pcx](https://github.com/keijiro/Pcx) and other public examples of
point-cloud rendering in Unity. It was written for the
[8i Voxelized Full Bodies dataset](http://plenodb.jpeg.org/pc/8ilabs/).

The maintained ORBIT implementation is in `orbitvivo`. It consumes the existing
five-level dataset at `datasets/ORBIT_datasets_rgbd`, partitions
each object's stable bounds into a 4x4x4 grid, Draco-encodes each tile, and uses
ViVo's distance, view, occlusion, and throughput rules. The Quest application's
`vivo` pipeline uses the same TCP point-splat renderer as MetaStream and
DeltaStream.

Validate the source ladder:

```bash
python -m baselines.ViVo.orbitvivo.inspect
```

Prepare tile assets (the source RGB-D, NPZ, and PLY files are referenced in
place and are not copied):

```bash
python -m baselines.ViVo.orbitvivo.prepare \
  --dataset-root datasets/ORBIT_datasets_rgbd \
  --output-dir datasets/ORBIT_vivo_tiles \
  --workers 16
```

All `level_*` folders under the dataset root are used in numeric folder order.
The folder suffix does not need to begin at zero: for example, `level_1` through
`level_6` become wire representation IDs 0 through 5. ViVo's original five PDL
decisions use the first five ranks; additional lower levels are bandwidth
fallbacks. Rerun preparation whenever levels are added, removed, or renamed.

Run ViVo:

```bash
python -m baselines.ViVo.orbitvivo.server \
  --dataset-root datasets/ORBIT_datasets_rgbd \
  --prepared-dir datasets/ORBIT_vivo_tiles \
  --output-dir results/vivo-run \
  --bandwidth-mbps 100
```

The served scene is the enabled object set in `vstream/config.py` — the same
list our mesh pipeline reads — so one edit there changes every system in a
comparison run. Prepared tiles may cover more objects than the scene does: the
server selects from them and refuses to start when a configured object was never
prepared, rather than quietly streaming a smaller scene than we measure against.
Add `--objects dancer mitch` to override the configured scene for one run.

Choose the pipeline on the Node server by editing
`system/Server/quest-launch.json`. For ViVo it should contain `"pipeline":
"vivo"`, `"baselinePort": 12345`, and the experiment's
`baselineAbrBandwidthMbps`. The baseline host is intentionally omitted: Node
fills it with the same address the Quest used to reach Node. You can set
`baselineHost` explicitly when the media server is on a different machine.

Node reads this file every time A is pressed, so changing it requires neither
an APK rebuild nor a Node restart. The Quest first fetches `/api/quest-launch`,
then opens the selected media path. Its HTTP URL must still point to Node
(normally port 3000); the ViVo process listens separately on port 12345. The
server publishes tile bounds and prepared sizes, the Quest runs the ViVo
selector, and it returns its chosen tile/representation map.

For a time-varying network trace, do not change `--bandwidth-mbps` every
second. It is only the server's startup fallback before Quest feedback arrives.
Run the Linux egress shaper instead:

```bash
sudo node system/Server/quest-trace-player.js \
  --quest-ip 192.0.2.2 \
  --wait-for-broadcast \
  system/Client/traces/lte.csv
```

The command installs and verifies a root token bucket, applying the real
bandwidth cap to ViVo TCP and ORBIT HTTP alike. Its per-rate output includes
the preceding interval's actual egress and cumulative shaped bytes. It shapes
all traffic leaving the selected server interface, so do not run unrelated
bulk transfers there during the experiment; Ctrl-C restores the default qdisc.
The token bucket has a 128 KiB minimum so the root qdisc can dequeue the 64 KiB
TSO/GSO packets commonly produced by the server NIC. Smaller buckets can wedge
at zero egress behind an offloaded packet. This floor is still kept small enough
to limit distortion in ViVo's sub-megabyte goodput samples, and the player
automatically rebuilds a qdisc if its byte counter stops while overlimits rise.
For mesh trace runs also set `"fullBandwidthMode": false` in
`system/Server/quest-launch.json`, so the Quest ABR follows delivered goodput.
ViVo starts from `baselineAbrBandwidthMbps` in `quest-launch.json` and then
measures TCP payload-transfer goodput without counting the server's intentional
30 fps pacing gaps. Reception is isolated from ordered point-cloud decoding by
a bounded, no-drop queue, so decode time cannot prefill the socket and inflate
the goodput measurement. Quest sends the raw distance/view/occlusion tile
priorities; the server fits them once against the exact Draco sizes for the
current frame and the global bandwidth budget. It does not divide bandwidth
equally per object or budget against sequence-wide maximum tile sizes.

The terminal prints one `[vivo][feedback]` and `[vivo][frame]` summary per
second. These include the measured bandwidth, view position, raw and final
quality histograms, visible tiles, frame budget, payload, downgrade count,
budget status, send time, and achieved source FPS. Full records are written to:

- `client_feedback.jsonl`: every Quest feedback packet and raw DV/VV/OV quality
  histogram.
- `server_frames.jsonl`: every final tile decision, exact bytes, global budget,
  final quality histogram, and timing.
- `packets.v4ds`: optional exact transmitted packet stream; created only with
  `--save-packets`.

After changing the Quest-side measurement and raw-priority selection code,
rebuild and reinstall the APK before collecting a run.

For MetaStream or
DeltaStream with the same tile/ABR policy, pass `--tile-catalog` and
`--ladder-root` to `baselines.DeltaStream.orbitstream.server`. DeltaStream holds
the selected tile/representation map for all five frames in a GOP.
