# NAVA ORBIT adaptation

This baseline implements the object-level adaptation from *NAVA: A
Network-Adaptive View-Aware Volumetric Video Streaming Framework* for the
existing ORBIT point-cloud ladder. It does not run V-PCC, subsample point
clouds, or generate another media dataset.

NAVA reuses the Draco files and frame metadata already produced for ViVo. The
files remain spatially chunked so the existing Quest decoder can consume them,
but that storage detail is not an adaptation boundary: NAVA assigns one LoD to
an entire object, and all 64 cells of that object use the same representation.

The implementation follows the paper's runtime pipeline:

- linear and angular viewport prediction for the next segment;
- projected sequence-wide bounding-box area as the object visibility weight;
- harmonic delivered-goodput estimates reported by the Quest client;
- one joint, bandwidth-constrained representation choice per object and
  one-second segment;
- both exact dynamic-programming (`dp`) and real-time Lagrangian (`lm`)
  selectors; and
- all objects at the lowest LoD for the first segment.

The paper's DP utility is geometry PSNR. Existing ORBIT/ViVo metadata does not
contain point-to-point RMS or PSNR, so the default maps the existing point
density ratios onto a logarithmic quality scale. To use measured geometry PSNR,
pass `--quality-metadata values.json`, where values are ordered from the
highest-quality ORBIT representation to the lowest:

```json
{
  "objects": {
    "dancer": [48.1, 46.7, 44.2, 41.0, 37.8]
  }
}
```

Every prepared object must have an entry (an object ID string can be used in
place of its name).

Validate that the existing ladder and prepared ViVo assets match:

```bash
python -m baselines.NAVA.orbitnava.inspect \
  --dataset-root datasets/ORBIT_datasets_rgbd \
  --prepared-dir datasets/ORBIT_vivo_tiles
```

Run NAVA without preparing any new data:

```bash
python -m baselines.NAVA.orbitnava.server \
  --dataset-root datasets/ORBIT_datasets_rgbd \
  --prepared-dir datasets/ORBIT_vivo_tiles \
  --output-dir results/nava-run \
  --algorithm dp \
  --quality-cap level_2 \
  --bandwidth-mbps 300
```

`--quality-cap` is a quality ceiling. With `level_2`, NAVA can select levels
2–6 but cannot select the highest-quality `level_1` representation.
Packet capture is disabled by default; add `--save-packets` only when an exact
transmitted-payload archive is required.

The served scene is the enabled object set in `vstream/config.py` — the same
list our mesh pipeline reads — so one edit there changes every system in a
comparison run. The reused ViVo catalog may cover more objects than the scene
does: the server selects from it and refuses to start when a configured object
was never prepared. Add `--objects dancer mitch` to override the configured
scene for one run.

As in the paper, every object is always sent, so the available rate must be at
least the sum of all lowest-LoD object rates. If it is lower, NAVA retains the
lowest versions and reports `budget_satisfied: false`; TCP backpressure makes
the resulting stall measurable rather than silently dropping an object.

Set `"pipeline": "nava"` in `system/Server/quest-launch.json`. Keep the HTTP
URL on the Node port (normally 3000) and `baselinePort` on the NAVA TCP port
(normally 12345). `baselineTileCatalog` may continue to point to the reused
ViVo catalog for provenance; NAVA does not publish client-side tile ABR.

For a varying trace, use `system/Server/quest-trace-player.js` and set
`"fullBandwidthMode": false`, as for ViVo. NAVA writes the exact object choices,
screen-area weights, segment budget, objective, and transmitted sizes to
`server_frames.jsonl`, while client pose/goodput reports go to
`client_feedback.jsonl`.
