# User-study data contract

Each completed trial is self-contained under
`results/user_study/<participant>/<network-block>/<scene>/<trial>/`. The
participant value must be a pseudonymous code such as `p07`, never a name or
contact identifier.

Method order starts from the participant's Williams counterbalancing row and
rotates between scenes and named network traces. Network-block order is also
counterbalanced between participants. If a row places Mesh first, Mesh is moved
deterministically to position 2, 3, or 4. Thus the reference system never sets
the first-exposure anchor, while its allowed positions still rotate across
participants, scenes, and traces. The exact resulting order is stored in
`session.json`.

## Analysis files

- `trial_metadata.json`: participant join key, protocol/schema versions, trial
  order, true and blinded method labels, scene contract, coarse optional
  participant characteristics, network block and trace hash, runtime, Git
  revision, and privacy declaration.
- `questionnaire.json`: the four ratings, artifact choices, and time spent on
  each questionnaire page. Protocol v7 limits the seven issue choices to the
  two most severe; `none` remains an exclusive alternative. The file is copied
  from the broadcast archive.
- `objective_summary.json`: common fixed-source-time performance fields across
  all four methods. Every condition receives exactly `duration × sourceFps`
  presentation slots after startup; startup is reported separately.
- `frame_selections.jsonl`: normalized authoritative selection for every source
  or displayed frame. This is the primary input for offline reconstruction,
  PSNR, and SSIM.
- `integrity.json`: byte size and SHA-256 for every archived trial file.

## Authoritative replay evidence

The normalized selection file is an index, not a replacement for the original
telemetry:

- Mesh: `server/render_frames.jsonl` records the representation, logical media
  segment, exact manifest revision, absolute source frame, presentation slot,
  and freeze state actually displayed for every object. Exact manifests are
  archived under `server/manifests/`; `server/manifest_events.jsonl` records
  publication latency and failures.
- NAVA and ViVo: `media/server_frames.jsonl` records the final exact-byte-fitted
  object or tile decision for every generated frame. The prepared catalog and
  server dataset reconstruct those logged choices; user-study trials therefore
  do not duplicate the transmitted payload in `packets.v4ds`. Objective offline
  runs do retain that packet stream.
- LiVo: `media/server_segments.jsonl` records the representation, resolution,
  and culling fraction for every object. `frame_selections.jsonl` expands each
  segment decision to its constituent frames. Replay re-encodes those logged
  choices from the retained server dataset; user-study trials do not retain
  `packets.v4ds`, while objective offline runs do.
- `server/baseline_frames.jsonl` records which baseline frames were actually
  presented or repeated. Join it to selections by `frameId` when evaluating
  perceived playback instead of every generated source frame.
- `server/viewport_trace.csv` retains head pose because pose is a necessary
  input to viewpoint selection and culling. Controller poses are not recorded.
  New traces also contain playback-relative time and presentation slot. In
  objective offline mode, the first method's trace is replayed for the other
  methods in the same scene/network block and questionnaires are not collected.

## Comparable playback metrics

The Quest owns a fixed presentation clock for every pipeline. TCP EOF and Mesh
request completion do not end a condition early, and buffered media does not
extend it. At the last configured source-time slot, unfinished media work is
cancelled and the questionnaire begins.

- `startupDelayMs`: run start to the first visible decoded frame. It is outside
  the fixed presentation window.
- `expectedPresentationFrames` / `presentedFrames`: planned and elapsed 30 Hz
  source-time slots. A completed trial has equal values.
- `presentationCallbacks`: actual Unity presentation callbacks. If one Update
  spans multiple slots, it contributes one callback and the other slots are
  recorded in `renderScheduleDroppedFrames`.
- `achievedRenderFps`: measured render/update frames divided by playback wall
  time. For neural Vega this is the number of live-pose neural decoder
  dispatches, so it includes hash lookup, MLP evaluation, sorting, and drawing
  pressure instead of the 30 Hz source clock. `neuralDecodeFps` records the
  same Vega-specific counter explicitly; `presentationCallbackFps` remains the
  30 Hz content-presentation callback rate.
- `advancedFrames` / `contentAdvanceFps`: slots that reached new, non-stalled
  content. ViVo and NAVA use a one-frame decoded mailbox instead of overwriting
  frames, so all four methods consume source frames sequentially and at most
  once. `unpresentedSourceFrames` is the unfinished source tail when the fixed
  window ends.
- `repeatedFrames`, `freezeRatio`, and freeze durations: source-time slots for
  which the prior visual was held or content was unavailable. Intentional view
  culling (`FreezeReason=policy`) is excluded.
- `sourceFramesDropped`: unexpected gaps in baseline source IDs (normally zero
  under the sequential policy). This is separate from Quest render-schedule
  drops so the causes are not double-counted.

## Privacy boundary

Study records exclude names, exact birth dates, raw IP addresses, URLs/hosts,
device-unique identifiers, credentials, and controller trajectories. Optional
demographics are coarse categories and support `prefer-not`/`not-provided`.
The startup screen may display endpoint addresses operationally, but they are
not written into the study record or normal client logs.

Coarse characteristics can be supplied to the launcher with `--age-range`,
`--vr-experience`, `--vision-correction`, `--color-vision`, `--dominant-hand`,
and `--motion-sickness`. Every field defaults to `not-provided` and permits
`prefer-not`; there is intentionally no birth-date, name, or free-form
demographics field.
