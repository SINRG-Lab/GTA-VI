from pathlib import Path
import json
import math
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from vstream import config
from vstream.util import get_size_bytes
import argparse

parser = argparse.ArgumentParser(description="Encode/decode PNG sequences with a resolution/CRF sweep")
# %% escapes the literal % - argparse %-formats help strings when rendering --help
parser.add_argument("--input-pattern",type=str,required=True,help="Input PNG pattern, e.g. /path/to/dancer_fr%%04d.png")
parser.add_argument("--out-root",type=str,required=True,help="Output root directory for compressed results")
parser.add_argument("--dataset-name",type=str,required=True,help="Dataset name for output files (e.g., dancer)")

# Basic settings
parser.add_argument("--start_idx", type=int, required=True, default=1)
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--frames", type=int, default=30,
                    help="Total frames to process; split into 1-second groups of --fps frames")
parser.add_argument("--preset", type=str, default=config.PRESET)
# Sourced from config so the measured corpus cannot drift from what is served.
parser.add_argument("--pix-fmt", type=str, default=config.PIX_FMT)

# A single 30-frame clip cannot fill a many-core box (720p tops out near 56 fps
# regardless of pool size), so throughput comes from running independent
# (group, resolution, crf) encodes side by side instead of widening each one.
_CPUS = os.cpu_count() or 4
parser.add_argument("--jobs", type=int, default=max(1, min(8, _CPUS // 6)),
                    help="Concurrent ffmpeg encodes")
parser.add_argument("--no-decode", action="store_true",
                    help="Encode only; skip decoding each clip back to PNGs. The "
                         "PNGs are ~50x the mp4 bytes and are only read by the R-D "
                         "collection path, so streaming-only objects do not need them.")
parser.add_argument("--x265-pools", type=int, default=0,
                    help="x265 thread pool size per encode (0 = cpus/jobs). "
                         "Pinned for reproducibility: changing it shifts output bytes slightly.")
# The texture codec.
#
# hevc is what the Quest's hardware decoder accepts and what the original corpus
# was measured with. h264 exists because browser HEVC support is Safari-only in
# practice (Firefox never, Chrome only where the OS provides hardware decode), so
# the web client renders untextured geometry against an HEVC corpus.
#
# The two codecs are NOT mixed in one tree. Write h264 to its own --out-root and
# point VS4D_COMPRESSED_ROOT / VS4D_MEGAMANIFEST / VS4D_MODELS_ROOT at it: the
# quality and bitrate models are fitted per codec, and config.py already keeps
# models with the corpus they were derived from for exactly this reason. Mixing
# them would mean the ladder optimising against an R-D curve that does not
# describe the media it is serving. The per-rep tag stays `w<res>_crf<crf>` in
# both trees so every downstream reader works unchanged.
parser.add_argument("--codec", choices=("hevc", "h264"), default="hevc",
                    help="texture codec; write each to its own --out-root")
# Decoding back to PNG is only needed by the R-D collection path
# (features/viewpoint_psnr_data), which reads ONE frame per object. Decoding
# every group multiplies the corpus by roughly 2.7x for data nothing reads.
parser.add_argument("--decode-groups", type=int, default=0,
                    help="decode only the first N groups back to PNG (0 = all). "
                         "The R-D path reads one frame per object, so 1 is "
                         "usually enough.")

args = parser.parse_args()
INPUT_PATTERN = args.input_pattern
OUT_ROOT = Path(args.out_root)
OUT_ROOT.mkdir(parents=True, exist_ok=True)
DATASET_NAME = args.dataset_name
N_FRAMES = args.frames
OUT_ROOT = OUT_ROOT / "texture" / f"{DATASET_NAME}"
OUT_ROOT.mkdir(parents=True, exist_ok=True)


FPS = args.fps
PRESET = args.preset
PIX_FMT = args.pix_fmt
CODEC = args.codec
# hvc1/avc1 rather than hev1/avc3, plus faststart: required for Android
# MediaCodec and Unity VideoPlayer to open the file, and what browsers expect
# from a progressive MP4.
ENCODER, VIDEO_TAG = {
    "hevc": ("libx265", "hvc1"),
    "h264": ("libx264", "avc1"),
}[CODEC]

# <resolution, crf>
resolution_levels = [240, 360, 480, 720, 960, 1440, 1920]
crf_levels = range(20, 37)

start_idx = args.start_idx
FFMPEG = "ffmpeg"

if FPS <= 0:
    raise ValueError(f"--fps must be positive, got {FPS}")
if N_FRAMES <= 0:
    raise ValueError(f"--frames must be positive, got {N_FRAMES}")

JOBS = max(1, args.jobs)
X265_POOLS = args.x265_pools if args.x265_pools > 0 else max(2, _CPUS // JOBS)

# Each group is one second of video: 300 frames at 30 fps -> 10 groups.
N_GROUPS = math.ceil(N_FRAMES / FPS)
if N_FRAMES % FPS:
    print(f"[WARN] {N_FRAMES} frames is not a multiple of {FPS} fps; "
          f"last group holds {N_FRAMES % FPS} frames.")
print(f"Splitting {N_FRAMES} frames into {N_GROUPS} group(s) of {FPS} frames "
      f"(start_idx={start_idx}).")
print(f"Encoding with {JOBS} concurrent job(s), x265 pools={X265_POOLS} "
      f"({_CPUS} cpus visible).")


def run_quiet(cmd):
    """Like util.run but silent unless it fails - parallel jobs interleave."""
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\n{p.stdout}\n{p.stderr}")


def encode_one(task):
    """Encode+decode a single (group, resolution, crf). Runs in a worker process."""
    g, g_start, g_frames, w, crf = task
    g_end = g_start + g_frames - 1

    group_dir = OUT_ROOT / f"{DATASET_NAME}_g{g:04d}"
    tag = f"w{w}_crf{crf}"
    vf = f"scale={w}:-2:flags=lanczos"
    out_mp4 = group_dir / f"{DATASET_NAME}_{tag}.mp4"

    # Decode to unique folder to avoid overwriting
    out_png_dir = group_dir / f"decoded_{tag}"
    out_png_pattern = str(out_png_dir / f"{DATASET_NAME}_fr%04d.png")


    decode_this_group = (not args.no_decode
                         and (args.decode_groups <= 0 or g < args.decode_groups))
    if not decode_this_group:
        out_png_dir = None
        out_png_pattern = None

    if decode_this_group:
        out_png_dir.mkdir(parents=True, exist_ok=True)

    if out_mp4.exists():
        # Still record stats: stats.jsonl is rewritten every run, so a skipped
        # encode must not drop its row from the sweep.
        status = "skip"
    else:
        run_quiet([
            FFMPEG,
            "-y",
            "-framerate", str(FPS),
            "-start_number", str(g_start),
            "-i", INPUT_PATTERN,
            "-vf", vf,
            "-frames:v", str(g_frames),
            "-c:v", ENCODER,
            "-preset", PRESET,
            "-pix_fmt", PIX_FMT,
            "-crf", str(crf),
            # Pinned pool size: keeps each job narrow enough that JOBS of them
            # fit the box, and keeps output bytes reproducible AT MATCHED
            # CONCURRENCY. Measured: re-encoding dancer group 0 with --jobs 1
            # reproduced all 119 reps byte for byte, but the same sweep run
            # while another 8-way encode loaded the machine differed on 2 of
            # 119 reps by about 1%. So `pools` bounds each encode's threads but
            # does not make output independent of what else is running; a
            # byte-exact claim about the corpus needs the original --jobs too.
            # x264 has no equivalent knob and rejects the flag.
            *(["-x265-params", f"pools={X265_POOLS}"] if CODEC == "hevc"
              else ["-threads", str(max(1, X265_POOLS))]),
            "-tag:v", VIDEO_TAG,
            "-movflags", "+faststart",
            str(out_mp4),
        ])
        if decode_this_group:
            run_quiet([
                FFMPEG,
                "-y",
                "-i", str(out_mp4),
                "-start_number", str(g_start),
                "-frames:v", str(g_frames),
                out_png_pattern,
            ])
        status = "ok"

    size_bytes = get_size_bytes(out_mp4)
    duration_sec = g_frames / FPS
    bitrate_mbps = (size_bytes * 8) / duration_sec / 1e6 if duration_sec > 0 else 0.0

    return status, {
        "group": g,
        "start_frame": g_start,
        "end_frame": g_end,
        "tag": tag,
        "width": w,
        "crf": crf,
        "frames": g_frames,
        "fps": FPS,
        "pix_fmt": PIX_FMT,
        "preset": PRESET,
        "vf": vf,
        "codec": CODEC,
        "encoder": ENCODER,
        "video_tag": VIDEO_TAG,
        "decoded": bool(decode_this_group),
        "container": "mp4",
        #"mp4_path": str(out_mp4),
        "mp4_size_bytes": size_bytes,
        "bitrate_mbps": bitrate_mbps,
        #"decoded_dir": str(out_png_dir),
    }


# ---- build the task list; order fixes stats.jsonl row order ----
tasks = []
for g in range(N_GROUPS):
    g_start = start_idx + g * FPS
    g_frames = min(FPS, N_FRAMES - g * FPS)
    (OUT_ROOT / f"{DATASET_NAME}_g{g:04d}").mkdir(parents=True, exist_ok=True)
    for w in resolution_levels:
        for crf in crf_levels:
            tasks.append((g, g_start, g_frames, w, crf))

print(f"{len(tasks)} encode(s) queued for {CODEC} ({ENCODER}) "
      f"({N_GROUPS} groups x {len(resolution_levels)} res x {len(crf_levels)} crf"
      + (f"; decoding the first {args.decode_groups} group(s))"
         if args.decode_groups > 0 and not args.no_decode
         else ("; not decoding)" if args.no_decode else "; decoding all)")))

if JOBS == 1:
    results = [encode_one(t) for t in tasks]
else:
    with ProcessPoolExecutor(max_workers=JOBS) as pool:
        results = list(pool.map(encode_one, tasks))

# ---- write one stats.jsonl per group, in task order ----
by_group = {}
skipped = 0
for status, rec in results:
    by_group.setdefault(rec["group"], []).append(rec)
    skipped += status == "skip"

for g, recs in sorted(by_group.items()):
    group_dir = OUT_ROOT / f"{DATASET_NAME}_g{g:04d}"
    stats_path = group_dir / "stats.jsonl"
    with stats_path.open("w") as fstats:
        for rec in recs:
            fstats.write(json.dumps(rec) + "\n")
    print(f"  g{g:04d}: frames {recs[0]['start_frame']}-{recs[0]['end_frame']} "
          f"({recs[0]['frames']}) -> {len(recs)} rows, {stats_path}")

if skipped:
    print(f"[SKIP] {skipped} encode(s) already existed and were reused.")
print(f"\nDone. {N_GROUPS} group(s) under: {OUT_ROOT}")
