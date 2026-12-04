"""Central path and machine configuration for the 4DVideoStreaming pipeline.

Every *_ROOT / binary location can be overridden with a VS4D_* environment
variable (see below) so the code is no longer tied to one machine.

The active object set is the single OBJECTS list below: one ObjectSpec per
object, everything else (dataset dirs, frame templates, indices) is derived
from it. To add an object, add one ObjectSpec line.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path


def _env_path(var: str, default: Path) -> Path:
    return Path(os.environ.get(var, str(default))).expanduser()


# ----------------------------------------------------------------------------
# Roots
# ----------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
FILES_ROOT = _env_path("VS4D_FILES_ROOT", REPO_ROOT / "files")
RESULTS_ROOT = _env_path("VS4D_RESULTS_ROOT", REPO_ROOT / "results")
DATASETS_ROOT = _env_path("VS4D_DATASETS_ROOT", REPO_ROOT / "datasets")
# ORBIT layout: ground truth is baked into world coordinates in one tree, and the
# compressed corpus groups by kind (geometry/texture/features) then by object,
# rather than the older one-directory-per-object layout.
BAKED_ROOT = _env_path("VS4D_BAKED_ROOT", DATASETS_ROOT / "baked")
COMPRESSED_ROOT = _env_path("VS4D_COMPRESSED_ROOT", DATASETS_ROOT / "compressed")
# Models and the rep catalogue live with the corpus they were derived from, so
# a config pointed at one dataset tree cannot silently load another tree's models.
MODELS_ROOT = _env_path("VS4D_MODELS_ROOT", COMPRESSED_ROOT / "models")
RENDERS_ROOT = _env_path("VS4D_RENDERS_ROOT", COMPRESSED_ROOT / "renders")

MEGAMANIFEST_JSON = _env_path("VS4D_MEGAMANIFEST", COMPRESSED_ROOT / "megamanifest.json")
# GTAVI publishes the complete encoded grid. Other corpora can opt in once packaged.
GTAVI_CORPUS = os.environ.get("VS4D_GTAVI_CORPUS",
                            "1" if COMPRESSED_ROOT.name == "GTAVI_datasets_compressed" else "0") == "1"
USE_ENCODED_RATES = os.environ.get("VS4D_USE_ENCODED_RATES",
                                   "1" if GTAVI_CORPUS else "0") == "1"
GTAVI_QUALITY_TABLE = Path(__file__).parent / "ladder" / "gtavi_foreground_ssim.json"
QUALITY_ESTIMATOR = os.environ.get(
    "VS4D_GTAVI_QUALITY",
    "foreground-ssim" if GTAVI_CORPUS else "legacy",
)
if QUALITY_ESTIMATOR not in {"foreground-ssim", "legacy"}:
    raise ValueError(f"Unknown quality estimator {QUALITY_ESTIMATOR}")
QUALITY_MODEL = MODELS_ROOT / "quality_model.joblib"
BITRATE_MODEL = MODELS_ROOT / "bitrate_model.joblib"

# ----------------------------------------------------------------------------
# External tools
# ----------------------------------------------------------------------------
DRACO_BUILD = _env_path("VS4D_DRACO_BUILD", REPO_ROOT / "third_party/draco/build")
DRACO_ENCODER = str(DRACO_BUILD / "draco_encoder")
DRACO_DECODER = str(DRACO_BUILD / "draco_decoder")
VCA_BIN = str(_env_path("VS4D_VCA_BIN", REPO_ROOT / "third_party/VCA/build/source/apps/vca/vca"))

# ----------------------------------------------------------------------------
# Streaming system (client/server, lives in ./system) — QoE.py reads
# selections/viewpoints from the server's output dirs
# ----------------------------------------------------------------------------
SYSTEM_ROOT = _env_path("VS4D_SYSTEM_ROOT", REPO_ROOT / "system")
SERVER_SELECTIONS_ROOT = SYSTEM_ROOT / "Server/server_selections"
SERVER_VIEWPOINTS_DIR = SYSTEM_ROOT / "Server/server_viewpoints"
Client_VIEWPOINTS_DIR = SYSTEM_ROOT / "Client/viewpoints"

# ----------------------------------------------------------------------------
# Shared encode constants
# ----------------------------------------------------------------------------
FPS = 30
# A segment is 2 s. compress_texture writes 1 s groups, so a segment references
# two independently downloadable clips. The desktop client decodes the ordered
# pair directly; the server does not join or re-encode them.
N_FRAMES = 60
FRAMES_PER_SEG = 60
PRESET = "medium"
# 4:2:0 Main profile: what Quest 3's hardware decoder accepts, and what
# compress_texture measures. 4:4:4 needs HEVC Range Extensions (desktop only).
PIX_FMT = "yuv420p"
DRACO_CL = 7
RENDER_W = 1920
RENDER_H = 1920

# Raycast resolution for per-request viewpoint stats (mean_dist/portion).
# Much lower than RENDER_W/H: portion is an area fraction and mean_dist an
# average over thousands of samples, so a coarse grid is accurate enough.
VIEW_RAYCAST_W = int(os.environ.get("VS4D_VIEW_RAYCAST_W", 192))
VIEW_RAYCAST_H = int(os.environ.get("VS4D_VIEW_RAYCAST_H", 192))
# Baked OBJ/Draco coordinates are metres, while Open3D camera extrinsics and
# the quality model's mean-distance feature are millimetres. Raycasting must
# put the meshes in the camera/model coordinate system; otherwise every ray
# misses and normalize_weights necessarily returns equal values.
VIEW_RAYCAST_UNITS_PER_METER = float(
    os.environ.get("VS4D_VIEW_RAYCAST_UNITS_PER_METER", 1000.0))

# ----------------------------------------------------------------------------
# Client budget model — SHARED WITH THE JS CLIENT
# ----------------------------------------------------------------------------
# The client commits only a fraction of its bandwidth ESTIMATE each segment, so
# that a slightly optimistic estimate does not cause under-delivery:
#     bitrateBudget = estimatedBandwidth * multiplier
# It uses the lower "struggling" value when delivery is visibly behind (an object
# starving, a download backlog at the in-flight cap, or a late download).
#
# system/Client/client.js getBandwidthBudget() reads the SAME two environment
# variables, so this is the single place to change the margin. The server needs
# the number because it decides whether the ladder's published floor is
# affordable — if the cheapest published scene exceeds the client's budget the
# client hits its deficit path and freezes objects
# (ClientCore/abr.js selectObjectsToDownload).
#
# Raising these toward 1.0 makes the client spend more of its estimate, so the
# published floor has more room before it trips the client's deficit path — see
# LADDER_FLOOR_BUDGET_FRAC below.
CLIENT_BUDGET_MULTIPLIER = float(
    os.environ.get("VS4D_CLIENT_BUDGET_MULTIPLIER", 1))
CLIENT_BUDGET_MULTIPLIER_STRUGGLING = float(
    os.environ.get("VS4D_CLIENT_BUDGET_MULTIPLIER_STRUGGLING", 1))

# Ladder solver: "dp" (Lagrangian per-object DP, fast) or "milp" (ARTEMIS CBC).
LADDER_SOLVER = os.environ.get("VS4D_LADDER_SOLVER", "dp")

# Widest texture rung the ladder may publish, in pixels. 0 disables the cap.
#
# The client decodes texture chunks to memory so playback owns its pixels, and a
# decoded frame costs w*h*1.5 bytes however it is stored. At 1920 that is 5.5 MB
# per frame, so one 2-second segment for five objects is 1.66 GB - it does not
# fit in RAM, and writing it to disk instead would mean ~830 MB/s of sustained
# writes. At 960 the same scene is 415 MB and fits comfortably.
#
# This is a scene-size knob, not a quality preference: the ceiling is
# objects x pixels-per-frame. Five objects at 1920 costs the same as twenty at
# 960. Raise or remove it when the object count drops.
LADDER_MAX_TEXTURE_RESOLUTION = int(
    os.environ.get("VS4D_LADDER_MAX_TEXTURE_RESOLUTION", 960))

# Coarsest geometry rung the ladder may publish, as a draco -qp value. 0
# disables the floor.
#
# qp is quantization BITS, so it runs the other way from the texture cap above:
# higher qp is finer quantization, more bits and a bigger .drc, and the corpus
# covers qp 4..15 (compression/compress_geometry.py compression_levels). A floor
# of 10 therefore drops qp 4-9 and keeps 10-15.
#
# The floor applies after the Pareto prefilter, which already thins the corpus to
# roughly {4,7,9,11,13,15} on the current catalogue — so a floor of 10 leaves
# {11,13,15} rather than anything at exactly 10.
#
# This is a quality preference, not a memory rail: low qp does not cost the
# client anything to hold, it just visibly quantizes the mesh onto a coarse
# lattice. Raising the floor removes the cheap rungs the solver falls back to
# under a tight link, so the object gets skipped rather than served coarse when
# nothing affordable is left.
LADDER_MIN_GEOMETRY_QP = int(
    os.environ.get("VS4D_LADDER_MIN_GEOMETRY_QP", 0))
# Hard eligibility limit for GTA-VI mesh selection, independent of baseline profiles.
GTAVI_MESH_MIN_QP = 6 if GTAVI_CORPUS else 0

# Cap on the EXPECTED SERVED scene bitrate (Mbps) for ladder construction:
#     sum_o (1/n_o) sum_i r_i * b_floor(i) <= C_cap
# i.e. the demand-weighted mean of what the client would actually consume. It is
# enforced by a Lagrange multiplier lambda, bisected until the cap is met.
#
# SET THIS LOOSE. The cap is a SAFETY RAIL, not the ceiling control.
#
# The published ceiling must sit ABOVE the link or the client cannot spend its
# bandwidth. But C_cap constrains the demand-weighted MEAN of what the client
# consumes, while the ceiling is the MAX of the menu — different statistics of the
# same distribution. Tightening the cap pulls the whole distribution down, max
# included, so a tight cap works directly against a high ceiling. Measured over
# the recorded run (23 segments, 120-245 Mbps), varying only this factor:
#
#     factor    0.95    1.1    1.3    1.4+
#     ceil/est  1.02   1.24   1.25   1.25     median
#     below 1x   39%    13%    20%     7%     <- segments the client cannot fill
#     lambda>0   47%    33%    13%     0%
#     regret   0.288  0.236  0.168  0.060     <- lower is better
#
# Everything that matters improves as the cap loosens, and the cap is fully slack
# from ~1.4 up (1.4/1.5/1.6/2.0 give identical results). Tightening it only
# throttles a ladder that was already affordable: since the demand runs to each
# object's catalogue maximum, the UNCONSTRAINED ceiling is already ~1.25-1.32x the
# estimate, which is the goal. Do not tune this to keep lambda busy — lambda being
# active is a means, not an end.
#
# What it is still for: a rail against demand skewing high (say a viewpoint change
# makes many objects important at once) and pushing expected cost past the link.
# It costs nothing while slack. 1.4 is the smallest fully-slack value, so it gives
# the most protection without throttling normal operation.
#
# The residual segments that still publish below the estimate are all at the very
# top of the range (est 231-245, ceiling 228-243 against a 305 Mbps catalogue).
# Those are limited by the front's sparsity and the 8-rung budget, not by the cap:
# the top two fifths of each object's front hold only 3-5 reps, so 8 rungs spread
# over the range abandon the sparse tail. Only pinning the top rung fixes those.
#
# Two ways to set it:
#   LADDER_C_CAP_FACTOR  multiple of the client's bandwidth ESTIMATE (default).
#   LADDER_C_CAP        absolute Mbps, overrides the factor. Used when no client
#     bandwidth is available (offline/default manifest generation).
# ladder_service additionally floors the result at the scene floor, because a cap
# below what the catalogue can achieve is infeasible and makes the solver fall
# back to a degenerate stack of near-identical floor rungs.
LADDER_C_CAP_FACTOR = float(os.environ.get("VS4D_LADDER_C_CAP_FACTOR", 1.4))
LADDER_C_CAP = (float(os.environ["VS4D_LADDER_C_CAP"])
                if os.environ.get("VS4D_LADDER_C_CAP") else None)


def c_cap_for_bandwidth(bandwidth_mbps=None):
    """Expected-served-bitrate cap for this interval, in Mbps, or None.

    Absolute LADDER_C_CAP wins; otherwise scale the client's estimate by
    LADDER_C_CAP_FACTOR. Returns None when neither is available, which disables
    the lambda path entirely.
    """
    if LADDER_C_CAP is not None:
        return float(LADDER_C_CAP)
    if bandwidth_mbps and float(bandwidth_mbps) > 0 and LADDER_C_CAP_FACTOR > 0:
        return LADDER_C_CAP_FACTOR * float(bandwidth_mbps)
    return None

# Ladder objective mix: alpha*quality + (1-alpha)*bandwidth-savings.
# 1.0 = pure weighted quality. The ARTEMIS savings term REWARDS serving below
# request, which makes the solver shed demanded rungs of low-weight objects.
# NOTE: at Q_bound=S_bound=1.0 the two terms are not commensurate - quality is
# in dB (25-43) and savings in Mbps - so alpha=0.5 lets savings dominate by
# ~7x and collapses the ladder onto the cheapest rungs. Calibrate the bounds
# before moving alpha off 1.0.
LADDER_ALPHA = float(os.environ.get("VS4D_LADDER_ALPHA", 1.0))

# Rung budget: the coupling constraint that lets viewpoint-derived object
# weights shape the ladder now that C_cap is off (importance decides who gets
# manifest granularity), and — because an unconstrained ladder just saturates
# every object's catalog — the main lever on how responsive the menu is to
# bandwidth. Two forms, see solver_dp._resolve_rung_budget:
#
#   LADDER_RUNG_BUDGET       ABSOLUTE total rungs across all objects. This is an
#     encoding/storage/MPD cost cap, so it is object-count dependent BY DESIGN:
#     more objects means fewer rungs each. Beware that a value tuned for one
#     scene size silently stops binding on a smaller one (44 binds at 7 objects,
#     is a no-op at 5, and pins every object to its floor at 12).
#
#   LADDER_RUNG_BUDGET_FRAC  position in [0,1] within [sum min_o, sum l_o]:
#     0 pins every object at its floor, 1 is unconstrained. Scales with the
#     object count and with min_o/l_o, so it keeps its meaning when the scene
#     changes. PREFER THIS unless you are capping an actual cost.
#
# The absolute value wins if both are set. Both None = no coupling.
LADDER_RUNG_BUDGET = (int(os.environ["VS4D_LADDER_RUNG_BUDGET"])
                      if os.environ.get("VS4D_LADDER_RUNG_BUDGET") else None)
LADDER_RUNG_BUDGET_FRAC = (float(os.environ["VS4D_LADDER_RUNG_BUDGET_FRAC"])
                           if os.environ.get("VS4D_LADDER_RUNG_BUDGET_FRAC") else None)

# ---- synthesized demand distribution (simulate_requests_from_bandwidth) ----
# Number of budget samples per object. MUST exceed the per-object rung cap
# (PerObjectParams.l_o, currently 8): if the demand has no more distinct
# support points than the ladder has rungs, the ladder covers every demanded
# rung exactly, the objective goes flat, and the tie-break picks the menu.
LADDER_DEMAND_N_BUDGETS = int(os.environ.get("VS4D_LADDER_DEMAND_N_BUDGETS", 48))

# The demand for object o spans [floor_target_o, b_max_o], log-uniform.
#
# There is deliberately NO knob for the upper end: it is always that object's
# catalogue maximum, independent of bandwidth. That is what makes the
# unconstrained solution expensive enough for LADDER_C_CAP_FACTOR's lambda to
# have something to trim, and lambda is the only ceiling control. A previous
# design parameterised both ends of a band and tried to steer the ceiling with
# the upper one; it failed because both ends compete for one fixed rung budget
# (see the LADDER_C_CAP comment above).
#
# Bandwidth therefore enters the demand in exactly ONE place: floor_target_o,
# which is the per-object share of the floor-tracking bandwidth (a trailing
# minimum, see pipeline.floor_tracking_bandwidth). Two guards bound it, and both
# are load-bearing:
#
#   LADDER_FLOOR_BUDGET_FRAC   sum_o floor_target_o <= frac * BW_floor. Without a
#     scene-level bound the per-object guard below still let the floor reach
#     1.00x the estimate, leaving the client zero slack and putting it one
#     estimate error away from its deficit/freeze path
#     (ClientCore/abr.js selectObjectsToDownload). Keep at or under
#     CLIENT_BUDGET_MULTIPLIER_STRUGGLING with margin to spare.
#
#   LADDER_DEMAND_MIN_SUPPORT  floor_target_o may not rise above the Nth rep from
#     the top of that object's front, so at least N candidates always remain
#     above the floor. Bounds the floor by the front's actual DENSITY rather than
#     by an arbitrary ratio, which matters because the front is heavily
#     bottom-loaded (55-60% of reps sit in the cheapest fifth of each range, and
#     the top two fifths hold only 3-5). Without it the floor water-fills up to
#     b_max and the demand collapses to a single point: measured support of 1.
LADDER_FLOOR_BUDGET_FRAC = float(os.environ.get("VS4D_LADDER_FLOOR_BUDGET_FRAC", 0.8))
LADDER_DEMAND_MIN_SUPPORT = int(os.environ.get("VS4D_LADDER_DEMAND_MIN_SUPPORT", 12))
# Exponent tempering the surplus split across objects (w_o^gamma). 1.0 =
# proportional to weight. Water-filling already redistributes away from
# objects that physically cannot use more, so this is rarely needed.
LADDER_DEMAND_GAMMA = float(os.environ.get("VS4D_LADDER_DEMAND_GAMMA", 1.0))

# ---- floor safety / responsiveness ----
# The published floor rises with bandwidth, which removes the client's cheap
# fallback. To make that safe the floor tracks a trailing MINIMUM of recent
# bandwidth (rises only once bandwidth has held up) while the ceiling tracks the
# current estimate (a stale-high ceiling is inert; a stale-high floor strands
# the client). Mirrors the client's own drop guard at client.js:328-330.
LADDER_FLOOR_TRACK_WINDOW = int(os.environ.get("VS4D_LADDER_FLOOR_TRACK_WINDOW", 5))
# On a bandwidth up-step the ladder must cross several rungs at once; the normal
# switch budget makes that take ~3 segments, during which the client cannot
# spend what it has. Relax beta_o for one interval when bandwidth jumps.
LADDER_BETA_UPSTEP = int(os.environ.get("VS4D_LADDER_BETA_UPSTEP", 6))
LADDER_UPSTEP_RATIO = float(os.environ.get("VS4D_LADDER_UPSTEP_RATIO", 1.25))


# ----------------------------------------------------------------------------
# Active objects
# ----------------------------------------------------------------------------
# Everything about an object is derived from one ObjectSpec:
#   name        catalog key; also the per-kind subdirectory under COMPRESSED_ROOT
#               (features/<name>/, geometry/<name>/, texture/<name>/)
#   prefix      frame file prefix: files are <prefix>_<frame_token>.{obj,png}
#   start_frame first frame index of the sequence
#   n_frames    how many frames the sequence actually has; sets the loop period
#   frame_token printf form of the frame field ("fr%04d", or "%06d" for UMA)
#   mesh_dir    GT dir under BAKED_ROOT when it differs from `name`
#   enabled     False keeps the entry addressable but out of every served table
#
# The list ORDER matters: an enabled object's position is its index in the
# composed view maps (compose_object_id_and_tri_id) and in GT_FIRST_FRAME_MESHES.
#
# The LiVo/NAVA/ViVo baselines serve this same enabled set (baselines/objects.py),
# so one edit here changes the scene for every system in a comparison run. They
# match on NAME against their own RGB-D corpus, and refuse to start when an
# object enabled here was never prepared for them - the thomas copies below, for
# instance, exist only in the mesh corpus.


@dataclass(frozen=True)
class ObjectSpec:
    name: str
    prefix: str
    start_frame: int = 1
    n_frames: int = 300          # frames available in the source sequence
    frame_token: str = "fr%04d"  # UMA sequences are a bare 6-digit counter
    mesh_dir: str = ""           # empty = same as name
    enabled: bool = True         # listed but not served when False

    @property
    def gt_dir(self) -> Path:
        return BAKED_ROOT / (self.mesh_dir or self.name)

    @property
    def features_dir(self) -> Path:
        return COMPRESSED_ROOT / "features" / self.name

    @property
    def geometry_dir(self) -> Path:
        return COMPRESSED_ROOT / "geometry" / self.name

    @property
    def texture_dir(self) -> Path:
        return COMPRESSED_ROOT / "texture" / self.name

    @property
    def compressed_dir(self) -> Path:
        # Back-compat alias: callers that want "the object's compressed tree".
        return COMPRESSED_ROOT

    def frame_name(self, frame: int) -> str:
        return f"{self.prefix}_{self.frame_token % frame}"

    @property
    def _digits_fmt(self) -> str:
        """Just the numeric conversion, without any 'fr' lead-in."""
        return self.frame_token[self.frame_token.index("%"):]

    def frame_id(self, frame: int) -> str:
        """Frame id as compress_geometry names its output dirs.

        That id is the last digit run of the source filename, so it is the
        token's digits only: dancer -> "0001", UMA3 -> "005080".
        """
        return self._digits_fmt % frame

    def corpus_geometry_dir(self, frame: int) -> Path:
        return self.geometry_dir / f"{self.name}_{self.frame_id(frame)}"

    def corpus_drc(self, frame: int, qp: int) -> Path:
        return self.corpus_geometry_dir(frame) / f"{self.name}_qp_{qp}.drc"

    def corpus_texture_mp4(self, frame: int, resolution: int, crf: int,
                           group_frames: int) -> Path:
        group = (int(frame) - self.start_frame) // int(group_frames)
        return (self.texture_dir / f"{self.name}_g{group:04d}"
                / f"{self.name}_w{resolution}_crf{crf}.mp4")

    def corpus_texture_groups(self, start_frame: int, n_frames: int,
                              resolution: int, crf: int,
                              group_frames: int) -> list:
        """Corpus clips covering [start_frame, start_frame + n_frames), in order.

        A 2 s segment spans two 1 s groups; the packager publishes them in this
        order so the client can decode them as one continuous frame sequence.
        """
        if int(n_frames) % int(group_frames):
            return []          # segment does not tile the groups; caller falls back
        return [self.corpus_texture_mp4(int(start_frame) + i * int(group_frames),
                                        resolution, crf, group_frames)
                for i in range(int(n_frames) // int(group_frames))]

    @property
    def png_template(self) -> str:
        return str(self.gt_dir / f"{self.prefix}_{self.frame_token}.png")

    @property
    def obj_template(self) -> str:
        return str(self.gt_dir / f"{self.prefix}_{self.frame_token}.obj")

    @property
    def first_frame_mesh(self) -> str:
        return str(self.gt_dir / f"{self.frame_name(self.start_frame)}.obj")

    @property
    def segments_per_loop(self) -> int:
        """Distinct segments before the sequence repeats."""
        return max(1, self.n_frames // FRAMES_PER_SEG)

    def segment_start_frame(self, t: int) -> int:
        """First source frame of logical segment `t`, wrapping at the end.

        Sequences have different lengths (600 for UMA, 300 for the captures, 60
        for the audience copies), so each wraps on its own period instead of the
        whole scene being pinned to one shared segment.
        """
        return self.start_frame + (int(t) % self.segments_per_loop) * FRAMES_PER_SEG


# The ORBIT scene. Frame counts are the real sequence lengths, so each object
# loops on its own period rather than every object being pinned to one segment.
ALL_OBJECTS = [
    ObjectSpec("dancer",     "dancer",            start_frame=1,    n_frames=300),
    ObjectSpec("basketball", "basketball_player", start_frame=1,    n_frames=300),
    ObjectSpec("mitch",      "mitch",             start_frame=1,    n_frames=300),
    ObjectSpec("thomas",     "thomas",            start_frame=618,  n_frames=300),
    ObjectSpec("UMA0", "UMA0", start_frame=900,  n_frames=600, frame_token="%06d"),
    ObjectSpec("UMA1", "UMA1", start_frame=1800, n_frames=600, frame_token="%06d"),
    ObjectSpec("UMA2", "UMA2", start_frame=3900, n_frames=600, frame_token="%06d"),
    ObjectSpec("UMA3", "UMA3", start_frame=4900, n_frames=600, frame_token="%06d"),
    ObjectSpec("UMA4", "UMA4", start_frame=900,  n_frames=600, frame_token="%06d"),

    # Audience copies for the scale test: same thomas capture baked into 10 scene
    # positions, 60 frames each so they loop every segment. Compressed and ready
    # to serve, but left disabled so the default catalogue stays at 9 objects -
    # flip enabled=True (or set VS4D_ENABLE_THOMAS_COPIES=1) to load the scene up.
    *[
        ObjectSpec(f"thomas_{i:02d}", "thomas", start_frame=620, n_frames=60,
                   mesh_dir=f"thomas_{i:02d}",
                   enabled=os.environ.get("VS4D_ENABLE_THOMAS_COPIES", "0") == "1")
        for i in range(1, 11)
    ],
]

# A prepared corpus can supply its own ordered ObjectSpec records.
if catalog_path := os.environ.get("VS4D_OBJECT_CATALOG"):
    with Path(catalog_path).expanduser().open() as catalog_file:
        ALL_OBJECTS = [ObjectSpec(**record) for record in json.load(catalog_file)]
    if not ALL_OBJECTS or len({s.name for s in ALL_OBJECTS}) != len(ALL_OBJECTS):
        raise ValueError(f"Expected a nonempty catalog with unique object names in {catalog_path}")

# Everything downstream sees only the enabled objects.
OBJECTS = [s for s in ALL_OBJECTS if s.enabled]
DISABLED_OBJECTS = [s for s in ALL_OBJECTS if not s.enabled]

OBJECT_SPECS = {s.name: s for s in ALL_OBJECTS}

# Derived catalogs (dict/list views used across the pipeline)
OBJECT_FEATURES = {s.name: str(s.features_dir) for s in OBJECTS}
OBJECT_COMPRESSED = {s.name: str(s.compressed_dir) for s in OBJECTS}
OBJECT_GT_DIR = {s.name: str(s.gt_dir) for s in OBJECTS}
OBJ_TO_IDX = {s.name: i for i, s in enumerate(OBJECTS)}
START_FRAME_IDXS = {s.name: s.start_frame for s in OBJECTS}
GT_NAME_PREFIX = {s.name: s.prefix for s in OBJECTS}
GT_FIRST_FRAME_MESHES = [s.first_frame_mesh for s in OBJECTS]
GT_PNG_TEMPLATES = {s.name: s.png_template for s in OBJECTS}
GT_OBJ_TEMPLATES = {s.name: s.obj_template for s in OBJECTS}
SEGMENTS_PER_LOOP = {s.name: s.segments_per_loop for s in OBJECTS}


def segment_start_frames(t: int) -> dict:
    """First source frame per object for logical segment `t`.

    Replaces the old fixed START_FRAME_IDXS at packaging/manifest time: segment 0
    starts each object at its own first frame, and later segments walk forward
    through the sequence, wrapping independently when each one runs out.
    """
    return {s.name: s.segment_start_frame(t) for s in OBJECTS}


# ----------------------------------------------------------------------------
# Packaging cache layout (files/cache/{draco,geom,tex})
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class CacheDirs:
    files_root: Path
    cache_root: Path
    draco: Path
    tex: Path

    def ensure(self) -> None:
        for p in (self.files_root, self.draco, self.tex):
            p.mkdir(parents=True, exist_ok=True)


def cache_dirs(files_root: Path = FILES_ROOT) -> CacheDirs:
    files_root = Path(files_root)
    cache_root = files_root / "cache"
    return CacheDirs(
        files_root=files_root,
        cache_root=cache_root,
        # No "geom" slot: it cached decimated OBJs, and decimation is gone.
        draco=cache_root / "draco",
        tex=cache_root / "tex",
    )
