// Burst decoder for one 1-second texture chunk.
//
// Unity's VideoPlayer only ever exposes a live, real-time decoder holding a
// single current frame, which forced one MediaCodec instance to stay open per
// object per temporal part for the whole segment. That is what capped playback:
// every measured stall was an object waiting for a decoder to open.
//
// This decodes an entire chunk as fast as the hardware allows, hands back all
// frames as tightly packed NV12, and releases the codec. Playback then indexes
// into memory with no decoder involved at all, exactly like the Draco geometry
// path next door.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <media/NdkMediaCodec.h>
#include <media/NdkMediaExtractor.h>
#include <media/NdkMediaFormat.h>

namespace {

// MediaCodec colour formats we can read back. Anything else is rejected loudly
// rather than silently producing green frames.
constexpr int32_t kFormatYUV420Planar = 19;      // I420
constexpr int32_t kFormatYUV420SemiPlanar = 21;  // NV12
constexpr int32_t kFormatYUV420Flexible = 0x7F420888;
// Never block while either side of the codec can still make progress. A single
// 10 ms timeout used to be applied to both dequeues, and since output is not
// ready while the hardware pipeline fills, the first several iterations of every
// chunk each burned the whole 10 ms. Measured against a 240-square chunk - 1.7
// Mpixel, which the decoder itself gets through in about a millisecond - that
// showed up as 101 ms of "decode", almost none of which was decoding. The fixed
// cost was roughly the same for a 960-square chunk sixteen times the size.
constexpr int64_t kPollUs = 0;
// Paid only when neither input nor output moved, i.e. genuinely waiting on the
// hardware. Small enough that draining a stalled pipeline costs milliseconds
// rather than hundreds.
constexpr int64_t kIdleUs = 1000;
// Burst decoding rather than playback. Configured from the extractor's track
// format alone, the component paces itself against the stream's declared frame
// rate: measured across a run, a chunk cost 8.78 ms per frame at 960 square and
// 8.74 ms at 720 square - identical wall time for 1.8x the pixels, from files of
// different bitrates, which is not pixel work and not entropy decoding. These
// are the two keys Android documents for offline decoding; neither was set.
//
// No NDK constant is used for either name. AMEDIAFORMAT_KEY_OPERATING_RATE
// arrived in API 28 and both are plain string keys handed straight to the
// component, so the literals work the same way "slice-height" does below.
constexpr const char* kOperatingRateKey = "operating-rate";
constexpr const char* kPriorityKey = "priority";
// Short.MAX_VALUE, which is what Android's own transcoding path requests to
// mean "as fast as the component will go". 0 is realtime priority and 1 is best
// effort; best effort is what lifts the rate cap.
//
// Both are caller-supplied rather than fixed here, because they were applied
// together and per-frame time got worse. Best effort also tells the codec
// service this instance has no deadline, which with several instances open may
// be read as licence to throttle, so the two have to be separable to tell which
// one did what. A non-positive rate or a negative priority leaves that key
// unset, reproducing the behaviour from before they were introduced.
constexpr int32_t kBurstOperatingRate = 32767;
constexpr int32_t kBestEffortPriority = 1;
// Long enough that a component still settling after a flush hands back an input
// buffer, short enough that a wedged one falls through to a fresh session rather
// than stalling the slot. Only paid on the parameter-set submission, which is
// three buffers at most.
constexpr int64_t kConfigTimeoutUs = 10000;
// AMEDIACODEC_BUFFER_FLAG_CODEC_CONFIG is an enum constant rather than a macro,
// so it cannot be probed with #ifdef across NDK versions. The value is ABI
// stable and matches MediaCodec.BUFFER_FLAG_CODEC_CONFIG.
constexpr uint32_t kBufferFlagCodecConfig = 2;
// How many configured codecs may stay alive between chunks.
//
// This has to exceed the number of chunks decoding at once, not merely equal
// it: a session in use is not available to check out, so a cap equal to the
// slot count leaves nothing on the shelf and every chunk builds its own codec
// while evicting someone else's. Simulated against the mix a nine-object run
// actually decoded - 75% at 960 square, 20% at 1440, 5% at 720, each object
// holding its resolution for several segments - the hit rate goes 42% at cap ==
// slots, 86% at slots + 2, and 96% at slots + 4, where it flattens.
//
// Headroom is not free: an idle session still holds its buffer pool, which at
// 1440 square is tens of megabytes against the same transient budget the
// staging path is already fighting for. So the caller should set this from the
// decode gate's slot count - slots + 4 is the knee - rather than leave it at a
// default that can only be right for one setting. Eight covers the four slots
// the gate currently grants.
constexpr int32_t kDefaultMaxSessions = 8;

struct Decoded {
    int32_t width = 0;
    int32_t height = 0;
    int32_t frames = 0;
    // Reported so a wrong readback is diagnosable from the server log instead
    // of only as a wrong-looking picture.
    int32_t colorFormat = 0;
    int32_t stride = 0;
    int32_t sliceHeight = 0;
    std::vector<uint8_t> nv12;  // frames * width * height * 3 / 2
    std::string error;
    // Which component actually serviced the decode. Android substitutes a
    // software decoder without complaint once the hardware one is out of
    // instances, and nothing else in the pipeline can tell the difference - a
    // software HEVC decode at 960 square runs roughly a fifth of the rate, which
    // on its own would account for the gap between the headset's rated pixel
    // throughput and what this workload achieves.
    std::string codecName;
    // Where a chunk's wall time goes. Only the decode loop scales with pixels;
    // the rest is per-session cost paid 18 times a segment for 30 frames of work
    // each, so the split decides whether the fix is fewer pixels or fewer
    // sessions.
    int32_t openUs = 0;
    int32_t configureUs = 0;
    int32_t decodeUs = 0;
    int32_t copyUs = 0;
    int32_t teardownUs = 0;
    // Inside the decode loop. `decodeUs` on its own cannot tell "the component
    // is pacing us" from "the loop is spinning on a poll that never blocks",
    // and those two have opposite fixes. inputUs and waitUs are subsets of
    // decodeUs; whatever they do not account for is this loop's own work.
    int32_t inputUs = 0;       // feeding the codec
    int32_t waitUs = 0;        // blocked in dequeueOutputBuffer
    int32_t firstFrameUs = 0;  // loop entry -> first picture out, i.e. pipeline fill
    int32_t iterations = 0;
    int32_t idleWaits = 0;     // iterations that paid kIdleUs because nothing moved
    int32_t samples = 0;       // input buffers queued
    // Deepest the pipeline ever got: samples queued but not yet returned as
    // pictures. If this sits at one or two, the component is being starved by
    // the loop rather than pacing it, and the input buffer count is the limit.
    int32_t maxDepth = 0;
    // The hints actually accepted, or 0 / -1 if the component refused them and
    // was configured clean. Distinguishes "the hint did not help" from "the hint
    // was never applied".
    int32_t operatingRate = 0;
    int32_t priority = -1;
    // Whether this chunk ran on a codec that was already configured and started,
    // and whether it had to be decoded twice because that codec then declined
    // the stream. A pool that silently misses every time looks exactly like a
    // pool that works, apart from these two.
    int32_t sessionReused = 0;
    int32_t sessionRetried = 0;
    int32_t liveSessions = 0;
};

using Clock = std::chrono::steady_clock;

int32_t Micros(Clock::time_point from, Clock::time_point to) {
    return static_cast<int32_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(to - from).count());
}

// The preparation tool appends exactly one top-level `free` box to some parts,
// and the extractor refuses a file whose last box is that padding. The old
// texture cache stripped it while republishing; nothing republishes any more, so
// the trailing box is skipped here by passing an explicit length instead.
int64_t PlayableLength(int fd, int64_t fileLength) {
    int64_t position = 0;
    uint8_t header[8];
    while (position + 8 <= fileLength) {
        if (pread(fd, header, sizeof(header), position) != sizeof(header)) break;
        const uint32_t size = (static_cast<uint32_t>(header[0]) << 24)
                            | (static_cast<uint32_t>(header[1]) << 16)
                            | (static_cast<uint32_t>(header[2]) << 8)
                            | static_cast<uint32_t>(header[3]);
        if (size < 8 || position + static_cast<int64_t>(size) > fileLength) break;
        if (std::memcmp(header + 4, "free", 4) == 0
            && position + static_cast<int64_t>(size) == fileLength) {
            return position;
        }
        position += size;
    }
    return fileLength;
}

int32_t FormatInt(AMediaFormat* format, const char* key, int32_t fallback) {
    int32_t value = 0;
    return AMediaFormat_getInt32(format, key, &value) ? value : fallback;
}

struct Crop {
    int32_t left, top, right, bottom;  // Inclusive Android pixel coordinates.
};

Crop ReadCrop(AMediaFormat* format, Crop fallback) {
    Crop crop;
    if (AMediaFormat_getRect(format, "crop", &crop.left, &crop.top, &crop.right, &crop.bottom)
        || AMediaFormat_getRect(format, AMEDIAFORMAT_KEY_DISPLAY_CROP,
                                &crop.left, &crop.top, &crop.right, &crop.bottom)) return crop;
    return {FormatInt(format, "crop-left", fallback.left),
            FormatInt(format, "crop-top", fallback.top),
            FormatInt(format, "crop-right", fallback.right),
            FormatInt(format, "crop-bottom", fallback.bottom)};
}

struct OutputLayout {
    Crop crop;
    int32_t stride, sliceHeight, colorFormat;
};

bool AdoptLayout(Decoded* out, AMediaFormat* format, Crop trackCrop, OutputLayout* layout) {
    const int32_t codedWidth = FormatInt(format, AMEDIAFORMAT_KEY_WIDTH, out->width);
    const int32_t codedHeight = FormatInt(format, AMEDIAFORMAT_KEY_HEIGHT, out->height);
    // Some components report coded dimensions without repeating the track crop.
    const Crop crop = ReadCrop(format, trackCrop);
    if (crop.left < 0 || crop.top < 0 || crop.right < crop.left || crop.bottom < crop.top
        || crop.right >= codedWidth || crop.bottom >= codedHeight
        || (crop.left & 1) || (crop.top & 1)) {
        out->error = "invalid decoder output crop";
        return false;
    }
    const int32_t width = crop.right - crop.left + 1;
    const int32_t height = crop.bottom - crop.top + 1;
    if ((width & 1) || (height & 1)
        || (out->frames > 0 && (width != out->width || height != out->height))) {
        out->error = "odd or changing visible dimensions in texture chunk";
        return false;
    }
    out->width = width;
    out->height = height;
    out->stride = FormatInt(format, AMEDIAFORMAT_KEY_STRIDE, codedWidth);
    out->sliceHeight = FormatInt(format, "slice-height", codedHeight);
    out->colorFormat = FormatInt(format, AMEDIAFORMAT_KEY_COLOR_FORMAT, kFormatYUV420SemiPlanar);
    if (out->colorFormat != kFormatYUV420Planar && out->colorFormat != kFormatYUV420SemiPlanar
        && out->colorFormat != kFormatYUV420Flexible) {
        out->error = "unsupported colour format " + std::to_string(out->colorFormat);
        return false;
    }
    *layout = {crop, std::max(out->stride, codedWidth), std::max(out->sliceHeight, codedHeight),
               out->colorFormat};
    return true;
}

// Copy only the visible rectangle. The chroma planes start after the full
// padded luma allocation, even when the visible picture ends several rows early.
bool AppendFrame(Decoded* out, const uint8_t* src, size_t available, const OutputLayout& layout) {
    const size_t w = out->width, h = out->height;
    const size_t left = layout.crop.left, top = layout.crop.top;
    const size_t stride = layout.stride, sliceHeight = layout.sliceHeight;
    const size_t chromaBase = stride * sliceHeight;
    const bool planar = layout.colorFormat == kFormatYUV420Planar;
    const size_t chromaStride = planar ? (stride + 1) / 2 : stride;
    const size_t chromaPlaneSize = chromaStride * ((sliceHeight + 1) / 2);
    const size_t chromaOffset = (top / 2) * chromaStride + (planar ? left / 2 : left);
    const size_t end = chromaBase + (planar ? chromaPlaneSize : 0) + chromaOffset
                     + (h / 2 - 1) * chromaStride + (planar ? w / 2 : w);
    if (end > available) {
        out->error = "decoded output buffer is too small for its crop and plane strides";
        return false;
    }
    const size_t base = out->nv12.size();
    out->nv12.resize(base + w * h * 3 / 2);
    uint8_t* dst = out->nv12.data() + base;
    for (size_t row = 0; row < h; ++row)
        std::memcpy(dst + row * w, src + (top + row) * stride + left, w);

    uint8_t* dstUv = dst + w * h;
    const uint8_t* srcUv = src + chromaBase + chromaOffset;
    for (size_t row = 0; row < h / 2; ++row) {
        const uint8_t* line = srcUv + row * chromaStride;
        if (planar) {
            for (size_t col = 0; col < w / 2; ++col) {
                dstUv[row * w + col * 2] = line[col];
                dstUv[row * w + col * 2 + 1] = line[chromaPlaneSize + col];
            }
        } else {
            std::memcpy(dstUv + row * w, line, w);
        }
    }
    return true;
}

// ------------------------------------------------------------- session pool
//
// Creating and destroying a codec per chunk costs more than decoding several of
// them. Measured over a nine-object run at four slots: 42 ms of configure and
// 43 ms of teardown against 318 ms of decode, so a quarter of every slot-second
// went on building and demolishing a component that the next chunk immediately
// rebuilt with the same parameters. Teardown is the worse half because
// AMediaCodec_stop drains the component before it returns.
//
// A session is a codec that stays configured and started between chunks. It can
// only serve a stream it was configured for, so the pool is keyed on the format
// that matters to the component - mime and dimensions - plus the hints, since a
// codec started with an operating rate is not the same instance as one started
// without.
//
// What does not carry over is the stream itself: each chunk is its own file
// with its own parameter sets, so reuse means flush, re-arm with this file's
// csd, and decode. Everything the extractor does stays per chunk and is not
// recovered by any of this.
struct Session {
    AMediaCodec* codec = nullptr;
    // The checkout key. Requested rather than accepted hints: a component that
    // refuses the operating rate would otherwise never match the request that
    // created it, and the pool would miss on every chunk while looking healthy.
    std::string mime;
    int32_t width = 0;
    int32_t height = 0;
    int32_t requestedRate = 0;
    int32_t requestedPriority = -1;
    // What the component accepted, carried so a reused chunk reports the same
    // hints as the chunk that created the session.
    int32_t operatingRate = 0;
    int32_t priority = -1;
    std::string codecName;
    uint64_t lastUsed = 0;
};

std::mutex poolMutex;
std::vector<Session*> idleSessions;
int32_t liveSessionCount = 0;
int32_t maxSessions = kDefaultMaxSessions;
uint64_t useTick = 0;
int32_t poolHits = 0;
int32_t poolMisses = 0;
int32_t poolRetired = 0;

// Callers hold poolMutex.
void DestroySessionLocked(Session* session) {
    if (session->codec != nullptr) {
        AMediaCodec_stop(session->codec);
        AMediaCodec_delete(session->codec);
    }
    delete session;
    if (liveSessionCount > 0) liveSessionCount--;
    poolRetired++;
}

Session* CheckoutSession(const std::string& mime, int32_t width, int32_t height,
                         int32_t requestedRate, int32_t requestedPriority) {
    std::lock_guard<std::mutex> lock(poolMutex);
    for (size_t i = 0; i < idleSessions.size(); ++i) {
        Session* candidate = idleSessions[i];
        if (candidate->mime == mime && candidate->width == width
            && candidate->height == height
            && candidate->requestedRate == requestedRate
            && candidate->requestedPriority == requestedPriority) {
            idleSessions.erase(idleSessions.begin() + static_cast<ptrdiff_t>(i));
            poolHits++;
            return candidate;
        }
    }
    poolMisses++;
    return nullptr;
}

void RegisterSession(Session* session) {
    std::lock_guard<std::mutex> lock(poolMutex);
    session->lastUsed = ++useTick;
    liveSessionCount++;
}

void RetireSession(Session* session) {
    std::lock_guard<std::mutex> lock(poolMutex);
    DestroySessionLocked(session);
}

void CheckinSession(Session* session) {
    std::lock_guard<std::mutex> lock(poolMutex);
    if (maxSessions <= 0) {
        // Pooling switched off at runtime. Retiring here rather than refusing
        // checkouts keeps one code path for both settings, and makes the switch
        // an A/B that needs no rebuild.
        DestroySessionLocked(session);
        return;
    }
    session->lastUsed = ++useTick;
    idleSessions.push_back(session);
    // Sessions still checked out are not candidates, so a burst can hold more
    // than the cap for as long as it runs and settles back as chunks finish.
    while (liveSessionCount > maxSessions && !idleSessions.empty()) {
        const auto oldest = std::min_element(
            idleSessions.begin(), idleSessions.end(),
            [](const Session* a, const Session* b) { return a->lastUsed < b->lastUsed; });
        Session* victim = *oldest;
        idleSessions.erase(oldest);
        DestroySessionLocked(victim);
    }
}

int32_t LiveSessions() {
    std::lock_guard<std::mutex> lock(poolMutex);
    return liveSessionCount;
}

// The two attempts the tuned path has always made - with the burst hints, then
// clean - now producing a session rather than a bare codec.
Session* CreateSession(const std::string& mimeType, AMediaExtractor* extractor,
                       size_t trackIndex, AMediaFormat** format,
                       int32_t operatingRate, int32_t priority) {
    // With no hints to ask for, attempt 0 already *is* the clean attempt, so one
    // pass is enough and a second would just repeat it.
    const bool wantHints = operatingRate > 0 || priority >= 0;
    const int attempts = wantHints ? 2 : 1;
    for (int attempt = 0; attempt < attempts; ++attempt) {
        if (attempt == 0 && wantHints) {
            if (operatingRate > 0)
                AMediaFormat_setInt32(*format, kOperatingRateKey, operatingRate);
            if (priority >= 0)
                AMediaFormat_setInt32(*format, kPriorityKey, priority);
        }
        AMediaCodec* candidate = AMediaCodec_createDecoderByType(mimeType.c_str());
        if (candidate != nullptr
            && AMediaCodec_configure(candidate, *format, nullptr, nullptr, 0) == AMEDIA_OK
            && AMediaCodec_start(candidate) == AMEDIA_OK) {
            auto* session = new Session();
            session->codec = candidate;
            session->mime = mimeType;
            session->width = FormatInt(*format, AMEDIAFORMAT_KEY_WIDTH, 0);
            session->height = FormatInt(*format, AMEDIAFORMAT_KEY_HEIGHT, 0);
            session->requestedRate = operatingRate;
            session->requestedPriority = priority;
            // What the component actually accepted, so a log line can tell "the
            // hint did not help" from "the hint was refused".
            session->operatingRate = attempt == 0 ? operatingRate : 0;
            session->priority = attempt == 0 ? priority : -1;
            // Named after start: the component is only bound once the codec is
            // configured, so asking earlier reports the type rather than the
            // instance that was actually handed out.
            char* name = nullptr;
            if (AMediaCodec_getName(candidate, &name) == AMEDIA_OK && name != nullptr) {
                session->codecName = name;
                AMediaCodec_releaseName(candidate, name);
            }
            RegisterSession(session);
            return session;
        }
        if (candidate != nullptr) AMediaCodec_delete(candidate);
        // Nothing in the NDK removes a format key, so drop the whole format and
        // take a fresh one from the track for the clean attempt.
        if (attempt == 0) {
            AMediaFormat_delete(*format);
            *format = AMediaExtractor_getTrackFormat(extractor, trackIndex);
        }
    }
    return nullptr;
}

// After a flush the component has forgotten the parameter sets it was started
// with, and the next chunk is a different file carrying its own. MP4 keeps them
// out of band in hvcC, which the extractor surfaces as csd-N rather than in the
// sample data, so they have to be fed back explicitly before the first sample
// or the component decodes nothing at all.
bool SubmitCodecConfig(AMediaCodec* codec, AMediaFormat* format) {
    static const char* const keys[] = {"csd-0", "csd-1", "csd-2"};
    for (const char* key : keys) {
        void* data = nullptr;
        size_t size = 0;
        if (!AMediaFormat_getBuffer(format, key, &data, &size)
            || data == nullptr || size == 0) {
            continue;
        }
        const ssize_t index = AMediaCodec_dequeueInputBuffer(codec, kConfigTimeoutUs);
        if (index < 0) return false;
        size_t capacity = 0;
        uint8_t* buffer = AMediaCodec_getInputBuffer(codec, index, &capacity);
        if (buffer == nullptr || capacity < size) return false;
        std::memcpy(buffer, data, size);
        if (AMediaCodec_queueInputBuffer(codec, index, 0, size, 0,
                                         kBufferFlagCodecConfig) != AMEDIA_OK) {
            return false;
        }
    }
    return true;
}

}  // namespace

namespace {

// One chunk, on a pooled codec or a private one. `usePool` is the only
// difference between the two entry points below: everything the extractor does
// is per chunk either way, and only the codec's lifetime changes.
Decoded* DecodeChunk(const char* path, int32_t operatingRate, int32_t priority,
                     bool usePool) {
    auto* out = new Decoded();
    if (path == nullptr) {
        out->error = "null path";
        return out;
    }
    const auto tStart = Clock::now();
    // A descriptor rather than a URI: setDataSource wants a URI and is
    // inconsistent about bare paths, and the descriptor form is also what lets
    // the trailing `free` box be excluded by length.
    const int fd = open(path, O_RDONLY);
    if (fd < 0) {
        out->error = std::string("open failed (errno ") + std::to_string(errno) + ") for " + path;
        return out;
    }
    struct stat info {};
    if (fstat(fd, &info) != 0 || info.st_size <= 0) {
        out->error = std::string("cannot stat or empty file ") + path;
        close(fd);
        return out;
    }
    const int64_t length = PlayableLength(fd, info.st_size);

    AMediaExtractor* extractor = AMediaExtractor_new();
    if (AMediaExtractor_setDataSourceFd(extractor, fd, 0, length) != AMEDIA_OK) {
        out->error = std::string("extractor rejected ") + path + " ("
                   + std::to_string(length) + " of " + std::to_string(info.st_size) + " bytes)";
        AMediaExtractor_delete(extractor);
        close(fd);
        return out;
    }

    const auto tOpened = Clock::now();
    out->openUs = Micros(tStart, tOpened);

    // Only used to size the output buffer up front; the track format is deleted
    // before the decode loop runs.
    int64_t durationUs = 0;
    int32_t frameRate = 0;
    // Selected before any codec exists, because the pool is keyed on what this
    // track needs and cannot be consulted until that is known.
    AMediaFormat* format = nullptr;
    std::string mimeType;
    size_t trackIndex = 0;
    const size_t tracks = AMediaExtractor_getTrackCount(extractor);
    for (size_t i = 0; i < tracks; ++i) {
        AMediaFormat* candidate = AMediaExtractor_getTrackFormat(extractor, i);
        const char* mime = nullptr;
        if (!AMediaFormat_getString(candidate, AMEDIAFORMAT_KEY_MIME, &mime)
            || mime == nullptr || std::strncmp(mime, "video/", 6) != 0) {
            AMediaFormat_delete(candidate);
            continue;
        }
        // Copied because the pointer is owned by `candidate`, which the clean
        // retry inside CreateSession deletes.
        mimeType = mime;
        AMediaExtractor_selectTrack(extractor, i);
        format = candidate;
        trackIndex = i;
        break;
    }
    if (format == nullptr) {
        out->error = "no video track";
        AMediaExtractor_delete(extractor);
        close(fd);
        return out;
    }

    out->width = FormatInt(format, AMEDIAFORMAT_KEY_WIDTH, 0);
    out->height = FormatInt(format, AMEDIAFORMAT_KEY_HEIGHT, 0);
    if (!AMediaFormat_getInt64(format, AMEDIAFORMAT_KEY_DURATION, &durationUs)) {
        durationUs = 0;
    }
    frameRate = FormatInt(format, AMEDIAFORMAT_KEY_FRAME_RATE, 0);

    // Chroma is half resolution in both axes, so odd dimensions have no valid
    // NV12 representation. Reject rather than read past the plane - and before
    // a codec is acquired, so a bad file cannot burn a session.
    if (out->width <= 0 || out->height <= 0 || (out->width & 1) || (out->height & 1)) {
        out->error = "video dimensions are not even";
        AMediaFormat_delete(format);
        AMediaExtractor_delete(extractor);
        close(fd);
        return out;
    }

    const Crop trackCrop = ReadCrop(format, {0, 0, out->width - 1, out->height - 1});
    Session* session = usePool
        ? CheckoutSession(mimeType, out->width, out->height, operatingRate, priority)
        : nullptr;
    if (session != nullptr) {
        // Back to the flushed sub-state, then re-armed with this file's
        // parameter sets. In synchronous mode the component resumes on the next
        // dequeue, so no second start is owed. A component that disagrees fails
        // here or decodes nothing, and both land on a fresh session.
        if (AMediaCodec_flush(session->codec) != AMEDIA_OK
            || !SubmitCodecConfig(session->codec, format)) {
            RetireSession(session);
            session = nullptr;
        } else {
            out->sessionReused = 1;
        }
    }
    if (session == nullptr) {
        // Two attempts: with the burst hints, then clean. A component that
        // refuses an unknown key would otherwise leave the object with no
        // decoder at all, and a slow chunk is a far better outcome than a
        // missing one.
        session = CreateSession(mimeType, extractor, trackIndex, &format,
                                operatingRate, priority);
    }
    if (session == nullptr) {
        out->error = "cannot start a decoder for " + mimeType;
        AMediaFormat_delete(format);
        AMediaExtractor_delete(extractor);
        close(fd);
        return out;
    }
    AMediaCodec* codec = session->codec;
    out->operatingRate = session->operatingRate;
    out->priority = session->priority;
    out->codecName = session->codecName;

    // Size the output buffer once instead of growing it a frame at a time.
    // AppendFrame resized per frame, so a 41.5 MB chunk was reallocated and
    // wholesale copied several times on the way up - which is why the measured
    // readback cost for one resolution ranged from 12 to 94 ms. The estimate only
    // has to be close: vector growth still covers a short guess correctly.
    if (durationUs > 0 && frameRate > 0) {
        const int64_t estimate = durationUs * frameRate / 1000000 + 4;
        const size_t frameBytes = static_cast<size_t>(out->width) * out->height * 3 / 2;
        if (estimate > 0 && estimate < 1000) {
            out->nv12.reserve(static_cast<size_t>(estimate) * frameBytes);
        }
    }

    AMediaFormat_delete(format);
    format = nullptr;

    const auto tConfigured = Clock::now();
    out->configureUs = Micros(tOpened, tConfigured);

    // A flushed pooled codec can skip the format-change event. Read the first
    // picture's own format on every chunk, and refresh after later changes.
    OutputLayout layout{};
    bool needLayout = true;
    bool inputDone = false;
    bool outputDone = false;
    int64_t copyUs = 0;
    int64_t inputUs = 0;
    int64_t waitUs = 0;

    const auto tLoop = tConfigured;
    while (!outputDone && out->error.empty()) {
        out->iterations++;
        // Queue every input buffer the codec will give up before looking at
        // output. Feeding one sample per output attempt kept the pipeline
        // shallow and made the loop wait on hardware it had not fed yet.
        bool progressed = false;
        const auto tInput = Clock::now();
        while (!inputDone) {
            const ssize_t index = AMediaCodec_dequeueInputBuffer(codec, kPollUs);
            if (index < 0) break;
            progressed = true;
            size_t capacity = 0;
            uint8_t* buffer = AMediaCodec_getInputBuffer(codec, index, &capacity);
            const ssize_t read = buffer == nullptr
                ? -1 : AMediaExtractor_readSampleData(extractor, buffer, capacity);
            if (read <= 0) {
                AMediaCodec_queueInputBuffer(codec, index, 0, 0, 0,
                                             AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM);
                inputDone = true;
            } else {
                AMediaCodec_queueInputBuffer(codec, index, 0, read,
                                             AMediaExtractor_getSampleTime(extractor), 0);
                AMediaExtractor_advance(extractor);
                out->samples++;
                const int32_t depth = out->samples - out->frames;
                if (depth > out->maxDepth) out->maxDepth = depth;
            }
        }
        inputUs += Micros(tInput, Clock::now());

        AMediaCodecBufferInfo info;
        // Poll while the input side is still moving - releasing an output buffer
        // frees an input slot, so the two keep each other fed and the loop only
        // blocks once both are genuinely idle.
        if (!progressed) out->idleWaits++;
        const auto tWait = Clock::now();
        const ssize_t index = AMediaCodec_dequeueOutputBuffer(
            codec, &info, progressed ? kPollUs : kIdleUs);
        waitUs += Micros(tWait, Clock::now());
        if (index >= 0) {
            size_t capacity = 0;
            const uint8_t* buffer = AMediaCodec_getOutputBuffer(codec, index, &capacity);
            if (buffer != nullptr && info.size > 0) {
                // Separated from the codec wait because it is a pure memcpy of
                // the whole picture, once per frame: at 960 square that is
                // 41.5 MB per chunk that no decoder optimisation would remove.
                const auto tCopy = Clock::now();
                if (needLayout) {
                    AMediaFormat* picture = AMediaCodec_getBufferFormat(codec, index);
                    if (!picture) picture = AMediaCodec_getOutputFormat(codec);
                    if (picture) {
                        AdoptLayout(out, picture, trackCrop, &layout);
                        AMediaFormat_delete(picture);
                    } else {
                        out->error = "decoder did not provide an output format";
                    }
                    needLayout = false;
                }
                if (info.offset < 0 || static_cast<size_t>(info.offset) > capacity) {
                    out->error = "invalid decoder output offset";
                } else if (out->error.empty()
                           && AppendFrame(out, buffer + info.offset, capacity - info.offset, layout)) {
                    if (out->frames == 0) out->firstFrameUs = Micros(tLoop, tCopy);
                    out->frames++;
                }
                copyUs += Micros(tCopy, Clock::now());
            }
            AMediaCodec_releaseOutputBuffer(codec, index, false);
            if (info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) outputDone = true;
        } else if (index == AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED) {
            needLayout = true;
        }
        // INFO_TRY_AGAIN_LATER and INFO_OUTPUT_BUFFERS_CHANGED simply loop.
    }

    const auto tDecoded = Clock::now();
    // The loop minus the readback, so the five phases sum to the whole call.
    out->copyUs = static_cast<int32_t>(copyUs);
    out->decodeUs = Micros(tConfigured, tDecoded) - out->copyUs;
    out->inputUs = static_cast<int32_t>(inputUs);
    out->waitUs = static_cast<int32_t>(waitUs);

    // A session that produced a clean chunk goes back on the shelf; one that
    // failed is destroyed, because whatever left it unable to decode is not
    // something the next chunk should inherit. Pooling off means every session
    // is retired here, which is the pre-pool behaviour exactly.
    if (usePool && out->error.empty() && out->frames > 0) {
        CheckinSession(session);
    } else {
        RetireSession(session);
    }
    AMediaExtractor_delete(extractor);
    close(fd);
    out->teardownUs = Micros(tDecoded, Clock::now());
    out->liveSessions = LiveSessions();
    if (out->frames == 0 && out->error.empty()) out->error = "decoder produced no frames";
    return out;
}

}  // namespace

extern "C" {

// The original entry point, unchanged in behaviour: a private codec built and
// destroyed for this chunk alone. Kept so the capacity sweep can measure the
// hardware without the pool in front of it, and so a bad pool is one call away
// from being bypassed.
__attribute__((visibility("default")))
void* vs4d_video_decode_tuned(const char* path, int32_t operatingRate, int32_t priority) {
    return DecodeChunk(path, operatingRate, priority, false);
}

// The same decode over a codec that outlives the chunk.
__attribute__((visibility("default")))
void* vs4d_video_decode_pooled(const char* path, int32_t operatingRate, int32_t priority) {
    Decoded* out = DecodeChunk(path, operatingRate, priority, true);
    // Reuse is the one failure mode pooling introduces: a component can accept
    // the flush and the parameter sets and still decline the stream. The
    // session is already retired by the time we get here, so a clean retry
    // costs one slow chunk instead of a missing one - the same trade the hint
    // retry has always made.
    if (out->frames == 0 && out->sessionReused) {
        delete out;
        out = DecodeChunk(path, operatingRate, priority, false);
        out->sessionRetried = 1;
    }
    return out;
}

// Cap on codecs kept alive between chunks. Zero switches pooling off without a
// rebuild, which is what makes this an A/B rather than a one-way door.
__attribute__((visibility("default")))
void vs4d_video_pool_configure(int32_t sessions) {
    std::lock_guard<std::mutex> lock(poolMutex);
    maxSessions = sessions < 0 ? 0 : sessions;
    while (liveSessionCount > maxSessions && !idleSessions.empty()) {
        const auto oldest = std::min_element(
            idleSessions.begin(), idleSessions.end(),
            [](const Session* a, const Session* b) { return a->lastUsed < b->lastUsed; });
        Session* victim = *oldest;
        idleSessions.erase(oldest);
        DestroySessionLocked(victim);
    }
}

// Drops every idle session. For teardown and for memory pressure: idle codecs
// hold their buffer pools, and at 1440 square that is tens of megabytes each
// sitting on the transient budget the staging path is already fighting for.
__attribute__((visibility("default")))
void vs4d_video_pool_drain() {
    std::lock_guard<std::mutex> lock(poolMutex);
    while (!idleSessions.empty()) {
        Session* victim = idleSessions.back();
        idleSessions.pop_back();
        DestroySessionLocked(victim);
    }
}

// Whether the pool is doing anything. A pool that misses every checkout is
// indistinguishable from a working one in the phase timings alone - both just
// look like the old code - so hits, misses and retries are reported rather than
// inferred.
__attribute__((visibility("default")))
void vs4d_video_pool_stats(int32_t* live, int32_t* idle, int32_t* hits,
                           int32_t* misses, int32_t* retired) {
    std::lock_guard<std::mutex> lock(poolMutex);
    if (live) *live = liveSessionCount;
    if (idle) *idle = static_cast<int32_t>(idleSessions.size());
    if (hits) *hits = poolHits;
    if (misses) *misses = poolMisses;
    if (retired) *retired = poolRetired;
}

// Per chunk: whether it ran on a recycled codec, whether it had to be decoded
// twice, and how many codecs were alive when it finished.
__attribute__((visibility("default")))
void vs4d_video_session_info(void* handle, int32_t* reused, int32_t* retried,
                             int32_t* liveSessions) {
    auto* out = static_cast<Decoded*>(handle);
    if (reused) *reused = out ? out->sessionReused : 0;
    if (retried) *retried = out ? out->sessionRetried : 0;
    if (liveSessions) *liveSessions = out ? out->liveSessions : 0;
}

// Which component ran, and where the chunk's wall time went. Both are read
// before the handle is released and are logged into the existing per-chunk
// layout line, so this adds no new log traffic.
__attribute__((visibility("default")))
const char* vs4d_video_codec(void* handle) {
    auto* out = static_cast<Decoded*>(handle);
    return out && !out->codecName.empty() ? out->codecName.c_str() : nullptr;
}

__attribute__((visibility("default")))
void vs4d_video_profile(void* handle, int32_t* openUs, int32_t* configureUs,
                        int32_t* decodeUs, int32_t* copyUs, int32_t* teardownUs) {
    auto* out = static_cast<Decoded*>(handle);
    if (openUs) *openUs = out ? out->openUs : 0;
    if (configureUs) *configureUs = out ? out->configureUs : 0;
    if (decodeUs) *decodeUs = out ? out->decodeUs : 0;
    if (copyUs) *copyUs = out ? out->copyUs : 0;
    if (teardownUs) *teardownUs = out ? out->teardownUs : 0;
}

// Burst hints at their built-in defaults, for any caller that does not want to
// choose. The tuned entry point is the one the Quest client uses, so that a
// library built before the hints existed fails as a missing entry point rather
// than silently decoding at the stream's declared frame rate.
__attribute__((visibility("default")))
void* vs4d_video_decode(const char* path) {
    return vs4d_video_decode_tuned(path, kBurstOperatingRate, kBestEffortPriority);
}

// Inside the decode loop, for telling a paced component from a starved one.
// Deliberately a new export rather than more parameters on vs4d_video_profile:
// the .so is gitignored and built separately from the C# that calls it, so a
// stale library has to fail as a missing entry point rather than as a
// mismatched stack frame.
__attribute__((visibility("default")))
void vs4d_video_loop(void* handle, int32_t* iterations, int32_t* idleWaits,
                     int32_t* samples, int32_t* maxDepth, int32_t* inputUs,
                     int32_t* waitUs, int32_t* firstFrameUs, int32_t* operatingRate,
                     int32_t* priority) {
    auto* out = static_cast<Decoded*>(handle);
    if (iterations) *iterations = out ? out->iterations : 0;
    if (idleWaits) *idleWaits = out ? out->idleWaits : 0;
    if (samples) *samples = out ? out->samples : 0;
    if (maxDepth) *maxDepth = out ? out->maxDepth : 0;
    if (inputUs) *inputUs = out ? out->inputUs : 0;
    if (waitUs) *waitUs = out ? out->waitUs : 0;
    if (firstFrameUs) *firstFrameUs = out ? out->firstFrameUs : 0;
    if (operatingRate) *operatingRate = out ? out->operatingRate : 0;
    if (priority) *priority = out ? out->priority : -1;
}

__attribute__((visibility("default")))
void vs4d_video_info(void* handle, int32_t* width, int32_t* height, int32_t* frames,
                     int32_t* byteCount) {
    auto* out = static_cast<Decoded*>(handle);
    if (width) *width = out ? out->width : 0;
    if (height) *height = out ? out->height : 0;
    if (frames) *frames = out ? out->frames : 0;
    if (byteCount) *byteCount = out ? static_cast<int32_t>(out->nv12.size()) : 0;
}

// Mean luma and mean chroma of the first frame. An all-green picture is what
// zeroed planes look like after the BT.709 conversion, so these two numbers
// separate "decoded nothing" from "decoded with the wrong layout".
__attribute__((visibility("default")))
void vs4d_video_layout(void* handle, int32_t* colorFormat, int32_t* stride,
                       int32_t* sliceHeight, int32_t* meanLuma, int32_t* meanChroma) {
    auto* out = static_cast<Decoded*>(handle);
    if (colorFormat) *colorFormat = out ? out->colorFormat : 0;
    if (stride) *stride = out ? out->stride : 0;
    if (sliceHeight) *sliceHeight = out ? out->sliceHeight : 0;
    int32_t luma = -1;
    int32_t chroma = -1;
    if (out != nullptr && out->frames > 0) {
        const size_t lumaBytes = static_cast<size_t>(out->width) * out->height;
        if (out->nv12.size() >= lumaBytes * 3 / 2) {
            uint64_t sum = 0;
            for (size_t i = 0; i < lumaBytes; ++i) sum += out->nv12[i];
            luma = static_cast<int32_t>(sum / lumaBytes);
            uint64_t chromaSum = 0;
            for (size_t i = 0; i < lumaBytes / 2; ++i) chromaSum += out->nv12[lumaBytes + i];
            chroma = static_cast<int32_t>(chromaSum / (lumaBytes / 2));
        }
    }
    if (meanLuma) *meanLuma = luma;
    if (meanChroma) *meanChroma = chroma;
}

__attribute__((visibility("default")))
const char* vs4d_video_error(void* handle) {
    auto* out = static_cast<Decoded*>(handle);
    return out && !out->error.empty() ? out->error.c_str() : nullptr;
}

__attribute__((visibility("default")))
int32_t vs4d_video_copy(void* handle, uint8_t* destination, int32_t capacity) {
    auto* out = static_cast<Decoded*>(handle);
    if (out == nullptr || destination == nullptr) return 0;
    const int32_t size = static_cast<int32_t>(out->nv12.size());
    if (size > capacity) return 0;
    std::memcpy(destination, out->nv12.data(), out->nv12.size());
    return size;
}

__attribute__((visibility("default")))
void vs4d_video_release(void* handle) {
    delete static_cast<Decoded*>(handle);
}

}  // extern "C"
