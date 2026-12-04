// LDS1 depth and coverage use independent, full-resolution 10-bit planes.
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <libavcodec/avcodec.h>
#include <libavutil/intreadwrite.h>
#include <libavutil/mem.h>

typedef struct {
    uint8_t *out;
    const uint8_t *ranges;
    int w, h, views, frames, index, cols, rows;
} DepthOutput;

static int receive_depth(AVCodecContext *ctx, AVFrame *f, DepthOutput *d) {
    int err;
    while ((err = avcodec_receive_frame(ctx, f)) >= 0) {
        if (d->index >= d->frames || f->format != AV_PIX_FMT_YUV444P10LE ||
            f->width != d->w || f->height != d->h) return -1;
        uint8_t *out = d->out + (size_t)d->index++ * d->w * d->h * 2;
        const int tw = d->w / d->cols, th = d->h / d->rows;
        for (int v = 0; v < d->views; ++v) {
            const int lo = AV_RL16(d->ranges + 4*v), hi = AV_RL16(d->ranges + 4*v + 2);
            if (!hi) continue;
            const int left = (v % d->cols) * tw, top = (v / d->cols) * th;
            for (int y = top; y < top + th; ++y) {
                const uint8_t *luma = f->data[0] + y * f->linesize[0];
                const uint8_t *mask = f->data[1] + y * f->linesize[1];
                for (int x = left; x < left + tw; ++x) {
                    if (AV_RL16(mask + 2*x) < 512) continue;
                    int code = av_clip(AV_RL16(luma + 2*x) - 128, 0, 768);
                    int mm = lrintf(((float)code / 768) * (hi - lo) + lo);
                    AV_WL16(out + 2*((size_t)y * d->w + x), mm);
                }
            }
        }
        av_frame_unref(f);
    }
    return err == AVERROR(EAGAIN) || err == AVERROR_EOF ? 0 : -1;
}

static int submit(AVCodecContext *ctx, AVFrame *f, DepthOutput *d, AVPacket *pkt) {
    return avcodec_send_packet(ctx, pkt) >= 0 && receive_depth(ctx, f, d) == 0;
}

__attribute__((visibility("default")))
int vs4d_livo_decode_depth(const uint8_t *data, int bytes, int width, int height,
                           int views, int frames, uint8_t *output, int output_bytes) {
    if (!data || !output || views < 1 || views > 256 || frames < 1 || frames > 65535 ||
        width < 1 || height < 1 || width > 8192 || height > 8192 ||
        bytes <= 12 + 4 * views || memcmp(data, "LDS1", 4) ||
        width != AV_RL16(data+4) || height != AV_RL16(data+6) ||
        views != AV_RL16(data+8) || frames != AV_RL16(data+10) ||
        (int64_t)width * height * frames * 2 != output_bytes) return 0;
    int cols = (int)ceil(sqrt((double)views)), rows = (views+cols-1)/cols;
    if (width % cols || height % rows) return 0;
    for (int i=0; i<views; ++i) {
        int lo=AV_RL16(data+12+4*i), hi=AV_RL16(data+14+4*i);
        if (lo > hi || (!lo && hi)) return 0;
    }
    DepthOutput d = {output, data+12, width, height, views, frames, 0, cols, rows};
    const int size = bytes - 12 - 4*views;
    uint8_t *stream = av_mallocz((size_t)size + AV_INPUT_BUFFER_PADDING_SIZE);
    const AVCodec *codec = avcodec_find_decoder(AV_CODEC_ID_HEVC);
    AVCodecParserContext *parser = av_parser_init(AV_CODEC_ID_HEVC);
    AVCodecContext *ctx = avcodec_alloc_context3(codec);
    AVFrame *frame = av_frame_alloc();
    AVPacket *pkt = av_packet_alloc();
    int success = 0;
    if (!stream || !parser || !ctx || !frame || !pkt || !codec) goto done;
    memcpy(stream, data + 12 + 4*views, size);
    memset(output, 0, output_bytes);
    ctx->thread_count = 1;
    // Coded pictures may include right/bottom CTU padding.
    ctx->max_pixels = (int64_t)((width+63)&~63) * ((height+63)&~63);
    if (avcodec_open2(ctx, codec, NULL) < 0) goto done;
    for (int offset=0; offset<size;) {
        int used = av_parser_parse2(parser, ctx, &pkt->data, &pkt->size, stream+offset,
                                    size-offset, AV_NOPTS_VALUE, AV_NOPTS_VALUE, offset);
        if (used < 0 || (!used && !pkt->size)) goto done;
        if (pkt->size && !submit(ctx, frame, &d, pkt)) goto done;
        offset += used;
    }
    if (av_parser_parse2(parser, ctx, &pkt->data, &pkt->size, NULL, 0,
                         AV_NOPTS_VALUE, AV_NOPTS_VALUE, size) < 0) goto done;
    if (pkt->size && !submit(ctx, frame, &d, pkt)) goto done;
    success = submit(ctx, frame, &d, NULL) && d.index == frames;
done:
    av_packet_free(&pkt);
    av_frame_free(&frame);
    avcodec_free_context(&ctx);
    if (parser) av_parser_close(parser);
    av_free(stream);
    return success;
}
