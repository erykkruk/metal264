// SPDX-License-Identifier: MIT
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../include/metal264.h"
#include "cavlc.h"
#include "deblock.h"
#include "intra.h"
#include "h264_kernels.h"
#include "hevc.h"
#include "hevc_common.h"
#include "hevc_intra.h"
#include "hevc_kernels.h"
#include "vp8.h"
#include "vp8_common.h"
#include "vp8_kernels.h"
#include <mutex>
#include <fcntl.h>
#include <limits.h>
#include <sys/file.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
namespace {
const int MIN_QP = 18, MAX_QP = 51, FIRST_QP = 28, KEYFRAME_QP_BONUS = 8, MAX_QP_STEP = 4, REGULAR_KEYFRAMES_S = 4, MAX_TRIES = 4, MAX_TURN_WAIT_MS = 5000;
const double MAX_FRAME_BUDGETS = 6, MAX_KEYFRAME_BUDGETS = 10, MAX_REGULAR_KEYFRAME_BUDGETS = 20, KEYFRAME_MARGIN = 0.9; // a larger frame than this many average ones stalls a viewer on a constant-rate link
const int VP8_MAP_FRAMES = 15; // how often VP8 sends which macroblock has which quantizer
const float DEFAULT_AQ = 0.3f, DEFAULT_STILL = 1.0f;
const int CHROMA_QP[52] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,29,30,31,32,32,33,34,34,35,35,36,36,37,37,37,38,38,38,39,39,39,39};
double qstep(double qp) { return std::pow(2.0, (qp - 4) / 6); }
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Keeps the average near the target and pays an overshoot back over about a second. Keyframes have their own
// history: they follow the quality of the frames around them, and when they come regularly every frame saves for them.
struct RateControl {
    double per_frame = 0, debt = 0, p_bits_x_step = 0, key_bits_x_step = 0, key_extra = 0, fps = 30; int last = FIRST_QP, since_key = 0; bool first = true;
    // A stream with a keyframe every second or so is made for players that buffer, so those may be larger.
    double keyframe_limit() const { return per_frame * (!first && since_key <= REGULAR_KEYFRAMES_S * fps ? MAX_REGULAR_KEYFRAME_BUDGETS : MAX_KEYFRAME_BUDGETS); }
    int pick(bool idr) {
        if (idr) {
            if (first) return last;
            double limit = keyframe_limit() * KEYFRAME_MARGIN; int fits = int(std::ceil(4 + 6 * std::log2(std::max(0.7, key_bits_x_step / limit))));
            return std::clamp(std::max(last - KEYFRAME_QP_BONUS, fits), MIN_QP, MAX_QP);
        }
        if (!p_bits_x_step) return last;
        double want = std::max(per_frame * 0.15, per_frame - key_extra - debt / fps);
        return std::clamp(std::clamp(int(std::lround(4 + 6 * std::log2(std::max(0.7, p_bits_x_step / want)))), last - MAX_QP_STEP, last + MAX_QP_STEP), MIN_QP, MAX_QP);
    }
    void done(bool idr, int qp, double bits) {
        double c = bits * qstep(qp);
        if (idr) {
            // What a keyframe takes beyond an ordinary frame, spread over the distance between the last two.
            key_extra = !first && since_key <= REGULAR_KEYFRAMES_S * fps ? std::max(0.0, bits - per_frame) / std::max(1, since_key) : 0;
            debt += key_extra ? 0 : bits - per_frame; key_bits_x_step = c; since_key = 0; first = false;
        } else {
            debt += bits - (per_frame - key_extra); p_bits_x_step = p_bits_x_step ? p_bits_x_step * 0.7 + c * 0.3 : c; last = qp;
            if (since_key > REGULAR_KEYFRAMES_S * fps) key_extra = 0;
        }
        since_key++; debt = std::max(-per_frame * fps * 0.25, debt);
    }
};

// macOS keeps compiled kernels, but a process that asks while another one does is turned away and compiles them again,
// for up to a second. So processes take turns; with the kernels in the cache a turn takes 2 ms.
struct Turn {
    int file = -1;
    Turn() {
        char dir[PATH_MAX]; if (!confstr(_CS_DARWIN_USER_TEMP_DIR, dir, sizeof dir)) return;
        file = open((std::string(dir) + "metal264.lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600); if (file < 0) return;
        for (int waited = 0; flock(file, LOCK_EX | LOCK_NB) && waited < MAX_TURN_WAIT_MS; waited++) usleep(1000); // never for ever: without the turn it is only slower
    }
    ~Turn() { if (file >= 0) close(file); }
};
// The device and the compiled kernels of one codec, shared by every encoder in the process.
struct Context {
    id<MTLDevice> dev = nil; id<MTLComputePipelineState> classify, args, inter, choose_intra, prepare_intra, filter_vertical, filter_horizontal, stage_nv12, stage_bgra; std::string error;
    explicit Context(m264_codec codec) {
        dev = MTLCreateSystemDefaultDevice(); if (!dev) { error = "no Metal device"; return; }
        NSError *err = nil; id<MTLLibrary> lib = [dev newLibraryWithSource:codec == M264_HEVC ? @(HEVC_KERNELS) : codec == M264_VP8 ? @(VP8_KERNELS) : @(H264_KERNELS) options:[MTLCompileOptions new] error:&err]; if (!lib) { error = err.localizedDescription.UTF8String; return; }
        auto pipe = [&](NSString *name) {
            NSError *e = nil; id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&e];
            if (!p) error = e.localizedDescription.UTF8String; return p; };
        classify = pipe(@"classify"); args = pipe(@"indirect_args"); inter = pipe(@"encode_inter"); choose_intra = pipe(@"choose_intra"); prepare_intra = pipe(@"prepare_intra"); stage_nv12 = pipe(@"stage_nv12"); stage_bgra = pipe(@"stage_bgra");
        if (codec == M264_HEVC) { filter_vertical = pipe(@"filter_vertical"); filter_horizontal = pipe(@"filter_horizontal"); }
    }
};
const Context &context(m264_codec codec) {
    if (codec == M264_HEVC) { static const Context c(M264_HEVC); return c; }
    if (codec == M264_VP8) { static const Context c(M264_VP8); return c; }
    static const Context c(M264_H264); return c;
}
}
struct m264_encoder {
    m264_config cfg; int mbw, mbh, w, h, cur = 0, frame_num = 0, idr_id = 0; int64_t frames = 0; int since_key = 0; // frames since the last keyframe, that one included
    id<MTLCommandQueue> queue; id<MTLBuffer> source[2], rec[2], mbs[2], coefs, count, list, indirect, choice; std::unique_ptr<Cavlc> cavlc; std::unique_ptr<Hevc> hevc; std::vector<HevcIntra> intra; std::unique_ptr<Vp8> vp8; std::vector<Vp8Intra> vp8_intra; RateControl rc; int map_age = 0; bool update_map = false;
    id<MTLCommandBuffer> pending = nil, filtering = nil; bool idr = false; int qp = 0;
};
void m264_default_config(m264_config *c) { *c = {M264_H264, 1920, 1080, 30, 4500, 0, 1, 0, DEFAULT_AQ, DEFAULT_STILL, 0}; }
static m264_encoder *create(const m264_config *cfg, char *error, size_t error_size) {
    auto fail = [&](const char *why) -> m264_encoder * { if (error && error_size) snprintf(error, error_size, "%s", why); return nullptr; };
    if (cfg->width < 32 || cfg->height < 32 || cfg->width > 4096 || cfg->height > 2304 || (cfg->width | cfg->height) & 1) return fail("unsupported size");
    if (cfg->codec != M264_H264 && cfg->codec != M264_HEVC && cfg->codec != M264_VP8) return fail("unsupported codec");
    if (cfg->codec == M264_HEVC && !Hevc::fits(cfg->width, cfg->height)) return fail("HEVC stops at 2,228,224 luma samples, such as 1920x1088");
    if (cfg->fps < 1 || cfg->fps > 240 || (cfg->fixed_qp ? cfg->fixed_qp < MIN_QP || cfg->fixed_qp > MAX_QP : cfg->bitrate_kbps < 50)) return fail("unsupported rate");
    if (!(cfg->aq_strength >= 0 && cfg->aq_strength <= 3)) return fail("unsupported aq_strength");
    if (!(cfg->still_strength >= 0 && cfg->still_strength <= 3)) return fail("unsupported still_strength");
    @autoreleasepool {
        const Context &g = context(cfg->codec); if (!g.error.empty()) return fail(g.error.c_str());
        auto e = std::make_unique<m264_encoder>(); e->cfg = *cfg; e->mbw = (cfg->width + 15) / 16; e->mbh = (cfg->height + 15) / 16; e->w = e->mbw * 16; e->h = e->mbh * 16;
        size_t luma = size_t(e->w) * size_t(e->h), pic = luma * 3 / 2, n = size_t(e->mbw * e->mbh); bool ok = true; e->queue = [g.dev newCommandQueue];
        auto buf = [&](size_t size, MTLResourceOptions mode) { id<MTLBuffer> b = [g.dev newBufferWithLength:size + 16 options:mode] /* vector loads may look past the end */; ok = ok && b; return b; };
        for (auto &s : e->source) s = buf(pic, MTLResourceStorageModeShared); e->coefs = buf(n * COEF_PER_MB * 2, MTLResourceStorageModeShared); e->count = buf(4, MTLResourceStorageModeShared);
        e->list = buf(n * 4, MTLResourceStorageModePrivate); e->indirect = buf(24, MTLResourceStorageModePrivate); e->choice = buf(n * 4 * (cfg->codec == M264_HEVC ? CHOICES_PER_CTB : cfg->codec == M264_VP8 ? VP8_CHOICES : 16), MTLResourceStorageModeShared);
        for (int i = 0; i < 2; i++) { e->rec[i] = buf(pic, MTLResourceStorageModeShared); e->mbs[i] = buf(n * sizeof(Macroblock), MTLResourceStorageModeShared); }
        if (!ok || !e->queue) return fail("out of memory");
        if (cfg->codec == M264_HEVC) { e->hevc = std::make_unique<Hevc>(Hevc::Stream{cfg->width, cfg->height, cfg->fps, e->mbw, e->mbh, cfg->deblock != 0}); e->intra.resize(n); }
        else if (cfg->codec == M264_VP8) { e->vp8 = std::make_unique<Vp8>(Vp8::Stream{cfg->width, cfg->height, e->mbw, e->mbh, cfg->deblock != 0}); e->vp8_intra.resize(n); }
        else e->cavlc = std::make_unique<Cavlc>(Cavlc::Stream{cfg->width, cfg->height, cfg->fps, e->mbw, e->mbh, cfg->high_profile != 0});
        m264_set_bitrate(e.get(), cfg->bitrate_kbps); return e.release();
    }
}
void m264_destroy(m264_encoder *e) { if (e && e->pending) [e->pending waitUntilCompleted]; delete e; }
void m264_set_bitrate(m264_encoder *e, int kbps) { e->rc.fps = e->cfg.fps; e->rc.per_frame = kbps * 1000.0 / e->cfg.fps; }
void m264_copy_reconstruction(const m264_encoder *e, uint8_t *out) {
    [e->filtering waitUntilCompleted];
    const uint8_t *r = (const uint8_t *)e->rec[e->cur].contents; size_t w = size_t(e->cfg.width);
    for (int y = 0; y < e->cfg.height; y++, out += w) memcpy(out, r + y * e->w, w);
    for (int y = 0; y < e->cfg.height / 2; y++, out += w) memcpy(out, r + (e->h + y) * e->w, w);
}
static void stage_plane(uint8_t *dst, int w, int h, const uint8_t *src, size_t stride, int sw, int sh, int px) {
    for (int y = 0; y < h; y++) {
        const uint8_t *s = src + size_t(std::min(y, sh - 1)) * stride; uint8_t *d = dst + y * w; memcpy(d, s, size_t(sw));
        for (int x = sw; x < w; x++) d[x] = d[x - px];
    }
}
static FrameParams frame_params(const m264_encoder *e) { return {e->w, e->h, e->mbw, e->mbh, e->cfg.width, e->cfg.height, e->qp, 0, 0, e->cfg.aq_strength, e->cfg.still_strength, e->update_map}; }
// One serial encoder: every dispatch sees the results of the one before.
static void encode_picture(m264_encoder *e, id<MTLComputeCommandEncoder> c) {
    const Context &g = context(e->cfg.codec); int ref = e->cur, cur = e->cur ^ 1; FrameParams p = frame_params(e); *(uint32_t *)e->count.contents = 0;
    id<MTLBuffer> bind[] = {e->source[cur], e->rec[ref], e->rec[cur], nil, e->count, e->list, nil, e->mbs[ref], nil, e->indirect, e->choice, e->source[ref]};
    for (int i = 0; i < 12; i++) if (bind[i]) [c setBuffer:bind[i] offset:0 atIndex:NSUInteger(i + 1)];
    [c setBytes:&p length:sizeof p atIndex:0]; MTLSize group = MTLSizeMake(32, 1, 1), one = MTLSizeMake(1, 1, 1);
    if (e->idr) {
        if (e->hevc) for (NSUInteger i = 0; i < 2; i++) [c setThreadgroupMemoryLength:16 * 17 * 2 atIndex:i]; // the neighbours of sixteen 4x4 blocks are the most
        [c setComputePipelineState:g.choose_intra]; if (e->cavlc) [c dispatchThreads:MTLSizeMake(NSUInteger(e->mbw) * 4, NSUInteger(e->mbh) * 4, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)]; else [c dispatchThreadgroups:MTLSizeMake(NSUInteger(e->mbw), NSUInteger(e->mbh), 1) threadsPerThreadgroup:group];
    }
    // On M1 with shader validation, binding the macroblocks and coefficients before earlier
    // dispatches can lose their writes. Bind each output at the first pass that uses it.
    [c setComputePipelineState:e->idr ? g.prepare_intra : g.classify]; [c setBuffer:e->mbs[cur] offset:0 atIndex:4];
    [c dispatchThreads:MTLSizeMake(NSUInteger(e->mbw), NSUInteger(e->mbh), 1) threadsPerThreadgroup:MTLSizeMake(8, 4, 1)];
    if (e->idr) return;
    [c setComputePipelineState:g.args]; [c dispatchThreads:one threadsPerThreadgroup:one];
    if (e->cavlc) for (NSUInteger i = 0; i < 3; i++) [c setThreadgroupMemoryLength:(const NSUInteger[]){20 * 19 * 4 * 4, 20 * 24 * 4, 384}[i] atIndex:i];
    if (e->vp8) for (NSUInteger i = 0; i < 3; i++) [c setThreadgroupMemoryLength:(const NSUInteger[]){23 * 16 * 3 * 4, 384, 64}[i] atIndex:i];
    if (e->hevc) for (NSUInteger i = 0; i < 5; i++) [c setThreadgroupMemoryLength:(const NSUInteger[]){4 * 3 * 17 * 8 * 4, 1024, 1024, 3072, 1536}[i] atIndex:i];
    [c setComputePipelineState:g.inter]; [c setBuffer:e->coefs offset:0 atIndex:7];
    [c dispatchThreadgroupsWithIndirectBuffer:e->indirect indirectBufferOffset:0 threadsPerThreadgroup:group];
}
// The filter of HEVC runs on the GPU after the entropy coder has settled every QP. Nobody waits for it: the next
// picture is encoded on the same queue, and Metal keeps the order.
static void filter_picture(m264_encoder *e, int cur) {
    const Context &g = context(e->cfg.codec); FrameParams p = frame_params(e); id<MTLCommandBuffer> cb = [e->queue commandBuffer]; id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder]; MTLSize grid = MTLSizeMake(NSUInteger(e->mbw), NSUInteger(e->mbh), 1), group = MTLSizeMake(8, 4, 1);
    [c setBytes:&p length:sizeof p atIndex:0]; [c setBuffer:e->rec[cur] offset:0 atIndex:3]; [c setBuffer:e->mbs[cur] offset:0 atIndex:4];
    [c setComputePipelineState:g.filter_vertical]; [c dispatchThreads:grid threadsPerThreadgroup:group]; [c setComputePipelineState:g.filter_horizontal]; [c dispatchThreads:grid threadsPerThreadgroup:group];
    [c endEncoding]; [cb commit]; e->filtering = cb;
}
static void begin(m264_encoder *e, int force) {
    e->idr = !e->frames || force || (e->cfg.keyframe_interval && e->since_key >= e->cfg.keyframe_interval);
    e->qp = e->cfg.fixed_qp ? e->cfg.fixed_qp : e->rc.pick(e->idr);
    e->update_map = e->idr || ++e->map_age >= VP8_MAP_FRAMES; if (e->update_map) e->map_age = 0;
}
static void submit(m264_encoder *e, id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> c) { encode_picture(e, c); [c endEncoding]; [cb commit]; e->pending = cb; }
int m264_submit_nv12(m264_encoder *e, const uint8_t *y, size_t ys, const uint8_t *uv, size_t uvs, int force) {
    if (e->pending) return -1;
    @autoreleasepool {
        begin(e, force); uint8_t *s = (uint8_t *)e->source[e->cur ^ 1].contents;
        stage_plane(s, e->w, e->h, y, ys, e->cfg.width, e->cfg.height, 1); stage_plane(s + e->w * e->h, e->w, e->h / 2, uv, uvs, e->cfg.width, e->cfg.height / 2, 2);
        id<MTLCommandBuffer> cb = [e->queue commandBuffer]; submit(e, cb, [cb computeCommandEncoder]); return 0;
    }
}
int m264_submit_pixel_buffer(m264_encoder *e, CVPixelBufferRef pixels, int force) {
    IOSurfaceRef surface = pixels ? CVPixelBufferGetIOSurface(pixels) : nullptr; OSType format = pixels ? CVPixelBufferGetPixelFormatType(pixels) : 0; bool bgra = format == kCVPixelFormatType_32BGRA;
    if (e->pending || !surface || (!bgra && format != kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange) || int(CVPixelBufferGetWidth(pixels)) != e->cfg.width || int(CVPixelBufferGetHeight(pixels)) != e->cfg.height) return -1;
    @autoreleasepool {
        const Context &g = context(e->cfg.codec); id<MTLTexture> tex[2] = {nil, nil};
        for (int i = 0; i < (bgra ? 1 : 2); i++) {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:bgra ? MTLPixelFormatBGRA8Unorm : i ? MTLPixelFormatRG8Uint : MTLPixelFormatR8Uint width:NSUInteger(e->cfg.width >> i) height:NSUInteger(e->cfg.height >> i) mipmapped:NO];
            d.usage = MTLTextureUsageShaderRead; tex[i] = [g.dev newTextureWithDescriptor:d iosurface:surface plane:NSUInteger(i)]; if (!tex[i]) return -1;
        }
        begin(e, force); FrameParams p = frame_params(e); id<MTLCommandBuffer> cb = [e->queue commandBuffer]; id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
        [c setComputePipelineState:bgra ? g.stage_bgra : g.stage_nv12]; [c setBytes:&p length:sizeof p atIndex:0]; [c setBuffer:e->source[e->cur ^ 1] offset:0 atIndex:1]; [c setTexture:tex[0] atIndex:0]; if (!bgra) [c setTexture:tex[1] atIndex:1];
        [c dispatchThreads:MTLSizeMake(NSUInteger(e->w / 2), NSUInteger(e->h / 2), 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)]; submit(e, cb, c); return 0;
    }
}
int m264_receive(m264_encoder *e, m264_packet *pkt) {
    if (!e->pending) return -1;
    @autoreleasepool {
        if (e->idr) { e->frame_num = 0; e->idr_id ^= 1; }
        int cur = e->cur ^ 1; Macroblock *mbs = (Macroblock *)e->mbs[cur].contents; const std::vector<uint8_t> *out = nullptr;
        double gpu = 0, cpu = 0, limit = (e->idr ? e->rc.keyframe_limit() : e->rc.per_frame * MAX_FRAME_BUDGETS) / 8;
        for (int tries = 1;; tries++) {
            id<MTLCommandBuffer> cb = e->pending; [cb waitUntilCompleted]; e->pending = nil;
            if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"metal264: %@", cb.error); return -1; }
            gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000; double t = now_ms();
            const uint8_t *source = (const uint8_t *)e->source[cur].contents; uint8_t *rec = (uint8_t *)e->rec[cur].contents; int16_t *coefs = (int16_t *)e->coefs.contents; const uint32_t *choice = (const uint32_t *)e->choice.contents;
            if (e->hevc) {
                if (e->idr) reconstruct_hevc_intra(source, rec, mbs, e->intra.data(), coefs, choice, e->mbw, e->mbh);
                out = &e->hevc->frame(mbs, e->idr ? e->intra.data() : nullptr, coefs, e->frame_num & 255, e->qp);
            } else if (e->vp8) {
                if (e->idr) reconstruct_vp8_intra(source, rec, mbs, e->vp8_intra.data(), coefs, choice, e->mbw, e->mbh);
                out = &e->vp8->frame(mbs, e->idr ? e->vp8_intra.data() : nullptr, coefs, e->qp, e->update_map);
            } else {
                if (e->idr) reconstruct_intra(source, rec, mbs, coefs, choice, e->mbw, e->mbh, CHROMA_QP);
                out = &e->cavlc->frame(mbs, coefs, e->idr, e->frame_num, e->idr_id, e->qp, e->cfg.deblock != 0);
            }
            cpu += now_ms() - t;
            if (e->cfg.fixed_qp || double(out->size()) <= limit || e->qp == MAX_QP || tries == MAX_TRIES) break;
            e->qp = std::min(MAX_QP, e->qp + std::max(2, int(std::ceil(6 * std::log2(double(out->size()) / limit))))); // the GPU pass is cheap, so just do it again
            cb = [e->queue commandBuffer]; submit(e, cb, [cb computeCommandEncoder]);
        }
        double t = now_ms(); if (e->cfg.deblock && e->hevc) filter_picture(e, cur); else if (e->cfg.deblock && e->vp8) filter_vp8((uint8_t *)e->rec[cur].contents, mbs, e->qp, e->mbw, e->mbh, e->idr); else if (e->cfg.deblock) deblock_picture((uint8_t *)e->rec[cur].contents, mbs, e->mbw, e->mbh, CHROMA_QP);
        if (e->vp8) e->vp8->commit();
        e->frame_num++; e->frames++; e->since_key = e->idr ? 1 : e->since_key + 1; e->cur = cur; e->rc.done(e->idr, e->qp, double(out->size()) * 8);
        if (pkt) *pkt = {out->data(), out->size(), e->idr, e->qp, gpu, cpu + now_ms() - t};
        return 0;
    }
}
int m264_encode_nv12(m264_encoder *e, const uint8_t *y, size_t ys, const uint8_t *uv, size_t uvs, int force, m264_packet *pkt) { return m264_submit_nv12(e, y, ys, uv, uvs, force) ? -1 : m264_receive(e, pkt); }
int m264_encode_pixel_buffer(m264_encoder *e, CVPixelBufferRef pixels, int force, m264_packet *pkt) { return m264_submit_pixel_buffer(e, pixels, force) ? -1 : m264_receive(e, pkt); }
// The driver looks up kernels of its own when a program encodes for the first time. Two tiny pictures inside the turn
// make it do that here as well.
int m264_prepare(m264_codec codec, char *error, size_t error_size) {
    if (codec != M264_H264 && codec != M264_HEVC && codec != M264_VP8) { if (error && error_size) snprintf(error, error_size, "unknown codec"); return -1; }
    static std::once_flag once[3]; std::call_once(once[codec], [&] {
        Turn turn; m264_config c; m264_default_config(&c); c.codec = codec; c.width = c.height = 32; std::vector<uint8_t> grey(32 * 48, 128); m264_encoder *e = create(&c, nullptr, 0); if (!e) return;
        for (int i = 0; i < 2; i++) { grey[size_t(i)] = 200; m264_encode_nv12(e, grey.data(), 32, grey.data() + 32 * 32, 32, 0, nullptr); } m264_destroy(e);
    });
    const std::string &problem = context(codec).error; if (problem.empty()) return 0;
    if (error && error_size) snprintf(error, error_size, "%s", problem.c_str());
    return -1;
}
m264_encoder *m264_create(const m264_config *cfg, char *error, size_t error_size) { return m264_prepare(cfg->codec, error, error_size) ? nullptr : create(cfg, error, error_size); }
