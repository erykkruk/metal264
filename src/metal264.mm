// SPDX-License-Identifier: MIT
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../include/metal264.h"
#include "cavlc.h"
#include "deblock.h"
#include "kernels_source.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
namespace {
const int MIN_QP = 18, MAX_QP = 51, FIRST_QP = 28, IDR_PER_P_BITS = 8, MAX_QP_STEP = 4, MAX_TRIES = 4;
const double MAX_FRAME_BUDGETS = 6, MAX_KEYFRAME_BUDGETS = 10; // a larger frame than this many average ones stalls a viewer on a constant-rate link
const int CHROMA_QP[52] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,29,30,31,32,32,33,34,34,35,35,36,36,37,37,37,38,38,38,39,39,39,39};
double qstep(double qp) { return std::pow(2.0, (qp - 4) / 6); }
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Keeps the average near the target and pays an overshoot back over about half a second.
struct RateControl {
    double per_frame = 0, debt = 0, complexity = 0, fps = 30; int last = FIRST_QP;
    int pick(bool idr) {
        if (!complexity) return last;
        double want = std::max(per_frame * 0.25, per_frame - debt / (fps * 0.5)) * (idr ? IDR_PER_P_BITS : 1);
        int qp = int(std::lround(4 + 6 * std::log2(std::max(0.7, complexity * (idr ? IDR_PER_P_BITS : 1) / want))));
        return std::clamp(std::clamp(qp, last - MAX_QP_STEP, last + MAX_QP_STEP), MIN_QP, MAX_QP);
    }
    void done(bool idr, int qp, double bits) {
        debt = std::max(-per_frame * fps * 0.25, debt + bits - per_frame);
        double c = bits * qstep(qp); if (idr) c /= IDR_PER_P_BITS;
        complexity = complexity ? complexity * 0.7 + c * 0.3 : c; last = qp;
    }
};
}
struct m264_encoder {
    m264_config cfg; int mbw, mbh, w, h, cur = 0, frame_num = 0, idr_id = 0; int64_t frames = 0;
    id<MTLDevice> dev; id<MTLCommandQueue> queue; id<MTLComputePipelineState> classify, args, interpolate, inter, intra;
    id<MTLBuffer> src, rec[2], mbs[2], coefs, count, list, indirect, planes; std::unique_ptr<Cavlc> cavlc; RateControl rc;
};
void m264_default_config(m264_config *c) { *c = {1920, 1080, 30, 4500, 0, 1, 0}; }
m264_encoder *m264_create(const m264_config *cfg, char *error, size_t error_size) {
    auto fail = [&](const char *why) -> m264_encoder * { if (error && error_size) snprintf(error, error_size, "%s", why); return nullptr; };
    if (cfg->width < 32 || cfg->height < 32 || cfg->width > 4096 || cfg->height > 2304 || (cfg->width | cfg->height) & 1) return fail("unsupported size");
    if (cfg->fps < 1 || cfg->fps > 240 || (cfg->fixed_qp ? cfg->fixed_qp < MIN_QP || cfg->fixed_qp > MAX_QP : cfg->bitrate_kbps < 50)) return fail("unsupported rate");
    @autoreleasepool {
        auto e = std::make_unique<m264_encoder>(); e->cfg = *cfg; e->mbw = (cfg->width + 15) / 16; e->mbh = (cfg->height + 15) / 16; e->w = e->mbw * 16; e->h = e->mbh * 16;
        e->dev = MTLCreateSystemDefaultDevice(); if (!e->dev) return fail("no Metal device");
        NSError *err = nil; MTLCompileOptions *opt = [MTLCompileOptions new];
        id<MTLLibrary> lib = [e->dev newLibraryWithSource:@(KERNELS_SOURCE) options:opt error:&err]; if (!lib) return fail(err.localizedDescription.UTF8String);
        auto pipe = [&](NSString *n) { NSError *pe = nil; id<MTLComputePipelineState> p = [e->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&pe]; if (!p) err = pe; return p; };
        e->classify = pipe(@"classify"); e->args = pipe(@"indirect_args"); e->interpolate = pipe(@"interpolate"); e->inter = pipe(@"encode_inter"); e->intra = pipe(@"encode_intra");
        if (!e->classify || !e->args || !e->interpolate || !e->inter || !e->intra) return fail(err.localizedDescription.UTF8String);
        e->queue = [e->dev newCommandQueue]; size_t pic = size_t(e->w) * size_t(e->h) * 3 / 2, n = size_t(e->mbw * e->mbh);
        auto buf = [&](size_t s) { return [e->dev newBufferWithLength:s options:MTLResourceStorageModeShared]; };
        e->src = buf(pic); e->coefs = buf(n * COEF_PER_MB * 2); e->count = buf(4); e->list = buf(n * 4); e->indirect = buf(12); e->planes = [e->dev newBufferWithLength:size_t(e->w) * size_t(e->h) * 4 options:MTLResourceStorageModePrivate];
        for (int i = 0; i < 2; i++) { e->rec[i] = buf(pic); e->mbs[i] = buf(n * sizeof(Macroblock)); }
        if (!e->src || !e->coefs || !e->rec[1] || !e->mbs[1] || !e->planes) return fail("out of memory");
        e->cavlc = std::make_unique<Cavlc>(Cavlc::Stream{cfg->width, cfg->height, cfg->fps, e->mbw, e->mbh}); m264_set_bitrate(e.get(), cfg->bitrate_kbps); return e.release();
    }
}
void m264_destroy(m264_encoder *e) { delete e; }
void m264_set_bitrate(m264_encoder *e, int kbps) { e->rc.fps = e->cfg.fps; e->rc.per_frame = kbps * 1000.0 / e->cfg.fps; }
void m264_copy_reconstruction(const m264_encoder *e, uint8_t *out) {
    const uint8_t *r = (const uint8_t *)e->rec[e->cur].contents;
    for (int y = 0; y < e->cfg.height; y++, out += e->cfg.width) memcpy(out, r + y * e->w, size_t(e->cfg.width));
    for (int y = 0; y < e->cfg.height / 2; y++, out += e->cfg.width) memcpy(out, r + (e->h + y) * e->w, size_t(e->cfg.width));
}
static void stage_plane(uint8_t *dst, int w, int h, const uint8_t *src, size_t stride, int sw, int sh, int px) {
    for (int y = 0; y < h; y++) {
        const uint8_t *s = src + size_t(std::min(y, sh - 1)) * stride; uint8_t *d = dst + y * w; memcpy(d, s, size_t(sw));
        for (int x = sw; x < w; x++) d[x] = d[x - px];
    }
}
static bool encode_picture(m264_encoder *e, bool idr, int qp, int ref, int cur, double *gpu_ms) {
    *(uint32_t *)e->count.contents = 0;
    FrameParams p = {e->w, e->h, e->mbw, e->mbh, qp, CHROMA_QP[qp], std::max(1, int(std::lround(std::pow(2.0, (qp - 12) / 6.0)))), 0};
    id<MTLCommandBuffer> cb = [e->queue commandBuffer]; id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder]; // serial: every dispatch sees the previous one
    id<MTLBuffer> bind[] = {e->src, e->rec[ref], e->rec[cur], e->mbs[cur], e->count, e->list, e->coefs, e->mbs[ref]};
    for (int i = 0; i < 8; i++) [c setBuffer:bind[i] offset:0 atIndex:NSUInteger(i + 1)];
    [c setBytes:&p length:sizeof p atIndex:0]; MTLSize group = MTLSizeMake(32, 1, 1);
    if (idr) {
        [c setComputePipelineState:e->intra];
        for (p.diagonal = 0; p.diagonal < e->mbw + e->mbh - 1; p.diagonal++) {
            int first = std::max(0, p.diagonal - e->mbh + 1), last = std::min(e->mbw - 1, p.diagonal);
            [c setBytes:&p length:sizeof p atIndex:0]; [c dispatchThreads:MTLSizeMake(NSUInteger(last - first + 1), 1, 1) threadsPerThreadgroup:group];
        }
    } else {
        [c setComputePipelineState:e->classify]; [c dispatchThreads:MTLSizeMake(NSUInteger(e->mbw), NSUInteger(e->mbh), 1) threadsPerThreadgroup:MTLSizeMake(8, 4, 1)];
        [c setComputePipelineState:e->args]; [c setBuffer:e->count offset:0 atIndex:0]; [c setBuffer:e->indirect offset:0 atIndex:1]; [c dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [c setBytes:&p length:sizeof p atIndex:0]; [c setBuffer:e->src offset:0 atIndex:1];
        [c setBuffer:e->planes offset:0 atIndex:9]; [c setComputePipelineState:e->interpolate]; [c dispatchThreads:MTLSizeMake(NSUInteger(e->w / 4), NSUInteger(e->h), 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        [c setComputePipelineState:e->inter]; [c dispatchThreadgroupsWithIndirectBuffer:e->indirect indirectBufferOffset:0 threadsPerThreadgroup:group];
    }
    [c endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"metal264: %@", cb.error); return false; }
    *gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000; return true;
}
int m264_encode_nv12(m264_encoder *e, const uint8_t *y, size_t ys, const uint8_t *uv, size_t uvs, int force, m264_packet *pkt) {
    @autoreleasepool {
        bool idr = !e->frames || force || (e->cfg.keyframe_interval && e->frames % e->cfg.keyframe_interval == 0);
        int qp = e->cfg.fixed_qp ? e->cfg.fixed_qp : e->rc.pick(idr), ref = e->cur, cur = e->cur ^ 1;
        uint8_t *s = (uint8_t *)e->src.contents; stage_plane(s, e->w, e->h, y, ys, e->cfg.width, e->cfg.height, 1); stage_plane(s + e->w * e->h, e->w, e->h / 2, uv, uvs, e->cfg.width, e->cfg.height / 2, 2);
        if (idr) { e->frame_num = 0; e->idr_id ^= 1; }
        double gpu = 0, cpu = 0, limit = e->rc.per_frame * (idr ? MAX_KEYFRAME_BUDGETS : MAX_FRAME_BUDGETS) / 8; const std::vector<uint8_t> *out = nullptr;
        for (int tries = 1;; tries++) {
            if (!encode_picture(e, idr, qp, ref, cur, &gpu)) return -1;
            double t = now_ms(); out = &e->cavlc->frame((const Macroblock *)e->mbs[cur].contents, (const int16_t *)e->coefs.contents, idr, e->frame_num, e->idr_id, qp, e->cfg.deblock != 0); cpu += now_ms() - t;
            if (e->cfg.fixed_qp || double(out->size()) <= limit || qp == MAX_QP || tries == MAX_TRIES) break;
            qp = std::min(MAX_QP, qp + std::max(2, int(std::ceil(6 * std::log2(double(out->size()) / limit))))); // the GPU pass is cheap, so just do it again
        }
        double t = now_ms();
        if (e->cfg.deblock) deblock_picture((uint8_t *)e->rec[cur].contents, (const Macroblock *)e->mbs[cur].contents, e->mbw, e->mbh, qp, CHROMA_QP[qp]);
        e->frame_num++; e->frames++; e->cur = cur; e->rc.done(idr, qp, double(out->size()) * 8);
        if (pkt) *pkt = {out->data(), out->size(), idr, qp, gpu, cpu + now_ms() - t};
        return 0;
    }
}
