// SPDX-License-Identifier: MIT
#include "hevc.h"
#include "annexb.h"
#include "hevc_common.h"
#include <algorithm>
#include <cstdlib>
namespace {
const int NAL_TRAIL_R = 1, NAL_IDR_W_RADL = 19, NAL_VPS = 32, NAL_SPS = 33, NAL_PPS = 34, POC_BITS = 8, MERGE_CANDIDATES = 5, CTB = 16;
const int MAX_PICTURE = 2228224; // MaxLumaPs of level 4.1
// Tables 9-5 to 9-37 in the order of the context enumeration, for I slices and for P slices with cabac_init_flag = 0.
const uint8_t START[2][160] = {
    {139,141,157, 154,154,154, 154, 154, 184,154, 154, 184, 63, 154,154, 154,154, 154, 153,138,138, 111,141, 94,138,182,154,
     110,110,124,125,140,153,125,127,140,109,111,143,127,111,79,108,123,63, 110,110,124,125,140,153,125,127,140,109,111,143,127,111,79,108,123,63, 91,171,134,141,
     111,111,125,110,110,94,124,108,124,107,125,141,179,153,125,107,125,141,179,153,125,107,125,141,179,153,125,140,139,182,182,152,136,152,136,153,136,139,111,136,139,111,
     140,92,137,138,140,152,138,139,153,74,149,92,139,107,122,152,140,179,166,182,140,227,122,197, 138,153,136,167,152,152, 168},
    {107,139,126, 197,185,201, 110, 122, 154,139, 149, 154, 152, 140,198, 154,154, 79, 124,138,94, 153,111, 149,107,167,154,
     125,110,94,110,95,79,125,111,110,78,110,111,111,95,94,108,123,108, 125,110,94,110,95,79,125,111,110,78,110,111,111,95,94,108,123,108, 121,140,61,154,
     155,154,139,153,139,123,123,63,153,166,183,140,136,153,154,166,183,140,136,153,154,166,183,140,136,153,154,170,153,123,123,107,121,107,121,167,151,183,140,151,183,140,
     154,196,196,167,154,152,167,182,182,134,149,136,153,121,136,137,169,194,166,167,154,167,137,182, 107,167,91,122,107,167, 168}};
// Scan orders (6.5.3 to 6.5.5) as x | y << 2, for 4x4 blocks: diagonal, horizontal, vertical; and of the groups of an 8x8 block.
const uint8_t SCAN4[3][16] = {{0,4,1,8,5,2,12,9,6,3,13,10,7,14,11,15}, {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}, {0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15}};
const uint8_t SCAN2[3][4] = {{0,4,1,5}, {0,1,4,5}, {0,4,1,5}};
const uint8_t SIG_4X4[16] = {0,1,4,5,2,3,4,5,6,6,8,8,7,7,8,8}; // Table 9-50
// sigCtx inside a group by the coded flags of its right and lower neighbours, [flags][y << 2 | x] (9.3.4.2.5).
const uint8_t SIG_GROUP[4][16] = {{2,1,1,0,1,1,0,0,1,0,0,0,0,0,0,0}, {2,2,2,2,1,1,1,1,0,0,0,0,0,0,0,0}, {2,1,0,0,2,1,0,0,2,1,0,0,2,1,0,0}, {2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2}};
const uint8_t LAST_GROUP[16] = {0,1,2,3,4,4,5,5,6,6,6,6,7,7,7,7}, LAST_BASE[8] = {0,1,2,3,4,6,8,12};
int level_for(const Hevc::Stream &s) { // Tables A.8 and A.9: picture size and sample rate, main tier
    const struct { int idc; int64_t picture, rate; } LEVELS[] = {{60, 122880, 3686400}, {63, 245760, 7372800}, {90, 552960, 16588800}, {93, 983040, 33177600}, {120, 2228224, 66846720}, {123, 2228224, 133693440}};
    int64_t picture = int64_t(s.mbw) * s.mbh * 256; for (auto &l : LEVELS) if (picture <= l.picture && picture * s.fps <= l.rate) return l.idc; return 123;
}
}
bool Hevc::fits(int width, int height) { return int64_t((width + 15) & ~15) * ((height + 15) & ~15) <= MAX_PICTURE; }
Hevc::Hevc(const Stream &stream) : s(stream), vectors(size_t(s.mbw * 2 * (s.mbh * 2))), skipped(vectors.size()), modes(size_t(s.mbw * 4 * (s.mbh * 4))), depths(size_t(s.mbw * s.mbh)) {}
void Hevc::profile_tier_level(BitWriter &w) {
    w.put(1, 8); w.put(0x60000000, 32); // main profile, main tier; compatible with main and main 10
    w.put(11, 4); w.put(0, 32); w.put(0, 12); w.put(uint32_t(level_for(s)), 8); // progressive, not packed, frames only
}
void Hevc::parameter_sets() {
    auto nal = [&](int type, BitWriter &w) { w.end(); const uint8_t h[2] = {uint8_t(type << 1), 1}; append_nal(out, h, 2, w.b); };
    { BitWriter w; w.put(0, 4); w.put(3, 2); w.put(0, 6); w.put(0, 3); w.put(1, 1); w.put(0xffff, 16); profile_tier_level(w); w.put(1, 1); w.ue(1); w.ue(0); w.ue(0); w.put(0, 6); w.ue(0); w.put(0, 2); nal(NAL_VPS, w); }
    {
        BitWriter w; w.put(0, 4); w.put(0, 3); w.put(1, 1); profile_tier_level(w); w.ue(0); w.ue(1); int cw = s.mbw * CTB, ch = s.mbh * CTB; w.ue(uint32_t(cw)); w.ue(uint32_t(ch));
        bool crop = cw != s.width || ch != s.height; w.put(crop, 1); if (crop) { w.ue(0); w.ue(uint32_t(cw - s.width) / 2); w.ue(0); w.ue(uint32_t(ch - s.height) / 2); }
        w.ue(0); w.ue(0); w.ue(POC_BITS - 4); w.put(1, 1); w.ue(1); w.ue(0); w.ue(0);
        w.ue(0); w.ue(1); w.ue(0); w.ue(2); w.ue(2); w.ue(1); // coding blocks 8 to 16, transforms 4 to 16, two splits of the transform tree between pictures and one inside
        w.put(0, 4); w.ue(1); w.ue(1); w.ue(0); w.ue(0); w.put(1, 1); // no scaling lists, AMP, SAO or PCM; one reference set: the picture before
        w.put(0, 3); // no long-term references, temporal vector prediction or strong smoothing
        w.put(1, 1); w.put(0, 2); w.put(1, 1); w.put(5, 3); w.put(0, 1); w.put(1, 1); w.put(1, 8); w.put(1, 8); w.put(1, 8); // VUI: BT.709, limited range
        w.put(0, 5); w.put(1, 1); w.put(1, 32); w.put(uint32_t(s.fps), 32); w.put(0, 2); // timing
        w.put(1, 1); w.put(3, 3); w.ue(0); w.ue(0); w.ue(0); w.ue(15); w.ue(15); w.put(0, 1); nal(NAL_SPS, w);
    }
    {
        BitWriter w; w.ue(0); w.ue(0); w.put(0, 7); w.ue(0); w.ue(0); w.se(0); w.put(0, 2); w.put(1, 1); w.ue(0); w.se(0); w.se(0); w.put(0, 6); w.put(0, 1); // cu_qp_delta per CTB
        w.put(1, 1); w.put(0, 1); w.put(!s.deblock, 1); if (s.deblock) { w.se(0); w.se(0); } w.put(0, 2); w.ue(0); w.put(0, 2); nal(NAL_PPS, w);
    }
}
void Hevc::reset_contexts(bool intra, int qp) {
    for (int i = 0; i < CTX_COUNT; i++) {
        int v = START[intra ? 0 : 1][i], slope = (v >> 4) * 5 - 45, offset = ((v & 15) << 3) - 16, state = std::clamp(((slope * qp) >> 4) + offset, 1, 126);
        ctx[i] = uint8_t(state <= 63 ? (63 - state) << 1 : (state - 64) << 1 | 1);
    }
}
void Hevc::terminate_ctb(bool last) { w.terminate(last); }
void Hevc::qp_delta() { // once per CTB, with its first coded block
    if (qp_sent) return;
    qp_sent = true; int d = qp_now - qp_before, a = std::abs(d), prefix = std::min(a, 5);
    for (int i = 0; i < prefix; i++) w.bin(ctx[CTX_QP_DELTA + (i ? 1 : 0)], 1);
    if (prefix < 5) w.bin(ctx[CTX_QP_DELTA + (prefix ? 1 : 0)], 0);
    else { int v = a - 5, k = 0; while (v >= 1 << k) { w.bypass(1, 1); v -= 1 << k++; } w.bypass(0, 1); if (k) w.bypass(uint32_t(v), k); }
    if (a) w.bypass(d < 0, 1);
}
// residual_coding (7.3.8.11)
void Hevc::residual(const int16_t *level, int stride, int log2n, bool luma, int scan) {
    const uint8_t *in4 = SCAN4[scan]; int groups = log2n == 2 ? 1 : log2n == 3 ? 4 : 16; const uint8_t *order = log2n == 4 ? SCAN4[0] : SCAN2[scan];
    uint32_t mask[16]; int last_group = -1; // bit n = the coefficient at scan position n is there
    for (int g = 0; g < groups; g++) {
        int gx = groups == 1 ? 0 : order[g] & 3, gy = groups == 1 ? 0 : order[g] >> 2; const int16_t *b = level + gy * 4 * stride + gx * 4; uint32_t m = 0; uint64_t rows[4];
        for (int y = 0; y < 4; y++) memcpy(&rows[y], b + y * stride, 8);
        if (rows[0] | rows[1] | rows[2] | rows[3]) { for (int n = 0; n < 16; n++) if (b[(in4[n] >> 2) * stride + (in4[n] & 3)]) m |= 1u << n; last_group = g; }
        mask[g] = m;
    }
    int last = 31 - __builtin_clz(mask[last_group]), lx = (groups == 1 ? 0 : (order[last_group] & 3) * 4) + (in4[last] & 3), ly = (groups == 1 ? 0 : (order[last_group] >> 2) * 4) + (in4[last] >> 2);
    if (scan == 2) std::swap(lx, ly);
    int base = luma ? 3 * (log2n - 2) + ((log2n - 1) >> 2) : 15, shift = luma ? (log2n + 1) >> 2 : log2n - 2, top = log2n * 2 - 1, px = LAST_GROUP[lx], py = LAST_GROUP[ly];
    for (int i = 0; i < px; i++) w.bin(ctx[CTX_LAST_X + base + (i >> shift)], 1); if (px < top) w.bin(ctx[CTX_LAST_X + base + (px >> shift)], 0);
    for (int i = 0; i < py; i++) w.bin(ctx[CTX_LAST_Y + base + (i >> shift)], 1); if (py < top) w.bin(ctx[CTX_LAST_Y + base + (py >> shift)], 0);
    if (px > 3) w.bypass(uint32_t(lx - LAST_BASE[px]), (px >> 1) - 1); if (py > 3) w.bypass(uint32_t(ly - LAST_BASE[py]), (py >> 1) - 1);
    uint32_t coded = 0; int above_one = 1; bool first = true; // coded: bit gy * 5 + gx, with a spare column and row of zeros
    for (int g = last_group; g >= 0; g--) {
        int gx = groups == 1 ? 0 : order[g] & 3, gy = groups == 1 ? 0 : order[g] >> 2, right = coded >> (gy * 5 + gx + 1) & 1, below = coded >> (gy * 5 + gx + 5) & 1; uint32_t m = mask[g]; bool sent = g < last_group && g > 0;
        if (sent) w.bin(ctx[CTX_GROUP + (right | below) + (luma ? 0 : 2)], m != 0);
        if (!m && sent) continue;
        coded |= 1u << (gy * 5 + gx); int n = 15; if (g == last_group) n = last - 1;
        const uint8_t *in = SIG_GROUP[right | below << 1]; int add = luma ? (log2n == 3 ? (scan ? 15 : 9) : 21) + (g ? 3 : 0) : 27 + (log2n == 3 ? 9 : 12);
        for (; n > 0; n--) { int at = in4[n]; w.bin(ctx[CTX_SIG + (log2n == 2 ? SIG_4X4[at] + (luma ? 0 : 27) : in[at] + add)], m >> n & 1); }
        if (n == 0 && !(sent && !(m & ~1u))) w.bin(ctx[CTX_SIG + (g ? (log2n == 2 ? 0 : in[0] + add) : luma ? 0 : 27)], m & 1); // the first position is implied when nothing else was there
        if (!m) continue;
        const int16_t *b = level + gy * 4 * stride + gx * 4; int v[16], count = 0; uint32_t signs = 0;
        for (uint32_t r = m; r;) { int k = 31 - __builtin_clz(r); r &= ~(1u << k); int c = b[(in4[k] >> 2) * stride + (in4[k] & 3)]; v[count++] = std::abs(c); signs = signs << 1 | (c < 0); }
        int set = (g && luma ? 2 : 0) + (!first && above_one == 0), flagged = std::min(count, 8), two = -1; first = false; above_one = 1;
        for (int i = 0; i < flagged; i++) { bool big = v[i] > 1; w.bin(ctx[CTX_ABOVE_ONE + set * 4 + above_one + (luma ? 0 : 16)], big); if (big) { above_one = 0; if (two < 0) two = i; } else if (above_one && above_one < 3) above_one++; }
        if (two >= 0) w.bin(ctx[CTX_ABOVE_TWO + set + (luma ? 0 : 4)], v[two] > 2);
        w.bypass(signs, count);
        for (int i = 0, rice = 0; i < count; i++) {
            int known = i < 8 ? (i == two ? 3 : two >= 0 && i > two ? 2 : 2) : 1; if (v[i] < known) continue;
            int r = v[i] - known; if (r < 4 << rice) { int ones = r >> rice; w.bypass((2u << ones) - 2, ones + 1); if (rice) w.bypass(uint32_t(r & ((1 << rice) - 1)), rice); }
            else { int k = rice + 1, t = r - (4 << rice); w.bypass(15, 4); while (t >= 1 << k) { w.bypass(1, 1); t -= 1 << k++; } w.bypass(0, 1); w.bypass(uint32_t(t), k); }
            if (v[i] > 3 << rice) rice = std::min(rice + 1, 4);
        }
    }
}
void Hevc::mvd(int x, int y) { // 7.3.8.9
    int d[2] = {x, y}; for (int v : d) w.bin(ctx[CTX_MVD], v != 0); for (int v : d) if (v) w.bin(ctx[CTX_MVD + 1], std::abs(v) > 1);
    for (int v : d) if (v) { int a = std::abs(v) - 2; if (a >= 0) { int k = 1; while (a >= 1 << k) { w.bypass(1, 1); a -= 1 << k++; } w.bypass(0, 1); w.bypass(uint32_t(a), k); } w.bypass(v < 0, 1); }
}
// The residual of an 8x8 luma block and its chroma, `depth` splits below the coding unit (7.3.8.8, 7.3.8.10).
void Hevc::transform_8(const Macroblock &m, int q, bool u, bool v, int depth, const int16_t *coefs) {
    const int ox = q & 1, oy = q >> 1, first = oy * 8 + ox * 2; const int16_t *c = coefs + oy * 128 + ox * 8, *cb = coefs + COEF_HEVC_CHROMA + oy * 32 + ox * 4, *cr = cb + 64;
    if (!(m.chroma_mode >> q & 1)) {
        bool l = m.nonzero >> first & 1; if (depth || u || v) w.bin(ctx[CTX_CBF_LUMA + (depth ? 0 : 1)], l); if (l || u || v) qp_delta();
        if (l) residual(c, 16, 3, true, 0);
        if (u) residual(cb, 8, 2, false, 0);
        if (v) residual(cr, 8, 2, false, 0);
        return;
    }
    for (int i = 0; i < 4; i++) {
        bool l = m.nonzero >> (first + (i >> 1) * 4 + (i & 1)) & 1; w.bin(ctx[CTX_CBF_LUMA], l); if (l || u || v) qp_delta();
        if (l) residual(c + (i >> 1) * 64 + (i & 1) * 4, 16, 2, true, 0);
        if (i == 3) { if (u) residual(cb, 8, 2, false, 0); if (v) residual(cr, 8, 2, false, 0); } // four small blocks share one of each chroma
    }
}
// One coding unit of `size` 8x8 blocks each way, at 8x8 block (bx, by) of the picture.
void Hevc::inter_cu(Macroblock &m, int x, int y, int bx, int by, int size, const int16_t *coefs) {
    const int row = s.mbw * 2, ctb = y * s.mbw + x, q = (by & 1) * 2 + (bx & 1); const Vector me = size == 2 ? Vector{m.mvx, m.mvy, true} : Vector{m.parts[q][0], m.parts[q][1], true};
    auto there = [&](int ux, int uy) { if (ux < 0 || uy < 0 || ux >= row || uy >= s.mbh * 2) return false; int other = (uy >> 1) * s.mbw + (ux >> 1); return other < ctb || (other == ctb && (uy & 1) * 2 + (ux & 1) < q); }; // decoded already (6.4.1)
    auto at = [&](int ux, int uy) { return there(ux, uy) ? vectors[size_t(uy * row + ux)] : Vector{0, 0, false}; };
    const Vector a0 = at(bx - 1, by + size), a1 = at(bx - 1, by + size - 1), b0 = at(bx + size, by - 1), b1 = at(bx + size - 1, by - 1), b2 = at(bx - 1, by - 1); Vector list[MERGE_CANDIDATES]; int n = 0; // 8.5.3.2.2 to 8.5.3.2.5
    if (a1.there) list[n++] = a1;
    if (b1.there && !b1.same(a1)) list[n++] = b1;
    if (b0.there && !b0.same(b1)) list[n++] = b0;
    if (a0.there && !a0.same(a1)) list[n++] = a0;
    if (n < 4 && b2.there && !b2.same(a1) && !b2.same(b1)) list[n++] = b2;
    while (n < MERGE_CANDIDATES) list[n++] = {0, 0, true};
    uint32_t luma = size == 2 ? m.nonzero : m.nonzero >> ((q >> 1) * 8 + (q & 1) * 2) & 0x33, u = size == 2 ? m.modes[0] & 15 : m.modes[0] >> q & 1, v = size == 2 ? m.modes[0] >> 4 & 15 : m.modes[0] >> (4 + q) & 1; bool residuals = luma || u || v;
    int merge = 0; while (merge < MERGE_CANDIDATES && !list[merge].same(me)) merge++;
    const bool merged = merge < MERGE_CANDIDATES, skip = merged && !residuals;
    auto merge_index = [&] { w.bin(ctx[CTX_MERGE_INDEX], merge > 0); for (int i = 1; i < merge; i++) w.bypass(1, 1); if (merge && merge < MERGE_CANDIDATES - 1) w.bypass(0, 1); };
    w.bin(ctx[CTX_SKIP + (there(bx - 1, by) && skipped[size_t(by * row + bx - 1)]) + (there(bx, by - 1) && skipped[size_t((by - 1) * row + bx)])], skip);
    for (int yy = 0; yy < size; yy++) for (int xx = 0; xx < size; xx++) { size_t i = size_t((by + yy) * row + bx + xx); vectors[i] = me; skipped[i] = skip; }
    auto settle = [&] { uint32_t used = uint32_t(qp_sent ? qp_now : qp_before); if (size == 2) m.modes[1] = used * 0x01010101u; else m.modes[1] = (m.modes[1] & ~(255u << q * 8)) | used << q * 8; };
    if (skip) { merge_index(); settle(); return; }
    w.bin(ctx[CTX_PRED_MODE], 0); w.bin(ctx[CTX_PART], 1); w.bin(ctx[CTX_MERGE], merged);
    if (merged) merge_index();
    else {
        const Vector a = a0.there ? a0 : a1, b = b0.there ? b0 : b1.there ? b1 : b2; Vector c[2] = {{0, 0, true}, {0, 0, true}}; int k = 0; // 8.5.3.2.6; without a left candidate the upper one serves as both
        if (a.there) c[k++] = a;
        if (b.there && !b.same(a)) c[k++] = b;
        int d0 = std::abs(me.x - c[0].x) + std::abs(me.y - c[0].y), d1 = std::abs(me.x - c[1].x) + std::abs(me.y - c[1].y), pick = d1 < d0;
        mvd(me.x - c[pick].x, me.y - c[pick].y); w.bin(ctx[CTX_MVP], pick); w.bin(ctx[CTX_ROOT_CBF], residuals); if (!residuals) { settle(); return; }
    }
    const bool split = size == 2 ? m.mode & 1 : m.chroma_mode >> q & 1; w.bin(ctx[CTX_TRANSFORM_SPLIT + (size == 2 ? 1 : 2)], split); w.bin(ctx[CTX_CBF_CHROMA], u != 0); w.bin(ctx[CTX_CBF_CHROMA], v != 0);
    if (size == 1) transform_8(m, q, u, v, 0, coefs);
    else if (!split) {
        if (u | v) w.bin(ctx[CTX_CBF_LUMA + 1], luma != 0);
        qp_delta(); if (luma) residual(coefs, 16, 4, true, 0);
        if (u) residual(coefs + COEF_HEVC_CHROMA, 8, 3, false, 0);
        if (v) residual(coefs + COEF_HEVC_CHROMA + 64, 8, 3, false, 0);
    } else for (int i = 0; i < 4; i++) {
        bool cu = u >> i & 1, cv = v >> i & 1; w.bin(ctx[CTX_TRANSFORM_SPLIT + 2], m.chroma_mode >> i & 1); if (u) w.bin(ctx[CTX_CBF_CHROMA + 1], cu);
        if (v) w.bin(ctx[CTX_CBF_CHROMA + 1], cv);
        transform_8(m, i, cu, cv, 1, coefs);
    }
    settle();
}
void Hevc::inter_ctb(Macroblock *mbs, int x, int y, const int16_t *coefs) {
    int mb = y * s.mbw + x; Macroblock &m = mbs[mb]; const int16_t *c = coefs + mb * COEF_PER_MB; bool units = m.mode & 2; qp_now = m.qp;
    w.bin(ctx[CTX_SPLIT + (x > 0 && depths[size_t(mb - 1)]) + (y > 0 && depths[size_t(mb - s.mbw)])], units); depths[size_t(mb)] = units;
    if (!units) inter_cu(m, x, y, x * 2, y * 2, 2, c); else for (int q = 0; q < 4; q++) inter_cu(m, x, y, x * 2 + (q & 1), y * 2 + (q >> 1), 1, c);
    if (qp_sent) qp_before = qp_now;
}
int Hevc::luma_mode_at(int bx, int by) const { return modes[size_t(by * s.mbw * 4 + bx)]; }
// One coding unit of a keyframe, `size` 16 or 8, at 4x4 block (qx, qy) of its CTB.
void Hevc::intra_cu(Macroblock &m, const HevcIntra &c, int x, int y, int qx, int qy, int size, const int16_t *coefs) {
    int q = (qy >> 1) * 2 + (qx >> 1), parts = size == 8 && (c.quarters >> q & 1) ? 4 : 1, bx = x * 4 + qx, by = y * 4 + qy, row = s.mbw * 4; int predicted[4], rest[4];
    if (size == 8) w.bin(ctx[CTX_PART], parts == 1);
    for (int i = 0; i < parts; i++) { // 8.4.2, the three most probable modes
        int px = bx + (i & 1), py = by + (i >> 1), mode = c.modes[(qy + (i >> 1)) * 4 + qx + (i & 1)], a = px ? luma_mode_at(px - 1, py) : INTRA_DC, b = py % 4 ? luma_mode_at(px, py - 1) : INTRA_DC, p[3]; // above another CTB row counts as DC
        likely_modes(a, b, p);
        predicted[i] = mode == p[0] ? 0 : mode == p[1] ? 1 : mode == p[2] ? 2 : -1;
        if (predicted[i] < 0) { std::sort(p, p + 3); rest[i] = mode - (mode > p[0]) - (mode > p[1]) - (mode > p[2]); }
        int span = parts == 4 ? 1 : size / 4; for (int yy = 0; yy < span; yy++) for (int xx = 0; xx < span; xx++) modes[size_t((py + yy) * row + px + xx)] = uint8_t(mode);
    }
    for (int i = 0; i < parts; i++) w.bin(ctx[CTX_INTRA_LUMA], predicted[i] >= 0);
    for (int i = 0; i < parts; i++) { if (predicted[i] < 0) w.bypass(uint32_t(rest[i]), 5); else if (predicted[i] == 0) w.bypass(0, 1); else w.bypass(predicted[i] == 1 ? 2 : 3, 2); }
    w.bin(ctx[CTX_INTRA_CHROMA], 0); // chroma uses the luma direction
    int luma_mode = c.modes[qy * 4 + qx]; bool u = m.modes[0] >> (size == 16 ? 0 : q) & 1, v = m.modes[0] >> (4 + (size == 16 ? 0 : q)) & 1; const int16_t *cb = coefs + COEF_HEVC_CHROMA + (qy * 2) * 8 + qx * 2, *cr = cb + 64;
    auto scan_of = [](int mode) { return mode >= 6 && mode <= 14 ? 2 : mode >= 22 && mode <= 30 ? 1 : 0; };
    auto coded = [&](int xx, int yy) { return bool(m.nonzero >> ((qy + yy) * 4 + qx + xx) & 1); };
    if (parts == 1) w.bin(ctx[CTX_TRANSFORM_SPLIT + (size == 16 ? 1 : 2)], 0);
    w.bin(ctx[CTX_CBF_CHROMA], u); w.bin(ctx[CTX_CBF_CHROMA], v);
    if (parts == 1) {
        bool l = coded(0, 0); w.bin(ctx[CTX_CBF_LUMA + 1], l); if (l || u || v) qp_delta();
        if (l) residual(coefs + qy * 64 + qx * 4, 16, size == 16 ? 4 : 3, true, size == 8 ? scan_of(luma_mode) : 0);
        if (u) residual(cb, 8, size == 16 ? 3 : 2, false, size == 8 ? scan_of(luma_mode) : 0); if (v) residual(cr, 8, size == 16 ? 3 : 2, false, size == 8 ? scan_of(luma_mode) : 0);
    } else for (int i = 0; i < 4; i++) {
        int xx = i & 1, yy = i >> 1; bool l = coded(xx, yy); w.bin(ctx[CTX_CBF_LUMA], l); if (l || u || v) qp_delta();
        if (l) residual(coefs + (qy + yy) * 64 + (qx + xx) * 4, 16, 2, true, scan_of(c.modes[(qy + yy) * 4 + qx + xx]));
        if (i == 3) { if (u) residual(cb, 8, 2, false, scan_of(luma_mode)); if (v) residual(cr, 8, 2, false, scan_of(luma_mode)); } // the chroma of four small blocks is one block, after the last of them
    }
    uint32_t used = uint32_t(qp_sent ? qp_now : qp_before); if (size == 16) m.modes[1] = used * 0x01010101u; else m.modes[1] = (m.modes[1] & ~(255u << q * 8)) | used << q * 8;
}
void Hevc::intra_ctb(Macroblock *mbs, const HevcIntra *intra, int x, int y, const int16_t *coefs) {
    int mb = y * s.mbw + x; Macroblock &m = mbs[mb]; const HevcIntra &c = intra[mb]; qp_now = m.qp;
    w.bin(ctx[CTX_SPLIT + (x > 0 && depths[size_t(mb - 1)]) + (y > 0 && depths[size_t(mb - s.mbw)])], c.split); depths[size_t(mb)] = c.split; const int16_t *k = coefs + mb * COEF_PER_MB;
    if (!c.split) intra_cu(m, c, x, y, 0, 0, 16, k); else for (int q = 0; q < 4; q++) intra_cu(m, c, x, y, (q & 1) * 2, (q >> 1) * 2, 8, k);
    if (qp_sent) qp_before = qp_now;
}
const std::vector<uint8_t> &Hevc::frame(Macroblock *mbs, const HevcIntra *intra, const int16_t *coefs, int poc, int qp) {
    out.clear(); if (intra) parameter_sets();
    BitWriter h; h.put(1, 1); if (intra) h.put(0, 1); h.ue(0); h.ue(intra ? 2 : 1);
    if (!intra) { h.put(uint32_t(poc), POC_BITS); h.put(1, 1); h.put(0, 1); h.ue(5 - MERGE_CANDIDATES); }
    h.se(qp - 26); h.end(); w.start(); reset_contexts(intra != nullptr, qp); qp_before = qp; int count = s.mbw * s.mbh;
    for (int mb = 0; mb < count; mb++) { qp_sent = false; if (intra) intra_ctb(mbs, intra, mb % s.mbw, mb / s.mbw, coefs); else inter_ctb(mbs, mb % s.mbw, mb / s.mbw, coefs); terminate_ctb(mb == count - 1); }
    w.finish(); h.b.insert(h.b.end(), w.out.begin(), w.out.end()); const uint8_t header[2] = {uint8_t((intra ? NAL_IDR_W_RADL : NAL_TRAIL_R) << 1), 1}; append_nal(out, header, 2, h.b); return out;
}
