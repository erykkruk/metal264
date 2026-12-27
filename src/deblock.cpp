// H.264 clause 8.7 with NEON, one 16-pixel edge at a time. SPDX-License-Identifier: MIT
#include "deblock.h"
#include <arm_neon.h>
#include <cstdlib>
#include <cstring>
namespace {
const uint8_t ALPHA[52] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,4,4,5,6,7,8,9,10,12,13,15,17,20,22,25,28,32,36,40,45,50,56,63,71,80,90,101,113,127,144,162,182,203,226,255,255};
const uint8_t BETA[52] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,2,2,3,3,3,3,4,4,4,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14,15,15,16,16,17,17,18,18};
const uint8_t TC0[52][3] = {{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},
    {0,0,1},{0,0,1},{0,0,1},{0,0,1},{0,1,1},{0,1,1},{1,1,1},{1,1,1},{1,1,1},{1,1,1},{1,1,2},{1,1,2},{1,1,2},{1,1,2},{1,2,3},{1,2,3},{2,2,3},{2,2,4},{2,3,4},{2,3,4},
    {3,3,5},{3,4,6},{3,4,6},{4,5,7},{4,5,8},{4,6,9},{5,7,10},{6,8,11},{6,8,13},{7,10,14},{8,11,16},{9,12,18},{10,13,20},{11,15,23},{13,17,25}};
typedef uint8x16_t V;
struct Edge { uint8_t bs[4]; int alpha, beta; const uint8_t *tc0; };
inline V expand(const uint8_t v[4]) { uint32x4_t r = {v[0] * 0x01010101u, v[1] * 0x01010101u, v[2] * 0x01010101u, v[3] * 0x01010101u}; return vreinterpretq_u8_u32(r); }
inline V active(V p1, V p0, V q0, V q1, const Edge &e) {
    V be = vdupq_n_u8(uint8_t(e.beta));
    return vandq_u8(vcltq_u8(vabdq_u8(p0, q0), vdupq_n_u8(uint8_t(e.alpha))), vandq_u8(vcltq_u8(vabdq_u8(p1, p0), be), vcltq_u8(vabdq_u8(q1, q0), be)));
}
// p0 += d, q0 -= d with d = clip(-tc, tc, (((q0 - p0) << 2) + (p1 - q1) + 4) >> 3)
inline void move_pair(V p1, V &p0, V &q0, V q1, V tc, V mask) {
    auto half = [](uint8x8_t a1, uint8x8_t a0, uint8x8_t b0, uint8x8_t b1) { return vqmovn_s16(vrshrq_n_s16(vaddq_s16(vshlq_n_s16(vreinterpretq_s16_u16(vsubl_u8(b0, a0)), 2), vreinterpretq_s16_u16(vsubl_u8(a1, b1))), 3)); };
    int8x16_t d = vcombine_s8(half(vget_low_u8(p1), vget_low_u8(p0), vget_low_u8(q0), vget_low_u8(q1)), half(vget_high_u8(p1), vget_high_u8(p0), vget_high_u8(q0), vget_high_u8(q1)));
    int8x16_t t = vreinterpretq_s8_u8(tc); d = vandq_s8(vmaxq_s8(vminq_s8(d, t), vnegq_s8(t)), vreinterpretq_s8_u8(mask));
    p0 = vsqaddq_u8(p0, d); q0 = vsqaddq_u8(q0, vnegq_s8(d));
}
void luma_normal(V &p2, V &p1, V &p0, V &q0, V &q1, V &q2, const Edge &e) {
    uint8_t t[4]; for (int i = 0; i < 4; i++) t[i] = e.bs[i] ? e.tc0[e.bs[i] - 1] : 0;
    V on = vandq_u8(active(p1, p0, q0, q1, e), vcgtq_u8(expand(e.bs), vdupq_n_u8(0))); if (!vmaxvq_u8(on)) return;
    V be = vdupq_n_u8(uint8_t(e.beta)), t0 = expand(t), ap = vandq_u8(on, vcltq_u8(vabdq_u8(p2, p0), be)), aq = vandq_u8(on, vcltq_u8(vabdq_u8(q2, q0), be)), mid = vrhaddq_u8(p0, q0);
    // p1 + clip((p2 + mid - 2*p1) >> 1) equals clip(p1 - t0, p1 + t0, (p2 + mid) >> 1)
    V n1 = vminq_u8(vmaxq_u8(vhaddq_u8(p2, mid), vqsubq_u8(p1, t0)), vqaddq_u8(p1, t0)), m1 = vminq_u8(vmaxq_u8(vhaddq_u8(q2, mid), vqsubq_u8(q1, t0)), vqaddq_u8(q1, t0));
    move_pair(p1, p0, q0, q1, vsubq_u8(vsubq_u8(t0, ap), aq), on); p1 = vbslq_u8(ap, n1, p1); q1 = vbslq_u8(aq, m1, q1);
}
struct Wide { uint16x8_t l, h; };
inline Wide wide(V v) { return {vmovl_u8(vget_low_u8(v)), vmovl_u8(vget_high_u8(v))}; }
inline Wide operator+(Wide a, Wide b) { return {vaddq_u16(a.l, b.l), vaddq_u16(a.h, b.h)}; }
inline V round3(Wide a) { return vcombine_u8(vrshrn_n_u16(a.l, 3), vrshrn_n_u16(a.h, 3)); }
inline V round2(Wide a) { return vcombine_u8(vrshrn_n_u16(a.l, 2), vrshrn_n_u16(a.h, 2)); }
void luma_strong(V p3, V &p2, V &p1, V &p0, V &q0, V &q1, V &q2, V q3, const Edge &e) {
    V on = active(p1, p0, q0, q1, e); if (!vmaxvq_u8(on)) return;
    V be = vdupq_n_u8(uint8_t(e.beta)), near = vandq_u8(on, vcltq_u8(vabdq_u8(p0, q0), vdupq_n_u8(uint8_t((e.alpha >> 2) + 2))));
    V ap = vandq_u8(near, vcltq_u8(vabdq_u8(p2, p0), be)), aq = vandq_u8(near, vcltq_u8(vabdq_u8(q2, q0), be));
    Wide P3 = wide(p3), P2 = wide(p2), P1 = wide(p1), P0 = wide(p0), Q0 = wide(q0), Q1 = wide(q1), Q2 = wide(q2), Q3 = wide(q3), c = P0 + Q0, p = P1 + c, q = Q1 + c;
    V a0 = round3(P2 + p + p + Q1), a1 = round2(P2 + p), a2 = round3(P3 + P3 + P2 + P2 + P2 + p), b0 = round3(Q2 + q + q + P1), b1 = round2(Q2 + q), b2 = round3(Q3 + Q3 + Q2 + Q2 + Q2 + q);
    V wp = round2(P1 + P1 + P0 + Q1), wq = round2(Q1 + Q1 + Q0 + P1);
    p0 = vbslq_u8(ap, a0, vbslq_u8(on, wp, p0)); p1 = vbslq_u8(ap, a1, p1); p2 = vbslq_u8(ap, a2, p2);
    q0 = vbslq_u8(aq, b0, vbslq_u8(on, wq, q0)); q1 = vbslq_u8(aq, b1, q1); q2 = vbslq_u8(aq, b2, q2);
}
// `bs` holds one strength per 4 bytes along the edge: the caller has already spread it over the UV pairs.
void chroma(V p1, V &p0, V &q0, V q1, const Edge &e, bool strong) {
    V on = vandq_u8(active(p1, p0, q0, q1, e), vcgtq_u8(expand(e.bs), vdupq_n_u8(0))); if (!vmaxvq_u8(on)) return;
    if (strong) { Wide P1 = wide(p1), P0 = wide(p0), Q0 = wide(q0), Q1 = wide(q1); p0 = vbslq_u8(on, round2(P1 + P1 + P0 + Q1), p0); q0 = vbslq_u8(on, round2(Q1 + Q1 + Q0 + P1), q0); return; }
    uint8_t t[4]; for (int i = 0; i < 4; i++) t[i] = e.bs[i] ? uint8_t(e.tc0[e.bs[i] - 1] + 1) : 0; move_pair(p1, p0, q0, q1, expand(t), on);
}
// 16 rows of 8 bytes <-> 8 vectors of 16
inline void step(V *r, int gap, int bits) {
    for (int i = 0; i < 8; i++) if (!(i & gap)) {
        V a = r[i], b = r[i + gap];
        if (bits == 8) { r[i] = vtrn1q_u8(a, b); r[i + gap] = vtrn2q_u8(a, b); }
        else if (bits == 16) { r[i] = vreinterpretq_u8_u16(vtrn1q_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b))); r[i + gap] = vreinterpretq_u8_u16(vtrn2q_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b))); }
        else { r[i] = vreinterpretq_u8_u32(vtrn1q_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b))); r[i + gap] = vreinterpretq_u8_u32(vtrn2q_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b))); }
    }
}
inline void transpose(V *r) { step(r, 1, 8); step(r, 2, 16); step(r, 4, 32); }
void luma_vertical(uint8_t *q, int st, const Edge &e, bool strong) {
    V r[8]; for (int i = 0; i < 8; i++) r[i] = vcombine_u8(vld1_u8(q - 4 + i * st), vld1_u8(q - 4 + (i + 8) * st));
    transpose(r); if (strong) luma_strong(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], e); else luma_normal(r[1], r[2], r[3], r[4], r[5], r[6], e); transpose(r);
    for (int i = 0; i < 8; i++) { vst1_u8(q - 4 + i * st, vget_low_u8(r[i])); vst1_u8(q - 4 + (i + 8) * st, vget_high_u8(r[i])); }
}
void luma_horizontal(uint8_t *q, int st, const Edge &e, bool strong) {
    V p3 = vld1q_u8(q - 4 * st), p2 = vld1q_u8(q - 3 * st), p1 = vld1q_u8(q - 2 * st), p0 = vld1q_u8(q - st), q0 = vld1q_u8(q), q1 = vld1q_u8(q + st), q2 = vld1q_u8(q + 2 * st), q3 = vld1q_u8(q + 3 * st);
    if (strong) { luma_strong(p3, p2, p1, p0, q0, q1, q2, q3, e); vst1q_u8(q - 3 * st, p2); vst1q_u8(q + 2 * st, q2); } else luma_normal(p2, p1, p0, q0, q1, q2, e);
    vst1q_u8(q - 2 * st, p1); vst1q_u8(q - st, p0); vst1q_u8(q, q0); vst1q_u8(q + st, q1);
}
void chroma_vertical(uint8_t *q, int st, const Edge &e, bool strong) { // 8 rows of UV pairs: columns become vectors of 8 pairs
    uint16x8_t r[4]; uint16_t col[4][8];
    for (int y = 0; y < 8; y++) { uint16_t t[4]; memcpy(t, q - 4 + y * st, 8); for (int x = 0; x < 4; x++) col[x][y] = t[x]; }
    for (int x = 0; x < 4; x++) r[x] = vld1q_u16(col[x]);
    V p1 = vreinterpretq_u8_u16(r[0]), p0 = vreinterpretq_u8_u16(r[1]), q0 = vreinterpretq_u8_u16(r[2]), q1 = vreinterpretq_u8_u16(r[3]);
    chroma(p1, p0, q0, q1, e, strong); vst1q_u16(col[1], vreinterpretq_u16_u8(p0)); vst1q_u16(col[2], vreinterpretq_u16_u8(q0));
    for (int y = 0; y < 8; y++) { uint16_t t[2] = {col[1][y], col[2][y]}; memcpy(q - 2 + y * st, t, 4); }
}
void chroma_horizontal(uint8_t *q, int st, const Edge &e, bool strong) {
    V p1 = vld1q_u8(q - 2 * st), p0 = vld1q_u8(q - st), q0 = vld1q_u8(q), q1 = vld1q_u8(q + st); chroma(p1, p0, q0, q1, e, strong); vst1q_u8(q - st, p0); vst1q_u8(q, q0);
}
}
void deblock_picture(uint8_t *pic, const Macroblock *mbs, int mbw, int mbh, const int *chroma_qp) {
    const int st = mbw * 16;
    for (int my = 0; my < mbh; my++) for (int mx = 0; mx < mbw; mx++) {
        const Macroblock &m = mbs[my * mbw + mx]; uint8_t *l = pic + my * 16 * st + mx * 16, *c = pic + st * mbh * 16 + my * 8 * st + mx * 16; bool intra = m.type == MB_INTRA16;
        for (int dir = 0; dir < 2; dir++) {
            bool has = dir ? my > 0 : mx > 0; const Macroblock &nb = has ? *(&m - (dir ? mbw : 1)) : m;
            bool moved = std::abs(m.mvx - nb.mvx) >= 4 || std::abs(m.mvy - nb.mvy) >= 4, any_intra = intra || nb.type == MB_INTRA16;
            for (int e = has ? 0 : 1; e < 4; e++) {
                if (e ? !intra && !m.nonzero : !any_intra && !moved && !m.nonzero && !nb.nonzero) { if (e) break; continue; }
                uint8_t bs[4]; int sum = 0;
                for (int k = 0; k < 4; k++) {
                    int b = dir ? e * 4 + k : k * 4 + e, nbk = e ? b - (dir ? 4 : 1) : dir ? 12 + k : k * 4 + 3;
                    bs[k] = (e ? intra : any_intra) ? (e ? 3 : 4) : ((m.nonzero >> b) | ((e ? m.nonzero : nb.nonzero) >> nbk)) & 1 ? 2 : !e && moved; sum += bs[k];
                }
                if (!sum) continue;
                int a = e ? m.qp : (m.qp + nb.qp + 1) >> 1, b = e ? chroma_qp[m.qp] : (chroma_qp[m.qp] + chroma_qp[nb.qp] + 1) >> 1;
                Edge luma = {{}, ALPHA[a], BETA[a], TC0[a]}, chr = {{}, ALPHA[b], BETA[b], TC0[b]};
                memcpy(luma.bs, bs, 4); memcpy(chr.bs, bs, 4); bool strong = bs[0] == 4;
                if (dir) luma_horizontal(l + e * 4 * st, st, luma, strong); else luma_vertical(l + e * 4, st, luma, strong);
                if (!(e & 1)) { if (dir) chroma_horizontal(c + e * 2 * st, st, chr, strong); else chroma_vertical(c + e * 4, st, chr, strong); }
            }
        }
    }
}
