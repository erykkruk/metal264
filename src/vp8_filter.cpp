// The normal loop filter of VP8 (RFC 6386, 15.3), sixteen samples of an edge at a time. Every macroblock reads what the
// one before it wrote, so the order of the bitstream is the only order. SPDX-License-Identifier: MIT
#include "vp8.h"
#include <algorithm>
#include <cstring>
namespace {
// Vectors of the compiler, so that the same code runs on ARM and x86.
typedef uint8_t U8 __attribute__((vector_size(16))); typedef int16_t S16 __attribute__((vector_size(32))); typedef uint16_t U16 __attribute__((vector_size(16)));
struct Limits { int interior, edge_mb, edge_sub, variance; };
inline S16 wide(const U8 &v) { return __builtin_convertvector(v, S16); }
inline U8 narrow(const S16 &v) { return __builtin_convertvector(v, U8); }
inline S16 pick(const S16 &mask, const S16 &a, const S16 &b) { return (mask & a) | (~mask & b); }
inline S16 least(const S16 &a, const S16 &b) { return pick(a < b, a, b); }
inline S16 most(const S16 &a, const S16 &b) { return pick(a > b, a, b); }
inline S16 c(const S16 &v) { return most(least(v, S16{} + 127), S16{} - 128); } // the clamp of the specification
inline bool none(const S16 &v) { uint64_t w[4]; memcpy(w, &v, sizeof w); return !(w[0] | w[1] | w[2] | w[3]); }
inline S16 splat(int v) { int16_t w = int16_t(v); return S16{} + w; } // in two steps: gcc refuses a wider scalar next to a vector
inline S16 distance(const S16 &a, const S16 &b) { S16 d = a - b; return most(d, -d); }
// p[0..7] = p3 p2 p1 p0 q0 q1 q2 q3
void filter(U8 *p, const Limits &l, bool whole) {
    S16 v[8]; for (int i = 0; i < 8; i++) v[i] = wide(p[i]);
    S16 rough = most(distance(v[2], v[3]), distance(v[5], v[4])), inner = most(rough, most(most(distance(v[0], v[1]), distance(v[1], v[2])), most(distance(v[7], v[6]), distance(v[6], v[5]))));
    S16 on = (distance(v[3], v[4]) * 2 + (distance(v[2], v[5]) >> 1) <= splat(whole ? l.edge_mb : l.edge_sub)) & (inner <= splat(l.interior)); if (none(on)) return;
    S16 varies = rough > splat(l.variance); for (S16 &x : v) x -= 128; S16 p2 = v[1], p1 = v[2], p0 = v[3], q0 = v[4], q1 = v[5], q2 = v[6];
    S16 outer = c(p1 - q1), full = c(outer + 3 * (q0 - p0)); // with the outer taps
    auto simple = [&](const S16 &a, S16 &np, S16 &nq) { S16 f = c(a + 4) >> 3; np = c(p0 + (c(a + 3) >> 3)); nq = c(q0 - f); return f; };
    S16 np0, nq0, np1 = p1, nq1 = q1, np2 = p2, nq2 = q2;
    if (whole) {
        S16 sp, sq; simple(full, sp, sq); S16 a = c((27 * full + 63) >> 7), b = c((18 * full + 63) >> 7), d = c((9 * full + 63) >> 7);
        np0 = pick(varies, sp, c(p0 + a)); nq0 = pick(varies, sq, c(q0 - a)); np1 = pick(varies, p1, c(p1 + b)); nq1 = pick(varies, q1, c(q1 - b)); np2 = pick(varies, p2, c(p2 + d)); nq2 = pick(varies, q2, c(q2 - d));
    } else {
        S16 a = simple(pick(varies, full, c(3 * (q0 - p0))), np0, nq0); a = (a + 1) >> 1; np1 = pick(varies, p1, c(p1 + a)); nq1 = pick(varies, q1, c(q1 - a));
    }
    p[1] = narrow(pick(on, np2, p2) + 128); p[2] = narrow(pick(on, np1, p1) + 128); p[3] = narrow(pick(on, np0, p0) + 128); p[4] = narrow(pick(on, nq0, q0) + 128); p[5] = narrow(pick(on, nq1, q1) + 128); p[6] = narrow(pick(on, nq2, q2) + 128);
}
void horizontal(uint8_t *at, int stride, const Limits &l, bool whole) { U8 p[8]; for (int i = 0; i < 8; i++) memcpy(&p[i], at + (i - 4) * stride, 16); filter(p, l, whole); for (int i = 1; i < 7; i++) memcpy(at + (i - 4) * stride, &p[i], 16); }
void vertical_luma(uint8_t *at, int stride, const Limits &l, bool whole) {
    U8 p[8]; for (int y = 0; y < 16; y++) for (int i = 0; i < 8; i++) p[i][y] = at[y * stride + i - 4];
    filter(p, l, whole); for (int y = 0; y < 16; y++) for (int i = 1; i < 7; i++) at[y * stride + i - 4] = p[i][y];
}
void vertical_chroma(uint8_t *at, int stride, const Limits &l, bool whole) { // both planes: every sample is a pair of bytes
    U16 p[8]; for (int y = 0; y < 8; y++) { uint16_t row[8]; memcpy(row, at + y * stride - 8, 16); for (int i = 0; i < 8; i++) p[i][y] = row[i]; }
    U8 b[8]; memcpy(b, p, sizeof b); filter(b, l, whole); memcpy(p, b, sizeof b); for (int y = 0; y < 8; y++) { uint16_t row[8]; for (int i = 0; i < 8; i++) row[i] = p[i][y]; memcpy(at + y * stride - 8, row, 16); }
}
}
void filter_vp8(uint8_t *rec, const Macroblock *mbs, int frame_qp, int mbw, int mbh, bool key) {
    int st = mbw * 16; uint8_t *uv = rec + st * mbh * 16;
    for (int y = 0; y < mbh; y++) for (int x = 0; x < mbw; x++) {
        const Macroblock &m = mbs[y * mbw + x]; int level = Vp8::filter_level(frame_qp, m); if (!level) continue;
        int interior = std::max(1, level); Limits l = {interior, (level + 2) * 2 + interior, level * 2 + interior, level >= 40 ? (key ? 2 : 3) : level >= 20 ? (key ? 1 : 2) : level >= 15 ? 1 : 0}; // 15.4 with sharpness 0
        uint8_t *a = rec + y * 16 * st + x * 16, *b = uv + y * 8 * st + x * 16; bool inside = m.type == MB_INTRA4 || m.nonzero || m.modes[0];
        if (x) { vertical_luma(a, st, l, true); vertical_chroma(b, st, l, true); }
        if (inside) { for (int i = 4; i < 16; i += 4) vertical_luma(a + i, st, l, false); vertical_chroma(b + 8, st, l, false); }
        if (y) { horizontal(a, st, l, true); horizontal(b, st, l, true); }
        if (inside) { for (int i = 4; i < 16; i += 4) horizontal(a + i * st, st, l, false); horizontal(b + 4 * st, st, l, false); }
    }
}
