// SPDX-License-Identifier: MIT
#include "hevc_intra.h"
#include "hevc_common.h"
#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
namespace {
const double INTRA_ROUND = 0.42; // the rounding offset of quantization
const double LAMBDA = 0.5, BITS_ONE = 3.5, BITS_MORE = 4.5, BITS_FAR = 1, BITS_GROUP = 1.5, BITS_BLOCK = 2; // for the choice between coding and dropping, as on the GPU
const double SIDE_BITS_16 = 6, SIDE_BITS_8 = 7, SIDE_BITS_4 = 22; // what direction, split and coded flags cost, for the choice of sizes
struct Plane { uint8_t *rec; const uint8_t *src; int stride, px, unit; }; // px: distance of two samples of the plane; unit: samples in 4 luma samples
struct Block { int ctbx, ctby, qx, qy, n; }; // position in 4x4 luma blocks inside the CTB, size in samples of its plane

struct Prices { // of levels, looked up instead of computed
    float lambda[52], more[64], first[3][16][16];
    Prices() {
        for (int q = 0; q < 52; q++) lambda[q] = float(LAMBDA * std::exp2((q - 12) / 3.0)); for (int l = 0; l < 64; l++) more[l] = l > 1 ? float(BITS_MORE - BITS_ONE + 2 * std::log2(l)) : 0;
        for (int s = 0; s < 3; s++) for (int v = 0; v < 16; v++) for (int k = 0; k < 16; k++) first[s][v][k] = float(BITS_ONE + BITS_FAR * (k + v) / (4 << s));
    }
} const PRICES;
// ---- Transforms over whole rows: V is a row of N 32-bit values, and the symmetry of the matrix is taken out. ----
typedef int32_t V4 __attribute__((vector_size(16))); typedef int32_t V8 __attribute__((vector_size(32))); typedef int32_t V16 __attribute__((vector_size(64)));
template <int N> struct Row; template <> struct Row<4> { typedef V4 V; }; template <> struct Row<8> { typedef V8 V; }; template <> struct Row<16> { typedef V16 V; };
template <class V> inline void forward(V *x, int n) {
    if (n == 4) { V a = x[0] + x[3], b = x[1] + x[2], c = x[0] - x[3], d = x[1] - x[2]; x[0] = 64 * (a + b); x[2] = 64 * (a - b); x[1] = 83 * c + 36 * d; x[3] = 36 * c - 83 * d; return; }
    V e[8], o[8]; int half = n / 2, step = 16 / n; for (int i = 0; i < half; i++) { e[i] = x[i] + x[n - 1 - i]; o[i] = x[i] - x[n - 1 - i]; }
    forward(e, half); for (int k = 0; k < half; k++) { const int16_t *m = DCT16[(2 * k + 1) * step]; V s = m[0] * o[0]; for (int i = 1; i < half; i++) s += m[i] * o[i]; x[2 * k] = e[k]; x[2 * k + 1] = s; }
}
template <class V> inline void inverse(V *x, int n, int used) { // `used`: rows from here on are zero
    if (n == 4) { V a = 64 * (x[0] + x[2]), b = 64 * (x[0] - x[2]), c = 83 * x[1] + 36 * x[3], d = 36 * x[1] - 83 * x[3]; x[0] = a + c; x[1] = b + d; x[2] = b - d; x[3] = a - c; return; }
    V e[8], o[8]; int half = n / 2, step = 16 / n; for (int i = 0; i < half; i++) { e[i] = x[2 * i]; o[i] = DCT16[step][i] * x[1]; for (int k = 1; 2 * k + 1 < used; k++) o[i] += DCT16[(2 * k + 1) * step][i] * x[2 * k + 1]; }
    inverse(e, half, (used + 1) / 2); for (int i = 0; i < half; i++) { x[i] = e[i] + o[i]; x[n - 1 - i] = e[i] - o[i]; }
}
inline void forward_sine(V4 *x) { V4 y[4]; for (int k = 0; k < 4; k++) y[k] = DST4[k][0] * x[0] + DST4[k][1] * x[1] + DST4[k][2] * x[2] + DST4[k][3] * x[3]; std::copy(y, y + 4, x); }
inline void inverse_sine(V4 *x) { V4 y[4]; for (int i = 0; i < 4; i++) y[i] = DST4[0][i] * x[0] + DST4[1][i] * x[1] + DST4[2][i] * x[2] + DST4[3][i] * x[3]; std::copy(y, y + 4, x); }
template <class V> inline void forward_sine(V *) {} template <class V> inline void inverse_sine(V *) {}
template <class V> inline void transpose(V *x, int n) {
    int32x4_t *p = (int32x4_t *)x; int w = n / 4; auto turn = [](int32x4_t *m) {
        int32x4x2_t a = vtrnq_s32(m[0], m[1]), b = vtrnq_s32(m[2], m[3]); m[0] = vcombine_s32(vget_low_s32(a.val[0]), vget_low_s32(b.val[0])); m[1] = vcombine_s32(vget_low_s32(a.val[1]), vget_low_s32(b.val[1])); m[2] = vcombine_s32(vget_high_s32(a.val[0]), vget_high_s32(b.val[0])); m[3] = vcombine_s32(vget_high_s32(a.val[1]), vget_high_s32(b.val[1])); };
    for (int by = 0; by < w; by++) for (int bx = by; bx < w; bx++) {
        int32x4_t a[4], b[4]; for (int i = 0; i < 4; i++) { a[i] = p[(by * 4 + i) * w + bx]; b[i] = p[(bx * 4 + i) * w + by]; }
        turn(a); turn(b); for (int i = 0; i < 4; i++) { p[(by * 4 + i) * w + bx] = b[i]; p[(bx * 4 + i) * w + by] = a[i]; }
    }
}
template <class V> inline V limited(V v) { return __builtin_elementwise_max(__builtin_elementwise_min(v, V{} + 32767), V{} - 32768); }
// Transform, quantize, reconstruct. Returns whether any level is left; `res` becomes the decoded residual. Strides: 16.
template <int N> bool code(int16_t *res, int16_t *levels, int stride, int qp, bool sine) {
    typedef typename Row<N>::V V; typedef int16_t S __attribute__((vector_size(N * 2))); typedef uint32_t U __attribute__((vector_size(N * 4)));
    const int log2n = N == 16 ? 4 : N == 8 ? 3 : 2, qbits = 21 - log2n + qp / 6, s1 = log2n - 1, s2 = log2n + 6; V x[N];
    for (int y = 0; y < N; y++) { S r; memcpy(&r, res + y * 16, sizeof r); x[y] = __builtin_convertvector(r, V); }
    if (sine) forward_sine(x); else forward(x, N);
    for (V &v : x) v = (v + (1 << s1 >> 1)) >> s1;
    transpose(x, N); if (sine) forward_sine(x); else forward(x, N);
    for (V &v : x) v = (v + (1 << s2 >> 1)) >> s2;
    transpose(x, N); const int scale = HEVC_QUANT[qp % 6], mul = HEVC_DEQUANT[qp % 6] << (qp / 6); const uint32_t offset = uint32_t(double(uint64_t(1) << qbits) * INTRA_ROUND); int rows = 0;
    V l[N]; typedef float F __attribute__((vector_size(N * 4))); const float step = float(mul) / float(1 << s1); const float lambda = PRICES.lambda[qp] * float(1 << (14 - 2 * log2n)); float total_won = 0, total_paid = float(BITS_BLOCK); bool any = false;
    for (int gy = 0; gy < N; gy += 4) {
        F won = {}, paid = {}; V present = {};
        for (int v = gy; v < gy + 4; v++) {
            V sign = x[v] >> 31, a = (x[v] ^ sign) - sign; U q = (__builtin_convertvector(a, U) * uint32_t(scale) + offset) >> qbits; l[v] = __builtin_convertvector(q, V); V there = l[v] > 0; if (!__builtin_reduce_or(there)) continue;
            present |= there; F back = __builtin_convertvector(l[v], F) * step; won += back * (2 * __builtin_convertvector(a, F) - back); // what a level takes away from the squared error
            F bits; memcpy(&bits, PRICES.first[log2n - 2][v], sizeof bits); paid += (F)((V)bits & there);
            if (__builtin_reduce_or(l[v] > 1)) for (int k = 0; k < N; k++) if (l[v][k] > 1) paid[k] += PRICES.more[std::min(l[v][k], 63)];
        }
        if (!__builtin_reduce_or(present)) continue;
        V stay = {};
        for (int gx = 0; gx < N; gx += 4) {
            if (!(present[gx] | present[gx + 1] | present[gx + 2] | present[gx + 3])) continue;
            float w = won[gx] + won[gx + 1] + won[gx + 2] + won[gx + 3], b = paid[gx] + paid[gx + 1] + paid[gx + 2] + paid[gx + 3] + float(BITS_GROUP);
            if (w >= lambda * b) { total_won += w; total_paid += b; any = true; for (int k = gx; k < gx + 4; k++) stay[k] = -1; }
        }
        for (int v = gy; v < gy + 4; v++) l[v] &= stay;
    }
    if (!any || total_won < lambda * total_paid) return false;
    for (int v = 0; v < N; v++) {
        V sign = x[v] >> 31, lv = (l[v] ^ sign) - sign;
        S out = __builtin_convertvector(lv, S); memcpy(levels + v * stride, &out, sizeof out); if (__builtin_reduce_or(lv)) rows = v + 1; x[v] = limited<V>((lv * mul + (1 << s1 >> 1)) >> s1);
    }
    if (!rows) return false;
    if (sine) inverse_sine(x); else inverse(x, N, rows);
    for (V &v : x) v = limited<V>((v + 64) >> 7);
    transpose(x, N); if (sine) inverse_sine(x); else inverse(x, N, N);
    transpose(x, N); for (int y = 0; y < N; y++) { S r = __builtin_convertvector((x[y] + 2048) >> 12, S); memcpy(res + y * 16, &r, sizeof r); }
    return true;
}
bool code_block(int n, int16_t *res, int16_t *levels, int stride, int qp, bool sine) { return n == 16 ? code<16>(res, levels, stride, qp, false) : n == 8 ? code<8>(res, levels, stride, qp, false) : code<4>(res, levels, stride, qp, sine); }

// The neighbours of a block in one line, missing ones filled in as 8.4.4.2.2 says.
inline void read_row(const uint8_t *at, int px, int count, int16_t *out) { // count is a multiple of 2; 4 or more are read at a time where that is safe
    int i = 0; if (px == 1) for (; i + 8 <= count; i += 8) vst1q_s16(out + i, vreinterpretq_s16_u16(vmovl_u8(vld1_u8(at + i)))); else for (; i + 8 <= count; i += 8) vst1q_s16(out + i, vreinterpretq_s16_u16(vandq_u16(vld1q_u16((const uint16_t *)(at + i * 2)), vdupq_n_u16(255))));
    for (; i < count; i++) out[i] = at[i * px];
}
void neighbours(const Plane &p, const Block &b, int mbw, int mbh, int16_t *e) {
    const uint8_t *at = p.rec + (b.ctby * 4 + b.qy) * p.unit * p.stride + (b.ctbx * 4 + b.qx) * p.unit * p.px; int n = b.n, units = 2 * n / p.unit;
    auto there = [&](int ux, int uy) { int x = b.ctbx * 4 + ux, y = b.ctby * 4 + uy; return x >= 0 && y >= 0 && x < mbw * 4 && y < mbh * 4 && decoded_before(ux, uy, b.qx, b.qy); };
    // Availability ends once on each side, so count from the corner outwards.
    int left = 0, above = 0; while (left < units && there(b.qx - 1, b.qy + left)) left++; while (above < units && there(b.qx + above, b.qy - 1)) above++;
    bool corner = there(b.qx - 1, b.qy - 1); left *= p.unit; above *= p.unit; int16_t *mid = e + 2 * n, *top = mid + 1;
    if (!left && !above && !corner) { std::fill(e, e + 4 * n + 1, int16_t(128)); return; }
    const uint8_t *l = at - p.px; for (int i = 0; i < left; i++, l += p.stride) mid[-1 - i] = *l;
    if (corner) *mid = at[-p.stride - p.px]; read_row(at - p.stride, p.px, above, top);
    if (!left) { int16_t v = corner ? *mid : top[0]; std::fill(e, mid, v); if (!corner) *mid = v; } else { std::fill(e, mid - left, mid[-left]); if (!corner) *mid = mid[-1]; }
    std::fill(top + above, top + 2 * n, above ? top[above - 1] : *mid);
}
// Sum of absolute Hadamard coefficients in units of a pixel difference, in 8x8 (or 4x4) pieces.
int hadamard_4(const int16_t *d) {
    int16x4_t r[4]; for (int i = 0; i < 4; i++) r[i] = vld1_s16(d + i * 16);
    for (int pass = 0; pass < 2; pass++) {
        int16x4_t a = vadd_s16(r[0], r[1]), b = vsub_s16(r[0], r[1]), c = vadd_s16(r[2], r[3]), e = vsub_s16(r[2], r[3]); r[0] = vadd_s16(a, c); r[1] = vadd_s16(b, e); r[2] = vsub_s16(a, c); r[3] = vsub_s16(b, e);
        int16x4x2_t t = vtrn_s16(r[0], r[1]), u = vtrn_s16(r[2], r[3]); int32x2x2_t v = vtrn_s32(vreinterpret_s32_s16(t.val[0]), vreinterpret_s32_s16(u.val[0])), w = vtrn_s32(vreinterpret_s32_s16(t.val[1]), vreinterpret_s32_s16(u.val[1]));
        r[0] = vreinterpret_s16_s32(v.val[0]); r[1] = vreinterpret_s16_s32(w.val[0]); r[2] = vreinterpret_s16_s32(v.val[1]); r[3] = vreinterpret_s16_s32(w.val[1]);
    }
    return (vaddlv_s16(vabs_s16(r[0])) + vaddlv_s16(vabs_s16(r[1])) + vaddlv_s16(vabs_s16(r[2])) + vaddlv_s16(vabs_s16(r[3]))) / 2;
}
int hadamard_8(const int16_t *d) {
    int16x8_t r[8]; for (int i = 0; i < 8; i++) r[i] = vld1q_s16(d + i * 16);
    for (int pass = 0; pass < 2; pass++) {
        for (int half = 4; half; half /= 2) for (int g = 0; g < 8; g += half * 2) for (int i = g; i < g + half; i++) { int16x8_t a = r[i], b = r[i + half]; r[i] = vaddq_s16(a, b); r[i + half] = vsubq_s16(a, b); }
        if (pass) break;
        int16x8_t t[8]; for (int i = 0; i < 8; i += 2) { t[i] = vtrn1q_s16(r[i], r[i + 1]); t[i + 1] = vtrn2q_s16(r[i], r[i + 1]); }
        int32x4_t u[8]; for (int i = 0; i < 8; i += 4) for (int k = 0; k < 2; k++) { int32x4_t a = vreinterpretq_s32_s16(t[i + k]), b = vreinterpretq_s32_s16(t[i + k + 2]); u[i + k] = vtrn1q_s32(a, b); u[i + k + 2] = vtrn2q_s32(a, b); }
        for (int i = 0; i < 4; i++) { int64x2_t a = vreinterpretq_s64_s32(u[i]), b = vreinterpretq_s64_s32(u[i + 4]); r[i] = vreinterpretq_s16_s64(vtrn1q_s64(a, b)); r[i + 4] = vreinterpretq_s16_s64(vtrn2q_s64(a, b)); }
    }
    int s = 0; for (auto &v : r) s += int(vaddlvq_s16(vabsq_s16(v))); return s / 4;
}
// The same prediction as intra_predict, a vector at a time. The directions that go across come out transposed
// (`turned`), which is all the comparison of candidates needs.
struct Line { int16_t e[65], smooth[65]; };
bool predict(const Line &line, int mode, int n, bool luma, int16_t *out) {
    const int16_t *e = luma && intra_smooths(mode, n) ? line.smooth : line.e, *top = e + 2 * n + 1; if (mode < 2) { intra_predict(e, mode, n, luma, out); return false; }
    bool vertical = mode >= 18; int angle = INTRA_ANGLE[mode], last = (n * angle) >> 5; int16_t space[16 + 1 + 32 + 8], *ref = space + 16;
    if (vertical) memcpy(ref, top - 1, size_t(angle < 0 ? n + 1 : 2 * n + 1) * 2); else for (int i = 0, k = angle < 0 ? n : 2 * n; i <= k; i++) ref[i] = e[2 * n - i];
    if (last < -1) { int inv = INTRA_INVERSE[mode - 11], side = vertical ? 1 : -1; for (int i = last; i < 0; i++) ref[i] = e[2 * n - side * ((i * inv + 128) >> 8)]; }
    for (int a = 0; a < n; a++) {
        int at = (a + 1) * angle, f = at & 31; const int16_t *r = ref + (at >> 5) + 1; int16_t *o = out + a * 16;
        if (n == 4) vst1_s16(o, vrshr_n_s16(vmla_n_s16(vmul_n_s16(vld1_s16(r), int16_t(32 - f)), vld1_s16(r + 1), int16_t(f)), 5));
        else for (int b = 0; b < n; b += 8) vst1q_s16(o + b, vrshrq_n_s16(vmlaq_n_s16(vmulq_n_s16(vld1q_s16(r + b), int16_t(32 - f)), vld1q_s16(r + b + 1), int16_t(f)), 5));
    }
    if (!angle && luma) for (int i = 0, side = vertical ? 1 : -1; i < n; i++) out[i * 16] = int16_t(clip_pixel(ref[1] + ((e[2 * n - side * (i + 1)] - e[2 * n]) >> 1)));
    return !vertical;
}
void turn(int16_t *m, int n) { // transposes an n x n block in place
    for (int by = 0; by < n; by += 4) for (int bx = by; bx < n; bx += 4) {
        auto load = [&](int y, int x) { int16x4x4_t v; for (int i = 0; i < 4; i++) v.val[i] = vld1_s16(m + (y + i) * 16 + x); int16x4x2_t a = vtrn_s16(v.val[0], v.val[1]), b = vtrn_s16(v.val[2], v.val[3]); int32x2x2_t c = vtrn_s32(vreinterpret_s32_s16(a.val[0]), vreinterpret_s32_s16(b.val[0])), d = vtrn_s32(vreinterpret_s32_s16(a.val[1]), vreinterpret_s32_s16(b.val[1]));
            v.val[0] = vreinterpret_s16_s32(c.val[0]); v.val[1] = vreinterpret_s16_s32(d.val[0]); v.val[2] = vreinterpret_s16_s32(c.val[1]); v.val[3] = vreinterpret_s16_s32(d.val[1]); return v; };
        int16x4x4_t a = load(by, bx), b = load(bx, by); for (int i = 0; i < 4; i++) { vst1_s16(m + (bx + i) * 16 + by, a.val[i]); vst1_s16(m + (by + i) * 16 + bx, b.val[i]); }
    }
}
void subtract(const int16_t *a, const int16_t *b, int n, int16_t *out) { if (n == 4) for (int y = 0; y < 4; y++) vst1_s16(out + y * 16, vsub_s16(vld1_s16(a + y * 16), vld1_s16(b + y * 16))); else for (int y = 0; y < n; y++) for (int x = 0; x < n; x += 8) vst1q_s16(out + y * 16 + x, vsubq_s16(vld1q_s16(a + y * 16 + x), vld1q_s16(b + y * 16 + x))); }
const double BITS_PREDICTED = 2, BITS_OTHER = 5.5;
// The GPU looked at the source; here the real neighbours are known, so the likely directions are compared once more.
int refine(const Line &line, const int16_t *source, int n, int guess, const int *likely, float lambda) {
    int16_t turned[256], pred[256], d[256]; bool have_turned = false; float best = 1e30f; int mode = guess; uint64_t tried = 0;
    auto test = [&](int m) {
        if (m >= INTRA_MODES || tried >> m & 1) return; tried |= uint64_t(1) << m; const int16_t *s = source;
        if (predict(line, m, n, true, pred)) { if (!have_turned) { for (int y = 0; y < n; y++) memcpy(turned + y * 16, source + y * 16, size_t(n) * 2); turn(turned, n); have_turned = true; } s = turned; }
        subtract(s, pred, n, d); int c = 0; if (n == 4) c = hadamard_4(d); else for (int y = 0; y < n; y += 8) for (int x = 0; x < n; x += 8) c += hadamard_8(d + y * 16 + x);
        float cost = float(c) + lambda * float(m == likely[0] || m == likely[1] || m == likely[2] ? BITS_PREDICTED : BITS_OTHER); if (cost < best) { best = cost; mode = m; }
    };
    test(guess); for (int i = 0; i < 3; i++) test(likely[i]); if (guess >= 2) { if (guess > 2) test(guess - 1); test(guess + 1); } return mode;
}
// Predicts, codes and reconstructs one block. For luma, `likely` asks for the comparison above and `mode` is changed to its winner.
bool block(const Plane &p, const Block &b, int mbw, int mbh, int &mode, const int *likely, float lambda, int16_t *levels, int stride, int qp) {
    bool luma = likely != nullptr; int n = b.n, o = (b.ctby * 4 + b.qy) * p.unit * p.stride + (b.ctbx * 4 + b.qx) * p.unit * p.px; const uint8_t *s = p.src + o; uint8_t *d = p.rec + o; int16_t source[256], pred[256], res[256]; Line line;
    neighbours(p, b, mbw, mbh, line.e); for (int y = 0; y < n; y++) read_row(s + y * p.stride, p.px, n, source + y * 16);
    if (luma) { if (n > 4) intra_smooth(line.e, line.smooth, n); mode = refine(line, source, n, mode, likely, lambda); }
    if (predict(line, mode, n, luma, pred)) turn(pred, n);
    subtract(source, pred, n, res); bool coded = code_block(n, res, levels, stride, qp, luma && n == 4);
    for (int y = 0; y < n; y++) for (int x = 0; x < n; x += 4) {
        int16x4_t v = vld1_s16(pred + y * 16 + x); if (coded) v = vadd_s16(v, vld1_s16(res + y * 16 + x)); uint8x8_t u = vqmovun_s16(vcombine_s16(v, v)); uint8_t *w = d + y * p.stride + x * p.px;
        if (p.px == 1) vst1_lane_u32((uint32_t *)w, vreinterpret_u32_u8(u), 0); else { w[0] = vget_lane_u8(u, 0); w[2] = vget_lane_u8(u, 1); w[4] = vget_lane_u8(u, 2); w[6] = vget_lane_u8(u, 3); }
    }
    return coded;
}
}
void reconstruct_hevc_intra(const uint8_t *src, uint8_t *rec, Macroblock *mbs, HevcIntra *intra, int16_t *coefs, const uint32_t *choice, int mbw, int mbh) {
    int st = mbw * 16, luma = st * mbh * 16; Plane y{rec, src, st, 1, 4}, cb{rec + luma, src + luma, st, 2, 2}, cr{rec + luma + 1, src + luma + 1, st, 2, 2}; double lambda[52]; for (int q = 0; q < 52; q++) lambda[q] = std::exp2((q - 12) / 6.0);
    std::vector<uint8_t> map(size_t(mbw * 4 * mbh * 4)); const int row = mbw * 4;
    for (int mb = 0; mb < mbw * mbh; mb++) {
        Macroblock &m = mbs[mb]; HevcIntra &c = intra[mb]; const uint32_t *pick = choice + mb * CHOICES_PER_CTB; int16_t *k = coefs + mb * COEF_PER_MB; int qp = m.qp, qpc = HEVC_CHROMA_QP[qp], X = mb % mbw, Y = mb / mbw; double l = lambda[qp];
        m.type = MB_INTRA16; m.nonzero = 0; m.modes[0] = 0; c = {}; double parts = l;
        for (int q = 0; q < 4; q++) {
            int first = (q >> 1) * 8 + (q & 1) * 2; double small = SIDE_BITS_4 * l, whole = double(pick[CHOICE_8 + q] >> 6) + SIDE_BITS_8 * l; for (int i : {0, 1, 4, 5}) small += double(pick[CHOICE_4 + first + i] >> 6);
            if (small < whole) c.quarters |= uint8_t(1 << q);
            parts += std::min(small, whole);
        }
        c.split = parts < double(pick[CHOICE_16] >> 6) + SIDE_BITS_16 * l; if (!c.split) c.quarters = 0;
        for (int b = 0; b < 16; b++) { int q = (b >> 3) * 2 + ((b & 3) >> 1); c.modes[b] = uint8_t((!c.split ? pick[CHOICE_16] : c.quarters >> q & 1 ? pick[CHOICE_4 + b] : pick[CHOICE_8 + q]) & 63); }
        auto chroma = [&](int qx, int qy, int n, int bits) {
            int o = qy * 2 * 8 + qx * 2, mode = c.modes[qy * 4 + qx]; if (block(cb, {X, Y, qx, qy, n}, mbw, mbh, mode, nullptr, 0, k + COEF_HEVC_CHROMA + o, 8, qpc)) m.modes[0] |= uint32_t(bits);
            if (block(cr, {X, Y, qx, qy, n}, mbw, mbh, mode, nullptr, 0, k + COEF_HEVC_CHROMA + 64 + o, 8, qpc)) m.modes[0] |= uint32_t(bits) << 4; };
        auto part = [&](int bx, int by, int n) { // luma: `n` samples each way at 4x4 block (bx, by)
            int px = X * 4 + bx, py = Y * 4 + by, likely[3], mode = c.modes[by * 4 + bx]; likely_modes(px ? map[size_t(py * row + px - 1)] : INTRA_DC, by ? map[size_t((py - 1) * row + px)] : INTRA_DC, likely); // above the CTB counts as DC
            if (block(y, {X, Y, bx, by, n}, mbw, mbh, mode, likely, float(l), k + by * 64 + bx * 4, 16, qp)) m.nonzero |= (n == 16 ? 0xffffu : n == 8 ? 0x33u : 1u) << (by * 4 + bx);
            for (int yy = 0; yy < n / 4; yy++) for (int xx = 0; xx < n / 4; xx++) c.modes[(by + yy) * 4 + bx + xx] = map[size_t((py + yy) * row + px + xx)] = uint8_t(mode); };
        if (!c.split) { part(0, 0, 16); chroma(0, 0, 8, 15); }
        else for (int q = 0; q < 4; q++) {
            int qx = (q & 1) * 2, qy = (q >> 1) * 2; if (c.quarters >> q & 1) for (int i = 0; i < 4; i++) part(qx + (i & 1), qy + (i >> 1), 4); else part(qx, qy, 8);
            chroma(qx, qy, 4, 1 << q);
        }
        m.mode = c.split;
    }
}
