// H.264 clauses 8.3 and 8.5 for I macroblocks. SPDX-License-Identifier: MIT
#include "intra.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
namespace {
const int QUANT[6][3] = {{13107,5243,8066},{11916,4660,7490},{10082,4194,6554},{9362,3647,5825},{8192,3355,5243},{7282,2893,4559}};
const int DEQUANT[6][3] = {{10,16,13},{11,18,14},{13,20,16},{14,23,18},{16,25,20},{18,29,23}};
const int POS_CLASS[16] = {0,2,0,2, 2,1,2,1, 0,2,0,2, 2,1,2,1};
const int ZIGZAG[16] = {0,1,4,8,5,2,3,6,9,12,13,10,7,11,14,15};
const uint8_t LUMA_ORDER[16] = {0,1,4,5,2,3,6,7,8,9,12,13,10,11,14,15};
const int MAX_LEVEL = 2000, MODE_BITS = 80;
inline uint8_t clip(int v) { return uint8_t(v < 0 ? 0 : v > 255 ? 255 : v); }

// Everything that depends on the quantizer, prepared once per value.
struct Quantizer {
    int forward[16], inverse[16], bits, round, lambda, dc_forward, dc_scale, shift;
    void set(int qp) {
        for (int i = 0; i < 16; i++) { forward[i] = QUANT[qp % 6][POS_CLASS[i]]; inverse[i] = DEQUANT[qp % 6][POS_CLASS[i]] << (qp / 6); }
        bits = 15 + qp / 6; round = (1 << bits) / 3; dc_forward = QUANT[qp % 6][0]; dc_scale = 16 * DEQUANT[qp % 6][0]; shift = qp / 6;
        lambda = std::max(1, int(std::lrint(std::exp2(float(qp - 12) / 6))));
    }
    int dc(int c) const { int l = std::min(int((int64_t(std::abs(c)) * dc_forward + (1 << (bits + 1)) / 3) >> (bits + 1)), MAX_LEVEL); return c < 0 ? -l : l; }
};
void forward4x4(int *m) {
    for (int i = 0; i < 4; i++) { int *r = m + i * 4, a = r[0] + r[3], b = r[1] + r[2], c = r[1] - r[2], d = r[0] - r[3]; r[0] = a + b; r[1] = 2 * d + c; r[2] = a - b; r[3] = d - 2 * c; }
    for (int i = 0; i < 4; i++) { int *r = m + i, a = r[0] + r[12], b = r[4] + r[8], c = r[4] - r[8], d = r[0] - r[12]; r[0] = a + b; r[4] = 2 * d + c; r[8] = a - b; r[12] = d - 2 * c; }
}
void inverse4x4(int *m) { // rows first: the order is normative because of the >> 1
    for (int i = 0; i < 4; i++) { int *r = m + i * 4, a = r[0] + r[2], b = r[0] - r[2], c = (r[1] >> 1) - r[3], d = r[1] + (r[3] >> 1); r[0] = a + d; r[1] = b + c; r[2] = b - c; r[3] = a - d; }
    for (int i = 0; i < 4; i++) { int *r = m + i, a = r[0] + r[8], b = r[0] - r[8], c = (r[4] >> 1) - r[12], d = r[4] + (r[12] >> 1); r[0] = (a + d + 32) >> 6; r[4] = (b + c + 32) >> 6; r[8] = (b - c + 32) >> 6; r[12] = (a - d + 32) >> 6; }
}
// Levels in raster order; returns whether any is nonzero.
bool quantize(const int *m, int *level, const Quantizer &q) {
    int any = 0; for (int i = 0; i < 16; i++) { int l = std::min(int((unsigned(std::abs(m[i])) * unsigned(q.forward[i]) + unsigned(q.round)) >> q.bits), MAX_LEVEL); level[i] = m[i] < 0 ? -l : l; any |= l; }
    return any != 0;
}
void store_levels(int16_t *out, const int *level) { for (int k = 0; k < 16; k++) out[k] = int16_t(level[ZIGZAG[k]]); }
inline int three(int a, int b, int c) { return (a + 2 * b + c + 2) >> 2; }
// `e`: left bottom-up, corner, top left to right (left[y] = e[3 - y], top[x] = e[5 + x]).
void predict(int mode, const int *e, bool left, bool top, int *p) {
    const int *t = e + 5; int dc = 128;
    if (mode == 2) { int a = t[0] + t[1] + t[2] + t[3], b = e[0] + e[1] + e[2] + e[3]; dc = top && left ? (a + b + 4) >> 3 : top ? (a + 2) >> 2 : left ? (b + 2) >> 2 : 128; }
    for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) {
        int v;
        switch (mode) {
            case 0: v = t[x]; break;
            case 1: v = e[3 - y]; break;
            case 2: v = dc; break;
            case 3: v = x + y == 6 ? (t[6] + 3 * t[7] + 2) >> 2 : three(t[x + y], t[x + y + 1], t[x + y + 2]); break;
            case 4: v = three(e[3 + x - y], e[4 + x - y], e[5 + x - y]); break;
            case 5: { int z = 2 * x - y, i = x - (y >> 1); v = z >= 0 ? (z & 1 ? three(e[3 + i], e[4 + i], e[5 + i]) : (e[4 + i] + e[5 + i] + 1) >> 1) : z == -1 ? three(e[3], e[4], e[5]) : three(e[4 - y], e[5 - y], e[6 - y]); break; }
            case 6: { int z = 2 * y - x, i = y - (x >> 1); v = z >= 0 ? (z & 1 ? three(e[5 - i], e[4 - i], e[3 - i]) : (e[4 - i] + e[3 - i] + 1) >> 1) : z == -1 ? three(e[3], e[4], e[5]) : three(e[4 + x], e[3 + x], e[2 + x]); break; }
            case 7: { int i = x + (y >> 1); v = y & 1 ? three(t[i], t[i + 1], t[i + 2]) : (t[i] + t[i + 1] + 1) >> 1; break; }
            default: { int z = x + 2 * y, i = y + (x >> 1); v = z > 5 ? e[0] : z == 5 ? (e[1] + 3 * e[0] + 2) >> 2 : z & 1 ? three(e[3 - i], e[2 - i], e[1 - i]) : (e[3 - i] + e[2 - i] + 1) >> 1; }
        }
        p[y * 4 + x] = v;
    }
}
inline void residual(const uint8_t *s, int st, const int *p, int *m) { for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) m[y * 4 + x] = s[y * st + x] - p[y * 4 + x]; }
void hadamard(int *d) {
    for (int pass = 0; pass < 2; pass++) { int step = pass ? 4 : 1, line = pass ? 1 : 4;
        for (int i = 0; i < 4; i++) { int *r = d + i * line, a = r[0] + r[step], b = r[0] - r[step], c = r[2 * step] + r[3 * step], e = r[2 * step] - r[3 * step]; r[0] = a + c; r[step] = a - c; r[2 * step] = b - e; r[3 * step] = b + e; } }
}
}
void reconstruct_intra(const uint8_t *src, uint8_t *rec, Macroblock *mbs, int16_t *coefs, const uint32_t *choice, int mbw, int mbh, const int *chroma_qp) {
    static const auto table = [] { std::vector<Quantizer> t(52); for (int i = 0; i < 52; i++) t[size_t(i)].set(i); return t; }();
    const int st = mbw * 16;
    for (int my = 0; my < mbh; my++) for (int mx = 0; mx < mbw; mx++) {
        const int mb = my * mbw + mx; Macroblock &out = mbs[mb]; const Quantizer &q = table[out.qp], &qc = table[size_t(chroma_qp[out.qp])]; const bool left = mx > 0, top = my > 0;
        const uint8_t *s = src + my * 16 * st + mx * 16; uint8_t *r = rec + my * 16 * st + mx * 16; int16_t *coef = coefs + mb * COEF_PER_MB;
        out.mvx = out.mvy = 0; out.cbp = 0; out.nonzero = 0; out.modes[0] = out.modes[1] = 0x22222222u;
        // 16x16 candidates
        int dc = 0; if (top) for (int i = 0; i < 16; i++) dc += r[i - st]; if (left) for (int i = 0; i < 16; i++) dc += r[i * st - 1];
        dc = top && left ? (dc + 16) >> 5 : top || left ? (dc + 8) >> 4 : 128; int sad[3] = {top ? 0 : 1 << 24, left ? 0 : 1 << 24, 0};
        for (int y = 0; y < 16; y++) {
            const uint8_t *a = s + y * st, *above = r - st; int v = 0, h = 0, d = 0, l = left ? r[y * st - 1] : 0;
            if (top) for (int x = 0; x < 16; x++) v += std::abs(a[x] - above[x]);
            for (int x = 0; x < 16; x++) { h += std::abs(a[x] - l); d += std::abs(a[x] - dc); }
            sad[0] += v; sad[1] += h; sad[2] += d;
        }
        int mode16 = sad[0] <= sad[1] && sad[0] <= sad[2] ? 0 : sad[1] <= sad[2] ? 1 : 2, small_cost = q.lambda * MODE_BITS;
        for (int b = 0; b < 16; b++) small_cost += int(choice[(my * 4 + (b >> 2)) * (mbw * 4) + mx * 4 + (b & 3)] >> 4);
        if (small_cost < sad[mode16]) {
            out.type = MB_INTRA4; out.mode = 0; out.modes[0] = out.modes[1] = 0;
            for (int n = 0; n < 16; n++) {
                int b = LUMA_ORDER[n], bx = b & 3, by = b >> 2, mode = int(choice[(my * 4 + by) * (mbw * 4) + mx * 4 + bx] & 15), e[13], p[16], m[16], level[16]; bool l = bx || left, t = by || top;
                uint8_t *d = r + by * 4 * st + bx * 4; out.modes[b >> 3] |= uint32_t(mode) << ((b & 7) * 4);
                for (int i = 0; i < 4; i++) { e[3 - i] = l ? d[i * st - 1] : 128; e[5 + i] = t ? d[i - st] : 128; }
                e[4] = l && t ? d[-st - 1] : 128;
                // Block 5 has its upper right only in the next macroblock; the GPU never picks the two modes that read it.
                bool right = t && !(n == 3 || n == 5 || n == 7 || n == 11 || n == 13 || n == 15); for (int i = 4; i < 8; i++) e[5 + i] = right ? d[i - st] : e[8];
                predict(mode, e, l, t, p); residual(s + by * 4 * st + bx * 4, st, p, m); forward4x4(m); bool any = quantize(m, level, q); store_levels(coef + b * 16, level);
                if (any) { out.nonzero |= 1u << b; out.cbp |= uint8_t(1 << (n >> 2)); for (int i = 0; i < 16; i++) m[i] = level[i] * q.inverse[i]; inverse4x4(m); for (int i = 0; i < 16; i++) p[i] += m[i]; }
                for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) d[y * st + x] = clip(p[y * 4 + x]);
            }
        } else {
            out.type = MB_INTRA16; out.mode = uint8_t(mode16); int p[16][16], level[16][16], d[16]; bool ac = false; uint8_t edge_top[16], edge_left[16];
            if (top) memcpy(edge_top, r - st, 16); if (left) for (int i = 0; i < 16; i++) edge_left[i] = r[i * st - 1];
            for (int b = 0; b < 16; b++) {
                int bx = (b & 3) * 4, by = (b >> 2) * 4, m[16];
                for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) p[b][y * 4 + x] = mode16 == 0 ? edge_top[bx + x] : mode16 == 1 ? edge_left[by + y] : dc;
                residual(s + by * st + bx, st, p[b], m); forward4x4(m); d[b] = m[0]; m[0] = 0; bool any = quantize(m, level[b], q); if (any) out.nonzero |= 1u << b; ac |= any;
            }
            hadamard(d); for (int i = 0; i < 16; i++) d[i] = q.dc((d[i] + (d[i] >= 0)) >> 1);
            store_levels(coef + COEF_LUMA_DC, d); hadamard(d); if (ac) out.cbp = 15;
            for (int b = 0; b < 16; b++) {
                int m[16]; store_levels(coef + b * 16, level[b]); for (int i = 1; i < 16; i++) m[i] = level[b][i] * q.inverse[i];
                int v = d[b] * q.dc_scale; m[0] = q.shift >= 6 ? v * (1 << (q.shift - 6)) : (v + (1 << (5 - q.shift))) >> (6 - q.shift); inverse4x4(m);
                uint8_t *o = r + (b >> 2) * 4 * st + (b & 3) * 4; for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) o[y * st + x] = clip(p[b][y * 4 + x] + m[y * 4 + x]);
            }
        }
        // Chroma
        const uint8_t *cs = src + st * mbh * 16 + my * 8 * st + mx * 16; uint8_t *cr = rec + st * mbh * 16 + my * 8 * st + mx * 16; int cdc[2][4], csad[3] = {0, left ? 0 : 1 << 24, top ? 0 : 1 << 24}; uint8_t ct[16], cl[8][2];
        if (top) memcpy(ct, cr - st, 16); if (left) for (int y = 0; y < 8; y++) memcpy(cl[y], cr + y * st - 2, 2);
        for (int pl = 0; pl < 2; pl++) for (int b = 0; b < 4; b++) {
            int t = 0, l = 0; if (top) for (int k = 0; k < 4; k++) t += ct[((b & 1) * 4 + k) * 2 + pl]; if (left) for (int k = 0; k < 4; k++) l += cl[(b >> 1) * 4 + k][pl];
            bool ut = top && !(b == 2 && left), ul = left && !(b == 1 && top); cdc[pl][b] = ut && ul ? (t + l + 4) >> 3 : ut ? (t + 2) >> 2 : ul ? (l + 2) >> 2 : 128;
        }
        for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) for (int pl = 0; pl < 2; pl++) { int v = cs[y * st + x * 2 + pl]; csad[0] += std::abs(v - cdc[pl][(y >> 2) * 2 + (x >> 2)]); if (left) csad[1] += std::abs(v - cl[y][pl]); if (top) csad[2] += std::abs(v - ct[x * 2 + pl]); }
        out.chroma_mode = uint8_t(csad[0] <= csad[1] && csad[0] <= csad[2] ? 0 : csad[1] <= csad[2] ? 1 : 2); int p[8][16], level[8][16], cd[8]; bool ac = false, any_dc = false;
        for (int i = 0; i < 8; i++) {
            int pl = i >> 2, b = i & 3, bx = (b & 1) * 4, by = (b >> 1) * 4, m[16];
            for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) { int v = out.chroma_mode == 0 ? cdc[pl][b] : out.chroma_mode == 1 ? cl[by + y][pl] : ct[(bx + x) * 2 + pl]; p[i][y * 4 + x] = v; m[y * 4 + x] = cs[(by + y) * st + (bx + x) * 2 + pl] - v; }
            forward4x4(m); cd[i] = m[0]; m[0] = 0; ac |= quantize(m, level[i], qc);
        }
        for (int pl = 0; pl < 2; pl++) {
            int *d = cd + pl * 4, h[4] = {d[0] + d[1] + d[2] + d[3], d[0] - d[1] + d[2] - d[3], d[0] + d[1] - d[2] - d[3], d[0] - d[1] - d[2] + d[3]};
            for (int i = 0; i < 4; i++) { h[i] = qc.dc(h[i]); coef[COEF_CHROMA_DC + pl * 4 + i] = int16_t(h[i]); any_dc |= h[i] != 0; }
            int f[4] = {h[0] + h[1] + h[2] + h[3], h[0] - h[1] + h[2] - h[3], h[0] + h[1] - h[2] - h[3], h[0] - h[1] - h[2] + h[3]}; for (int i = 0; i < 4; i++) d[i] = (f[i] * qc.dc_scale * (1 << qc.shift)) >> 5;
        }
        for (int i = 0; i < 8; i++) {
            int pl = i >> 2, b = i & 3, m[16]; store_levels(coef + COEF_CHROMA_AC + i * 16, level[i]); for (int k = 1; k < 16; k++) m[k] = level[i][k] * qc.inverse[k];
            m[0] = cd[i]; inverse4x4(m); uint8_t *o = cr + (b >> 1) * 4 * st + (b & 1) * 8 + pl; for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) o[y * st + x * 2] = clip(p[i][y * 4 + x] + m[y * 4 + x]);
        }
        out.cbp |= uint8_t((ac ? 2 : any_dc ? 1 : 0) << 4);
    }
}
