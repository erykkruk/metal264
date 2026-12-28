// Reconstruction of a VP8 keyframe in coding order (RFC 6386, sections 12 and 14). SPDX-License-Identifier: MIT
#include "vp8.h"
#include "vp8_common.h"
#include "vp8_tables.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
namespace {
const int ZIGZAG[16] = {0,1,4,8,5,2,3,6,9,12,13,10,7,11,14,15};
const double ROUND = 0.4, AVERAGE_ROUND = 0.4, LAMBDA = 0.5, BITS_ONE = 3.5, BITS_MORE = 4.5, BITS_FAR = 1, BITS_BLOCK = 1.5; // as on the GPU, for the choice between coding and dropping
const double SIDE_BITS_BLOCKS = 6; // what sixteen directions cost beyond their own bits
const uint8_t WAYS[10][9] = {{0}, {1,0}, {1,1,0}, {1,1,1,0,0}, {1,1,1,1,0}, {1,1,1,0,1,0}, {1,1,1,0,1,1}, {1,1,1,1,1,0}, {1,1,1,1,1,1,0}, {1,1,1,1,1,1,1}}; const uint8_t NODES[10][9] = {{0}, {0,1}, {0,1,2}, {0,1,2,3,4}, {0,1,2,3,6}, {0,1,2,3,4,5}, {0,1,2,3,4,5}, {0,1,2,3,6,7}, {0,1,2,3,6,7,8}, {0,1,2,3,6,7,8}}; const uint8_t LENGTH[10] = {1,2,3,5,5,6,6,6,7,7};
struct ModeCosts { float bits[10][10][10]; ModeCosts() { for (int a = 0; a < 10; a++) for (int l = 0; l < 10; l++) for (int m = 0; m < 10; m++) { double b = 0; for (int i = 0; i < LENGTH[m]; i++) { int p = KEY_BLOCK_MODE[(a * 10 + l) * 9 + NODES[m][i]]; b -= std::log2((WAYS[m][i] ? 256 - p : p) / 256.0); } bits[a][l][m] = float(b); } } };
void forward(const int16_t *r, int stride, float *c) { // twice an orthonormal transform
    float t[16]; for (int y = 0; y < 4; y++) { const int16_t *p = r + y * stride; float a = p[0] + p[3], b = p[1] + p[2], d = p[0] - p[3], e = p[1] - p[2]; t[y * 4] = 0.5f * (a + b); t[y * 4 + 2] = 0.5f * (a - b); t[y * 4 + 1] = 0.65328148f * d + 0.27059805f * e; t[y * 4 + 3] = 0.27059805f * d - 0.65328148f * e; }
    for (int x = 0; x < 4; x++) { float a = t[x] + t[12 + x], b = t[4 + x] + t[8 + x], d = t[x] - t[12 + x], e = t[4 + x] - t[8 + x]; c[x] = a + b; c[8 + x] = a - b; c[4 + x] = 2 * (0.65328148f * d + 0.27059805f * e); c[12 + x] = 2 * (0.27059805f * d - 0.65328148f * e); }
}
void inverse(int *m, int16_t *o, int stride) { // 14.4, exactly
    for (int i = 0; i < 4; i++) { int *p = m + i, a = p[0] + p[8], b = p[0] - p[8], c = ((p[4] * 35468) >> 16) - (p[12] + ((p[12] * 20091) >> 16)), d = p[4] + ((p[4] * 20091) >> 16) + ((p[12] * 35468) >> 16); p[0] = a + d; p[12] = a - d; p[4] = b + c; p[8] = b - c; }
    for (int i = 0; i < 4; i++) { int *p = m + i * 4, a = p[0] + p[2], b = p[0] - p[2], c = ((p[1] * 35468) >> 16) - (p[3] + ((p[3] * 20091) >> 16)), d = p[1] + ((p[1] * 20091) >> 16) + ((p[3] * 35468) >> 16); int16_t *q = o + i * stride; q[0] = int16_t((a + d + 4) >> 3); q[3] = int16_t((a - d + 4) >> 3); q[1] = int16_t((b + c + 4) >> 3); q[2] = int16_t((b - c + 4) >> 3); }
}
double level_bits(int l, int k) { return (l == 1 ? BITS_ONE : BITS_MORE + 2 * std::log2(l)) + BITS_FAR * k / 8; }
// Levels in zigzag order from `first` on; false when the block is not worth its bits.
bool quantize(const float *c, int16_t *level, int first, int dc, int ac, double lambda, double round) {
    double won = 0, paid = BITS_BLOCK; if (first) level[0] = 0;
    for (int k = first; k < 16; k++) { double v = c[ZIGZAG[k]], a = std::abs(v), step = k ? ac : dc; int l = std::min(2047, int(a / step + round)); level[k] = int16_t(v < 0 ? -l : l); if (l) { double d = a - l * step; won += a * a - d * d; paid += level_bits(l, k); } }
    return won > lambda * paid;
}
int satd(const int16_t *r, int stride) {
    int m[16], s = 0; for (int y = 0; y < 4; y++) { const int16_t *p = r + y * stride; int a = p[0] + p[1], b = p[0] - p[1], c = p[2] + p[3], d = p[2] - p[3]; m[y * 4] = a + c; m[y * 4 + 1] = a - c; m[y * 4 + 2] = b - d; m[y * 4 + 3] = b + d; }
    for (int x = 0; x < 4; x++) { int *p = m + x, a = p[0] + p[4], b = p[0] - p[4], c = p[8] + p[12], d = p[8] - p[12]; s += std::abs(a + c) + std::abs(a - c) + std::abs(b - d) + std::abs(b + d); } return s / 2;
}
uint8_t clip(int v) { return uint8_t(v < 0 ? 0 : v > 255 ? 255 : v); }
// One of the four directions of a whole block of n x n samples that are `px` apart (12.2).
void predict_whole(const uint8_t *rec, int stride, int px, int n, int mode, bool top, bool left, int16_t *o) {
    int a[16], l[16], p = !top ? 127 : !left ? 129 : rec[-stride - px], s = 0; for (int i = 0; i < n; i++) { a[i] = top ? rec[i * px - stride] : 127; l[i] = left ? rec[i * stride - px] : 129; }
    if (mode == 0) { int c = 0; if (top) { c += n; for (int i = 0; i < n; i++) s += a[i]; } if (left) { c += n; for (int i = 0; i < n; i++) s += l[i]; } s = c ? (s + c / 2) / c : 128; }
    for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) o[y * 16 + x] = int16_t(mode == 0 ? s : mode == 1 ? a[x] : mode == 2 ? l[y] : clip(l[y] + a[x] - p));
}
}
void reconstruct_vp8_intra(const uint8_t *src, uint8_t *rec, Macroblock *mbs, Vp8Intra *intra, int16_t *coefs, const uint32_t *choice, int mbw, int mbh) {
    static const ModeCosts costs; const int st = mbw * 16, luma = st * mbh * 16; std::vector<uint8_t> up(size_t(mbw) * 4), left(4); const uint8_t SAME[4] = {0, 2, 3, 1};
    for (int mb = 0; mb < mbw * mbh; mb++) {
        Macroblock &m = mbs[mb]; Vp8Intra &c = intra[mb]; int X = mb % mbw, Y = mb / mbw; if (!X) std::fill(left.begin(), left.end(), uint8_t(0));
        const uint32_t *pick = choice + mb * VP8_CHOICES; int16_t *k = coefs + mb * COEF_PER_MB; const uint8_t *s = src + Y * 16 * st + X * 16; uint8_t *r = rec + Y * 16 * st + X * 16; Vp8Steps q = vp8_steps(m.qp); double l = std::exp2((m.qp - 12) / 6.0), lambda = LAMBDA * std::exp2((m.qp - 12) / 3.0) * 4;
        m.nonzero = 0; m.modes[0] = 0; double blocks = SIDE_BITS_BLOCKS * l; for (int b = 0; b < 16; b++) blocks += double(pick[b] >> 4) + 3 * l;
        bool fine = blocks < double(pick[16] >> 4) + 2 * l; m.type = fine ? MB_INTRA4 : MB_INTRA16; int16_t pred[256], res[256];
        if (fine) {
            c.luma = 4;
            for (int b = 0; b < 16; b++) {
                int bx = b & 3, by = b >> 2; uint8_t *d = r + by * 4 * st + bx * 4; const uint8_t *w = s + by * 4 * st + bx * 4; int16_t e[13], o[16], best[16], diff[16]; bool top = Y || by, side = X || bx; uint8_t &a = up[size_t(X * 4 + bx)], &h = left[size_t(by)];
                for (int i = 0; i < 4; i++) { e[3 - i] = side ? d[i * st - 1] : 129; e[5 + i] = top ? d[i - st] : 127; } e[4] = !top ? 127 : !side ? 129 : d[-st - 1];
                for (int i = 0; i < 4; i++) e[9 + i] = bx < 3 ? (top ? d[4 + i - st] : 127) : !Y ? 127 : X + 1 < mbw ? r[16 + i - st] : r[15 - st]; // right of the last column the row above goes on with its last sample
                double lowest = 1e30; int mode = 0, tried = 0;
                for (int t : {int(pick[b] & 15), 0, 1, int(a), int(h), 2, 3}) { if (tried >> t & 1) continue; tried |= 1 << t; vp8_predict_block(t, e, o); for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) diff[y * 4 + x] = int16_t(w[y * st + x] - o[y * 4 + x]); double v = satd(diff, 4) + l * double(costs.bits[a][h][t]); if (v < lowest) { lowest = v; mode = t; memcpy(best, o, sizeof best); } }
                c.modes[b] = a = h = uint8_t(mode); float f[16]; for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) diff[y * 4 + x] = int16_t(w[y * st + x] - best[y * 4 + x]);
                forward(diff, 4, f); if (quantize(f, k + b * 16, 0, q.y1dc, q.y1ac, lambda, ROUND)) { m.nonzero |= 1u << b; int t[16]; for (int i = 0; i < 16; i++) t[ZIGZAG[i]] = k[b * 16 + i] * (i ? q.y1ac : q.y1dc); inverse(t, diff, 4); } else memset(diff, 0, sizeof diff);
                for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) d[y * st + x] = clip(best[y * 4 + x] + diff[y * 4 + x]);
            }
        } else {
            double lowest = 1e30; int16_t o[256], diff[256]; for (int t = 0; t < 4; t++) { predict_whole(r, st, 1, 16, t, Y, X, o); for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) diff[y * 16 + x] = int16_t(s[y * st + x] - o[y * 16 + x]); double v = l * (t ? 2.5 : 2); for (int b = 0; b < 16; b++) v += satd(diff + (b >> 2) * 64 + (b & 3) * 4, 16); if (v < lowest) { lowest = v; c.luma = uint8_t(t); memcpy(pred, o, sizeof pred); memcpy(res, diff, sizeof res); } }
            float f[16][16], y2[16]; bool on[16]; int dc[16] = {}; for (int b = 0; b < 16; b++) { forward(res + (b >> 2) * 64 + (b & 3) * 4, 16, f[b]); on[b] = quantize(f[b], k + b * 16, 1, q.y1dc, q.y1ac, lambda, ROUND); if (on[b]) m.nonzero |= 1u << b; }
            auto walsh = [](int a, int b) { static const int W[4][4] = {{1,1,1,1}, {1,1,-1,-1}, {1,-1,-1,1}, {1,-1,1,-1}}; return W[a][b]; };
            for (int t = 0; t < 16; t++) { float v = 0; for (int b = 0; b < 16; b++) v += float(walsh(t >> 2, b >> 2) * walsh(t & 3, b & 3)) * f[b][0]; y2[t] = v / 2; }
            if (quantize(y2, k + VP8_Y2, 0, q.y2dc, q.y2ac, lambda * 4, AVERAGE_ROUND)) { m.modes[0] |= 256; int t[16]; for (int i = 0; i < 16; i++) t[ZIGZAG[i]] = k[VP8_Y2 + i] * (i ? q.y2ac : q.y2dc); for (int b = 0; b < 16; b++) { int v = 0; for (int i = 0; i < 16; i++) v += walsh(i >> 2, b >> 2) * walsh(i & 3, b & 3) * t[i]; dc[b] = (v + 3) >> 3; } }
            for (int b = 0; b < 16; b++) { int t[16] = {}; if (on[b]) for (int i = 1; i < 16; i++) t[ZIGZAG[i]] = k[b * 16 + i] * q.y1ac; t[0] = dc[b]; int o2 = (b >> 2) * 64 + (b & 3) * 4; inverse(t, res + o2, 16); }
            for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) r[y * st + x] = clip(pred[y * 16 + x] + res[y * 16 + x]);
            for (int i = 0; i < 4; i++) up[size_t(X * 4 + i)] = left[size_t(i)] = SAME[c.luma];
        }
        const uint8_t *cs = src + luma + Y * 8 * st + X * 16; uint8_t *cr = rec + luma + Y * 8 * st + X * 16; int lowest = INT32_MAX; int16_t o[2][128];
        for (int t = 0; t < 4; t++) { int v = 0; int16_t diff[128]; for (int p = 0; p < 2; p++) { predict_whole(cr + p, st, 2, 8, t, Y, X, o[p]); for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) diff[y * 16 + x] = int16_t(cs[y * st + x * 2 + p] - o[p][y * 16 + x]); for (int b = 0; b < 4; b++) v += satd(diff + (b >> 1) * 64 + (b & 1) * 4, 16); } if (v < lowest) { lowest = v; c.chroma = uint8_t(t); } }
        for (int p = 0; p < 2; p++) {
            predict_whole(cr + p, st, 2, 8, c.chroma, Y, X, o[p]); for (int b = 0; b < 4; b++) {
                int bx = (b & 1) * 4, by = (b >> 1) * 4, n = p * 4 + b; int16_t diff[16], *lv = k + VP8_CHROMA + n * 16; float f[16]; for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) diff[y * 4 + x] = int16_t(cs[(by + y) * st + (bx + x) * 2 + p] - o[p][(by + y) * 16 + bx + x]);
                forward(diff, 4, f); if (quantize(f, lv, 0, q.uvdc, q.uvac, lambda, ROUND)) { m.modes[0] |= 1u << n; int t[16]; for (int i = 0; i < 16; i++) t[ZIGZAG[i]] = lv[i] * (i ? q.uvac : q.uvdc); inverse(t, diff, 4); } else memset(diff, 0, sizeof diff);
                for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) cr[(by + y) * st + (bx + x) * 2 + p] = clip(o[p][(by + y) * 16 + bx + x] + diff[y * 4 + x]);
            }
        }
    }
}
