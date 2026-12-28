// HEVC pieces that the CPU and the GPU both compile: transform matrices and intra prediction.
// Written from ITU-T H.265. SPDX-License-Identifier: MIT
#pragma once
#ifdef __METAL_VERSION__
#define TABLE constant
#define LOCAL thread
#else
#define TABLE static const
#define LOCAL
#endif
// Table 8-6 gives 32 points; every smaller matrix is a subsampling of it. This is the 16-point one.
TABLE m_i16 DCT16[16][16] = {
    {64,64,64,64,64,64,64,64,64,64,64,64,64,64,64,64}, {90,87,80,70,57,43,25,9,-9,-25,-43,-57,-70,-80,-87,-90},
    {89,75,50,18,-18,-50,-75,-89,-89,-75,-50,-18,18,50,75,89}, {87,57,9,-43,-80,-90,-70,-25,25,70,90,80,43,-9,-57,-87},
    {83,36,-36,-83,-83,-36,36,83,83,36,-36,-83,-83,-36,36,83}, {80,9,-70,-87,-25,57,90,43,-43,-90,-57,25,87,70,-9,-80},
    {75,-18,-89,-50,50,89,18,-75,-75,18,89,50,-50,-89,-18,75}, {70,-43,-87,9,90,25,-80,-57,57,80,-25,-90,-9,87,43,-70},
    {64,-64,-64,64,64,-64,-64,64,64,-64,-64,64,64,-64,-64,64}, {57,-80,-25,90,-9,-87,43,70,-70,-43,87,9,-90,25,80,-57},
    {50,-89,18,75,-75,-18,89,-50,-50,89,-18,-75,75,18,-89,50}, {43,-90,57,25,-87,70,9,-80,80,-9,-70,87,-25,-57,90,-43},
    {36,-83,83,-36,-36,83,-83,36,36,-83,83,-36,-36,83,-83,36}, {25,-70,90,-80,43,9,-57,87,-87,57,-9,-43,80,-90,70,-25},
    {18,-50,75,-89,89,-75,50,-18,-18,50,-75,89,-89,75,-50,18}, {9,-25,43,-57,70,-80,87,-90,90,-87,80,-70,57,-43,25,-9}};
TABLE m_i16 DST4[4][4] = {{29,55,74,84},{74,74,0,-74},{84,-29,-74,55},{55,-84,74,-29}};
TABLE m_i32 HEVC_QUANT[6] = {26214,23302,20560,18396,16384,14564};
TABLE m_i32 HEVC_DEQUANT[6] = {40,45,51,57,64,72};
TABLE m_u8 HEVC_CHROMA_QP[52] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,29,30,31,32,33,33,34,34,35,35,36,36,37,37,38,39,40,41,42,43,44,45};

// ---- Intra prediction (8.4.4.2). The neighbours of an NxN block are one line `e` of 4N + 1 samples: left
// column from the bottom up, corner at e[2N], upper row to the right. ----
TABLE m_i16 INTRA_ANGLE[35] = {0,0,32,26,21,17,13,9,5,2,0,-2,-5,-9,-13,-17,-21,-26,-32,-26,-21,-17,-13,-9,-5,-2,0,2,5,9,13,17,21,26,32};
TABLE m_i16 INTRA_INVERSE[15] = {-4096,-1638,-910,-630,-482,-390,-315,-256,-315,-390,-482,-630,-910,-1638,-4096};
enum { INTRA_PLANAR = 0, INTRA_DC = 1, INTRA_HORIZONTAL = 10, INTRA_VERTICAL = 26, INTRA_MODES = 35 };
inline bool intra_smooths(int mode, int n) { // 8.4.4.2.3, which modes read filtered neighbours; luma only
    if (mode == INTRA_DC || n == 4) return false;
    int v = mode > INTRA_VERTICAL ? mode - INTRA_VERTICAL : INTRA_VERTICAL - mode, h = mode > INTRA_HORIZONTAL ? mode - INTRA_HORIZONTAL : INTRA_HORIZONTAL - mode;
    return (v < h ? v : h) > (n == 8 ? 7 : 1);
}
inline void intra_smooth(LOCAL const m_i16 *e, LOCAL m_i16 *f, int n) {
    f[0] = e[0]; f[4 * n] = e[4 * n]; for (int i = 1; i < 4 * n; i++) f[i] = m_i16((e[i - 1] + 2 * e[i] + e[i + 1] + 2) >> 2);
}
inline int clip_pixel(int v) { return v < 0 ? 0 : v > 255 ? 255 : v; }
// `e` is already the filtered line when intra_smooths() says so. `out` has a stride of 16.
inline void intra_predict(LOCAL const m_i16 *e, int mode, int n, bool luma, LOCAL m_i16 *out) {
    LOCAL const m_i16 *top = e + 2 * n + 1; int log2n = n == 16 ? 4 : n == 8 ? 3 : 2; // left[y] is e[2n - 1 - y]
    if (mode == INTRA_PLANAR) {
        int right = top[n], below = e[n - 1];
        for (int y = 0; y < n; y++) { int l = e[2 * n - 1 - y]; for (int x = 0; x < n; x++) out[y * 16 + x] = m_i16(((n - 1 - x) * l + (x + 1) * right + (n - 1 - y) * top[x] + (y + 1) * below + n) >> (log2n + 1)); }
        return;
    }
    if (mode == INTRA_DC) {
        int s = n; for (int i = 0; i < n; i++) s += top[i] + e[n + i]; int dc = s >> (log2n + 1);
        for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) out[y * 16 + x] = m_i16(dc);
        if (!luma) return;
        out[0] = m_i16((e[2 * n - 1] + 2 * dc + top[0] + 2) >> 2);
        for (int i = 1; i < n; i++) { out[i] = m_i16((top[i] + 3 * dc + 2) >> 2); out[i * 16] = m_i16((e[2 * n - 1 - i] + 3 * dc + 2) >> 2); }
        return;
    }
    bool vertical = mode >= 18; int angle = INTRA_ANGLE[mode], last = (n * angle) >> 5; m_i16 line[16 + 1 + 32]; LOCAL m_i16 *ref = line + 16; int side = vertical ? 1 : -1;
    for (int i = 0; i <= (angle < 0 ? n : 2 * n); i++) ref[i] = e[2 * n + side * i];
    if (last < -1) { int inv = INTRA_INVERSE[mode - 11]; for (int i = last; i < 0; i++) ref[i] = e[2 * n - side * ((i * inv + 128) >> 8)]; }
    for (int a = 0; a < n; a++) {
        int at = (a + 1) * angle, f = at & 31; LOCAL const m_i16 *r = ref + (at >> 5) + 1;
        if (vertical) for (int b = 0; b < n; b++) out[a * 16 + b] = m_i16(((32 - f) * r[b] + f * r[b + 1] + 16) >> 5);
        else for (int b = 0; b < n; b++) out[b * 16 + a] = m_i16(((32 - f) * r[b] + f * r[b + 1] + 16) >> 5);
    }
    if (angle == 0 && luma) for (int i = 0; i < n; i++) {
        int v = clip_pixel(ref[1] + ((e[2 * n - side * (i + 1)] - e[2 * n]) >> 1)); if (vertical) out[i * 16] = m_i16(v); else out[i] = m_i16(v); }
}
// Is the 4x4 block (x, y), in blocks relative to the CTB, decoded before the block at (bx, by) of it? (6.4.1, CTB 16)
inline bool decoded_before(int x, int y, int bx, int by) {
    if (y < 0) return true;           // the row of CTBs above, the upper right one included
    if (x < 0) return y < 4;          // the CTB to the left
    if (x > 3 || y > 3) return false;
    int a = (x & 1) | (y & 1) << 1 | (x & 2) << 1 | (y & 2) << 2, b = (bx & 1) | (by & 1) << 1 | (bx & 2) << 1 | (by & 2) << 2; return a < b;
}
// Positions in the table of intra candidates of a CTB: the whole, then its 8x8 blocks, then its 4x4 blocks in raster order. Each is cost << 6 | mode.
enum { CHOICE_16 = 0, CHOICE_8 = 1, CHOICE_4 = 5, CHOICES_PER_CTB = 21 };
// The three most probable directions, from those to the left and above (8.4.2).
inline void likely_modes(int a, int b, LOCAL int *p) {
    if (a == b) { if (a < 2) { p[0] = INTRA_PLANAR; p[1] = INTRA_DC; p[2] = INTRA_VERTICAL; } else { p[0] = a; p[1] = 2 + (a + 29) % 32; p[2] = 2 + (a - 2 + 1) % 32; } }
    else { p[0] = a; p[1] = b; p[2] = a != INTRA_PLANAR && b != INTRA_PLANAR ? INTRA_PLANAR : a != INTRA_DC && b != INTRA_DC ? INTRA_DC : INTRA_VERTICAL; }
}
