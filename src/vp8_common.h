// VP8 constants that the CPU and the GPU both use, from RFC 6386. SPDX-License-Identifier: MIT
#pragma once
#ifdef __METAL_VERSION__
#define TABLE constant
#else
#define TABLE static const
#endif
TABLE m_i16 VP8_DC[128] = { // 14.1
    4,5,6,7,8,9,10,10,11,12,13,14,15,16,17,17,18,19,20,20,21,21,22,22,23,23,24,25,25,26,27,28,
    29,30,31,32,33,34,35,36,37,37,38,39,40,41,42,43,44,45,46,46,47,48,49,50,51,52,53,54,55,56,57,58,
    59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,76,77,78,79,80,81,82,83,84,85,86,87,88,89,
    91,93,95,96,98,100,101,102,104,106,108,110,112,114,116,118,122,124,126,128,130,132,134,136,138,140,143,145,148,151,154,157};
TABLE m_i16 VP8_AC[128] = {
    4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,
    36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,60,62,64,66,68,70,72,74,76,
    78,80,82,84,86,88,90,92,94,96,98,100,102,104,106,108,110,112,114,116,119,122,125,128,131,134,137,140,143,146,149,152,
    155,158,161,164,167,170,173,177,181,185,189,193,197,201,205,209,213,217,221,225,229,234,239,245,249,254,259,264,269,274,279,284};
// The quantizer index whose step is nearest to that of an H.264 QP, so that rate control can speak one language.
TABLE m_u8 VP8_INDEX[52] = {0,0,0,0,0,0,0,0,0,0,0,1,1,2,2,3,4,5,6,7,9,10,12,14,16,19,21,25,28,32,36,41,47,53,57,61,65,70,76,82,87,92,98,104,110,116,121,127,127,127,127,127};
// Where the levels of a macroblock are: sixteen luma blocks, eight chroma blocks (U first) and the block of luma averages, all in zigzag order.
enum { VP8_CHROMA = 256, VP8_Y2 = 384 };
enum { VP8_SEGMENTS = 4, VP8_SEGMENT_STEP = 4, VP8_SEGMENT_ZERO = 2 }; // segment s has the frame's QP + (s - 2) * 4
struct Vp8Steps { m_i32 y1dc, y1ac, y2dc, y2ac, uvdc, uvac; };
inline Vp8Steps vp8_steps(int qp) { // the scaling is that of dequant_init in the reference decoder
    int q = VP8_INDEX[qp < 0 ? 0 : qp > 51 ? 51 : qp], dc = VP8_DC[q], ac = VP8_AC[q], y2 = ac * 155 / 100; Vp8Steps s = {dc, ac, dc * 2, y2 < 8 ? 8 : y2, dc > 132 ? 132 : dc, ac}; return s;
}
// The 4x4 prediction of 12.3 in the order of the bitstream's mode numbers. `e` is one line of neighbours: left from the
// bottom up (e[0] to e[3]), corner e[4], then eight above.
enum { VP8_BLOCK_MODES = 10, VP8_CHOICES = 17 }; // choices: cost << 4 | mode for sixteen blocks, then for the whole macroblock
#ifdef __METAL_VERSION__
#define LOCAL thread
constant char4 WALSH_ROWS[4] = {char4(1, 1, 1, 1), char4(1, 1, -1, -1), char4(1, -1, -1, 1), char4(1, -1, 1, -1)};
#else
#define LOCAL
#endif
inline int avg3(int a, int b, int c) { return (a + 2 * b + c + 2) >> 2; }
inline void vp8_predict_block(int mode, LOCAL const m_i16 *e, LOCAL m_i16 *o) {
    LOCAL const m_i16 *a = e + 5; // l(y) is e[3 - y]
    if (mode == 0) { int v = 4; for (int i = 0; i < 4; i++) v += a[i] + e[i]; for (int i = 0; i < 16; i++) o[i] = m_i16(v >> 3); return; }
    if (mode == 1) { for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) { int v = e[3 - y] + a[x] - e[4]; o[y * 4 + x] = m_i16(v < 0 ? 0 : v > 255 ? 255 : v); } return; }
    if (mode == 2) { for (int x = 0; x < 4; x++) { m_i16 v = m_i16(avg3(e[4 + x], e[5 + x], e[6 + x])); for (int y = 0; y < 4; y++) o[y * 4 + x] = v; } return; }
    if (mode == 3) { for (int y = 0; y < 4; y++) { m_i16 v = m_i16(y < 3 ? avg3(e[4 - y], e[3 - y], e[2 - y]) : avg3(e[1], e[0], e[0])); for (int x = 0; x < 4; x++) o[y * 4 + x] = v; } return; }
    for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) {
        int v = 0, z, i;
        if (mode == 4) { i = x + y; v = i == 6 ? avg3(a[6], a[7], a[7]) : avg3(a[i], a[i + 1], a[i + 2]); }                      // left and down
        else if (mode == 5) { i = 4 + x - y; v = avg3(e[i - 1], e[i], e[i + 1]); }                                              // right and down
        else if (mode == 6) { z = 2 * x - y; i = x - (y >> 1); v = z >= 0 ? (z & 1 ? avg3(e[3 + i], e[4 + i], e[5 + i]) : (e[4 + i] + e[5 + i] + 1) >> 1) : z == -1 ? avg3(e[3], e[4], e[5]) : avg3(e[4 - y], e[5 - y], e[6 - y]); } // mostly down
        else if (mode == 7) { i = x + (y >> 1); v = y == 2 && x == 3 ? avg3(a[4], a[5], a[6]) : y == 3 && x == 3 ? avg3(a[5], a[6], a[7]) : y & 1 ? avg3(a[i], a[i + 1], a[i + 2]) : (a[i] + a[i + 1] + 1) >> 1; } // down and a little left
        else if (mode == 8) { z = 2 * y - x; i = y - (x >> 1); v = z >= 0 ? (z & 1 ? avg3(e[5 - i], e[4 - i], e[3 - i]) : (e[4 - i] + e[3 - i] + 1) >> 1) : z == -1 ? avg3(e[3], e[4], e[5]) : avg3(e[4 + x], e[3 + x], e[2 + x]); } // mostly right, down
        else { z = x + 2 * y; i = y + (x >> 1); v = z > 5 ? int(e[0]) : z == 5 ? avg3(e[1], e[0], e[0]) : z & 1 ? avg3(e[3 - i], e[2 - i], e[1 - i]) : (e[3 - i] + e[2 - i] + 1) >> 1; } // right and a little up
        o[y * 4 + x] = m_i16(v);
    }
}
