// SPDX-License-Identifier: MIT
#include "vp8.h"
#include "vp8_common.h"
#include "vp8_tables.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
namespace {
const uint8_t BANDS[16] = {0,1,2,3,6,4,5,6,6,6,6,6,6,6,6,7};
const uint8_t MV_UPDATE[2][19] = {{237,246,253,253,254,254,254,254,254,254,254,254,254,254,250,250,252,254,254}, {231,243,245,253,254,254,254,254,254,254,254,254,254,254,251,251,254,254,254}}; // 17.2
const uint8_t MV_START[2][19] = {{162,128,225,146,172,147,214,39,156,128,129,132,75,145,178,206,239,254,254}, {164,128,204,170,119,235,140,230,228,128,130,130,74,148,180,203,236,254,254}};
const uint8_t MODE_CONTEXTS[6][4] = {{7,1,1,143}, {14,18,14,107}, {135,64,57,68}, {60,56,128,65}, {159,134,128,34}, {234,188,128,28}}; // 16.3
const double FILTER_SCALE = 14, FILTER_BASE = 2; // the strength of the loop filter by quantizer step
enum { MV_SHORT = 0, MV_SIGN = 1, MV_TREE = 2, MV_LONG = 9, MV_LONG_BITS = 10 };
const uint8_t EXTRA[6][12] = {{159}, {165,145}, {173,148,140}, {176,155,140,135}, {180,157,141,134,130}, {254,254,243,230,196,177,153,140,133,130,129}}; const uint8_t EXTRA_BITS[6] = {1,2,3,4,5,11}; const int EXTRA_BASE[7] = {5,7,11,19,35,67,2048 + 67};
// A token: context << 0 (7 bits), kind << 7 (4 bits), "no end of block here" << 11, sign << 12, extra bits << 13.
enum { END = 11, ZERO = 0, FIRST_RANGE = 5 };
// The path of every token through the tree of 13.2: pairs of node and branch.
const int8_t PATHS[12][13] = {{0,1, 1,0, -1}, {0,1, 1,1, 2,0, -1}, {0,1, 1,1, 2,1, 3,0, 4,0, -1}, {0,1, 1,1, 2,1, 3,0, 4,1, 5,0, -1}, {0,1, 1,1, 2,1, 3,0, 4,1, 5,1, -1}, {0,1, 1,1, 2,1, 3,1, 6,0, 7,0, -1}, {0,1, 1,1, 2,1, 3,1, 6,0, 7,1, -1}, {0,0, -1}, {0,0, -1}, {0,0, -1}, {0,0, -1}, {0,0, -1}};
const int8_t LONG_PATHS[4][15] = {{0,1, 1,1, 2,1, 3,1, 6,1, 8,0, 9,0, -1}, {0,1, 1,1, 2,1, 3,1, 6,1, 8,0, 9,1, -1}, {0,1, 1,1, 2,1, 3,1, 6,1, 8,1, 10,0, -1}, {0,1, 1,1, 2,1, 3,1, 6,1, 8,1, 10,1, -1}};
const int8_t *path_of(int kind) { return kind >= 7 && kind <= 10 ? LONG_PATHS[kind - 7] : PATHS[kind]; }
const int PARTITION_ROWS = 40; // from this many rows of macroblocks on, tokens go into four partitions, which a decoder can read in parallel
const int ZERO_MOTION_FILTER = -63; // macroblocks that did not move are not filtered again in every frame
struct Costs { float bits[257]; Costs() { bits[0] = 20; for (int i = 1; i <= 256; i++) bits[i] = float(-std::log2(i / 256.0)); } } const COSTS; // of an event with probability i / 256
double cost(const uint32_t n[2], int p) { return n[0] * double(COSTS.bits[p]) + n[1] * double(COSTS.bits[256 - p]); }
int best_probability(const uint32_t n[2]) { return int(std::clamp<uint64_t>((uint64_t(n[0]) * 256 + (n[0] + n[1]) / 2) / std::max<uint64_t>(1, n[0] + n[1]), 1, 255)); }
int level_of(int qp) { return std::clamp(int(std::lround(FILTER_SCALE * std::exp2((qp - 28) / 6.0) + FILTER_BASE)), 0, 63); }
int segment_qp(int qp, int segment) { return std::clamp(qp + (segment - VP8_SEGMENT_ZERO) * VP8_SEGMENT_STEP, 0, 51); }
}
void Vp8::Bool::flush() { while (waiting >= 8) { waiting -= 8; uint64_t v = low >> (waiting + 8); if (v > 255) for (size_t i = out.size(); i-- > 0;) if (++out[i]) break; out.push_back(uint8_t(v)); low &= (uint64_t(1) << (waiting + 8)) - 1; } }
inline void Vp8::Bool::put(int v, int prob) {
    uint32_t split = 1 + (((range - 1) * uint32_t(prob)) >> 8); if (v) { low += split; range -= split; } else range = split;
    int shift = __builtin_clz(range) - 24; range <<= shift; low <<= shift; waiting += shift; if (waiting >= 40) flush();
}
void Vp8::Bool::bits(uint32_t v, int n) { while (n--) put(v >> n & 1, 128); }
void Vp8::Bool::finish() { bits(0, 16); flush(); int pad = (8 - waiting % 8) % 8; low <<= pad; waiting += pad; flush(); out.push_back(uint8_t(low)); } // zeros enough for any reader's look-ahead
Vp8::Vp8(const Stream &stream) : s(stream), parts(s.mbh >= PARTITION_ROWS ? 4 : 1), found(parts.size()), above(size_t(s.mbw) * 9) { memcpy(kept.coeff, COEFF_START, sizeof kept.coeff); memcpy(kept.mv, MV_START, sizeof kept.mv); now = kept; }
int Vp8::filter_level(int qp, const Macroblock &m) { int l = level_of(segment_qp(qp, m.mode)); return m.type == MB_INTER && !m.mvx && !m.mvy ? std::max(0, l + ZERO_MOTION_FILTER) : l; }

// Turns levels into tokens and counts every branch taken (13.2, 13.3).
void Vp8::block(const int16_t *c, int plane, int first, bool coded, uint8_t &up, uint8_t &left, std::vector<uint32_t> &o) {
    int context = up + left, last = -1; if (coded) { last = 15; while (last >= first && !c[last]) last--; } up = left = last >= first; bool after_zero = false;
    for (int k = first; k < 16; k++) {
        int where = plane * 24 + BANDS[k] * 3 + context; uint32_t kind, token;
        if (k > last) { kind = END; token = uint32_t(where) | END << 7; }
        else {
            int v = c[k], a = std::abs(v); kind = uint32_t(a <= 4 ? a : 5); uint32_t extra = 0; if (a > 4) { while (a >= EXTRA_BASE[kind - 4]) kind++; extra = uint32_t(a - EXTRA_BASE[kind - 5]); }
            token = uint32_t(where) | kind << 7 | uint32_t(after_zero) << 11 | uint32_t(v < 0) << 12 | extra << 13; context = a > 2 ? 2 : a > 1 ? 2 : a;
        }
        o.push_back(token); for (const int8_t *p = path_of(int(kind)) + (after_zero ? 2 : 0); *p >= 0; p += 2) seen[where][p[0]][p[1]]++;
        if (kind == END) return;
        after_zero = kind == ZERO;
    }
}
void Vp8::tokens(const Macroblock *mbs, const int16_t *coefs) {
    memset(seen, 0, sizeof seen); std::fill(above.begin(), above.end(), uint8_t(0)); for (auto &f : found) f.clear();
    for (int y = 0; y < s.mbh; y++) {
        uint8_t left[9] = {}; auto &o = found[size_t(y) % found.size()];
        for (int x = 0; x < s.mbw; x++) {
            const Macroblock &m = mbs[y * s.mbw + x]; const int16_t *c = coefs + (y * s.mbw + x) * COEF_PER_MB; uint8_t *up = &above[size_t(x) * 9]; bool averages = m.type != MB_INTRA4; // contexts: four luma, two U, two V, one for the averages
            if (!m.nonzero && !m.modes[0]) { memset(up, 0, averages ? 9 : 8); memset(left, 0, averages ? 9 : 8); continue; }
            if (averages) block(c + VP8_Y2, 1, 0, m.modes[0] >> 8 & 1, up[8], left[8], o);
            for (int b = 0; b < 16; b++) block(c + b * 16, averages ? 0 : 3, averages, m.nonzero >> b & 1, up[b & 3], left[b >> 2], o);
            for (int b = 0; b < 8; b++) block(c + VP8_CHROMA + b * 16, 2, 0, m.modes[0] >> b & 1, up[4 + (b >> 2) * 2 + (b & 1)], left[4 + (b >> 2) * 2 + (b >> 1 & 1)], o);
        }
    }
}
void Vp8::write_tokens(const std::vector<uint32_t> &in, Bool &w) {
    for (uint32_t t : in) {
        const uint8_t *p = now.coeff[t & 127]; int kind = int(t >> 7 & 15); for (const int8_t *q = path_of(kind) + (t >> 11 & 1) * 2; *q >= 0; q += 2) w.put(q[1], p[q[0]]);
        if (kind == END || kind == ZERO) continue;
        if (kind >= FIRST_RANGE) { int r = kind - FIRST_RANGE, n = EXTRA_BITS[r]; uint32_t v = t >> 13; for (int i = 0; i < n; i++) w.put(v >> (n - 1 - i) & 1, EXTRA[r][i]); }
        w.put(t >> 12 & 1, 128);
    }
}
// The vectors nearby and how often each occurs (16.3): out[0] is the best guess, then the nearest and the near one.
void Vp8::survey(const Macroblock *mbs, int x, int y, Vector out[3], int counts[4]) const {
    Vector v[4] = {}; int n = 0; counts[0] = counts[1] = counts[2] = counts[3] = 0; const Macroblock *m = &mbs[y * s.mbw + x]; const struct { const Macroblock *m; int weight; } around[3] = {{y ? m - s.mbw : nullptr, 2}, {x ? m - 1 : nullptr, 2}, {x && y ? m - s.mbw - 1 : nullptr, 1}};
    for (auto &a : around) { if (!a.m || a.m->type != MB_INTER) continue; Vector w{a.m->mvx, a.m->mvy}; if (w == Vector{0, 0}) { counts[0] += a.weight; continue; } if (!n || !(w == v[n])) v[++n] = w; counts[n] += a.weight; }
    if (counts[3] && v[3] == v[1]) counts[1]++;
    counts[3] = 0; if (counts[2] > counts[1]) { std::swap(counts[1], counts[2]); std::swap(v[1], v[2]); }
    if (counts[1] >= counts[0]) v[0] = v[1];
    for (int i = 0; i < 3; i++) out[i] = {std::clamp(v[i].x, -(x + 1) * 64, (s.mbw - x) * 64), std::clamp(v[i].y, -(y + 1) * 64, (s.mbh - y) * 64)};
}
// One component of a vector (17.1); without a writer it only counts.
void Vp8::component(Bool *w, int v, int which) {
    int a = std::abs(v); auto put = [&](int at, int bit) { if (w) w->put(bit, now.mv[which][at]); else mv_seen[which][at][bit]++; };
    put(MV_SHORT, a > 7);
    if (a <= 7) { put(MV_TREE, a >> 2); int half = a >> 2; put(MV_TREE + 1 + half * 3, a >> 1 & 1); put(MV_TREE + 2 + half * 3 + (a >> 1 & 1), a & 1); }
    else { for (int i = 0; i < 3; i++) put(MV_LONG + i, a >> i & 1); for (int i = MV_LONG_BITS - 1; i > 3; i--) put(MV_LONG + i, a >> i & 1); if (a > 15) put(MV_LONG + 3, a >> 3 & 1); }
    if (a) put(MV_SIGN, v < 0);
}
const std::vector<uint8_t> &Vp8::frame(const Macroblock *mbs, const Vp8Intra *intra, const int16_t *coefs, int qp, bool update_map) {
    bool key = intra != nullptr; int count = s.mbw * s.mbh; now = kept; if (key) { memcpy(now.coeff, COEFF_START, sizeof now.coeff); memcpy(now.mv, MV_START, sizeof now.mv); }
    head = Bool(); for (auto &p : parts) p = Bool(); tokens(mbs, coefs);
    if (key) head.bits(0, 2); // colour space, clamping needed
    uint32_t map[3][2] = {}, empty[2] = {}; for (int i = 0; i < count; i++) { int g = mbs[i].mode; map[0][g >> 1]++; map[1 + (g >> 1)][g & 1]++; empty[!mbs[i].nonzero && !mbs[i].modes[0]]++; } int map_prob[3]; for (int i = 0; i < 3; i++) map_prob[i] = best_probability(map[i]);
    head.bits(1, 1); head.bits(update_map, 1); head.bits(1, 1); head.bits(1, 1); // segments; their data is always sent, as absolute values
    for (int g = 0; g < VP8_SEGMENTS; g++) { head.bits(1, 1); head.bits(VP8_INDEX[segment_qp(qp, g)], 7); head.bits(0, 1); }
    for (int g = 0; g < VP8_SEGMENTS; g++) { head.bits(1, 1); head.bits(uint32_t(s.filter ? level_of(segment_qp(qp, g)) : 0), 6); head.bits(0, 1); }
    if (update_map) for (int p : map_prob) { head.bits(1, 1); head.bits(uint32_t(p), 8); }
    head.bits(0, 1); head.bits(uint32_t(s.filter ? std::max(1, level_of(qp)) : 0), 6); head.bits(0, 3); // the normal filter, sharpness 0
    head.bits(1, 1); head.bits(key, 1); if (key) { head.bits(0, 4); head.bits(0, 1); head.bits(1, 1); head.bits(uint32_t(-ZERO_MOTION_FILTER), 6); head.bits(1, 1); head.bits(0, 2); } // the filter depends on the mode; zero motion is the second of four
    head.bits(parts.size() == 4 ? 2 : 0, 2); head.bits(VP8_INDEX[std::clamp(qp, 0, 51)], 7); head.bits(0, 5);
    if (key) head.bits(1, 1); else { head.bits(0, 2); head.bits(0, 4); head.bits(0, 2); head.bits(1, 1); head.bits(1, 1); } // keep the probabilities; only the last picture is ever a reference
    for (int i = 0; i < 4 * 8 * 3; i++) for (int n = 0; n < 11; n++) {
        uint8_t &p = now.coeff[i][n]; const uint32_t *c = seen[i][n]; int flag = COEFF_UPDATE[i * 11 + n], b = best_probability(c);
        bool send = c[0] + c[1] && b != p && cost(c, p) - cost(c, b) > 8 + double(COSTS.bits[256 - flag]) - double(COSTS.bits[flag]); head.put(send, flag); if (send) { head.bits(uint32_t(b), 8); p = uint8_t(b); }
    }
    int coded_prob = best_probability(empty); head.bits(1, 1); head.bits(uint32_t(coded_prob), 8);
    if (!key) {
        const int INTRA = 1, LAST = 255; head.bits(INTRA, 8); head.bits(LAST, 8); head.bits(128, 8); head.bits(0, 2); memset(mv_seen, 0, sizeof mv_seen); std::vector<uint8_t> how(static_cast<size_t>(count)); Vector v[3]; int n[4];
        for (int i = 0; i < count; i++) { Vector m{mbs[i].mvx, mbs[i].mvy}; if (m == Vector{0, 0}) continue; survey(mbs, i % s.mbw, i / s.mbw, v, n); how[size_t(i)] = m == v[1] ? 1 : m == v[2] ? 2 : 3; if (how[size_t(i)] == 3) { component(nullptr, m.y - v[0].y, 0); component(nullptr, m.x - v[0].x, 1); } }
        for (int w = 0; w < 2; w++) for (int i = 0; i < 19; i++) { // seven bits each, so only even values
            const uint32_t *c = mv_seen[w][i]; int b = best_probability(c) >> 1, p = b ? b << 1 : 1, flag = MV_UPDATE[w][i]; bool send = c[0] + c[1] && p != now.mv[w][i] && cost(c, now.mv[w][i]) - cost(c, p) > 7 + double(COSTS.bits[256 - flag]) - double(COSTS.bits[flag]);
            head.put(send, flag); if (send) { head.bits(uint32_t(b), 7); now.mv[w][i] = uint8_t(p); }
        }
        for (int i = 0; i < count; i++) {
            const Macroblock &m = mbs[i]; if (update_map) { head.put(m.mode >> 1, map_prob[0]); head.put(m.mode & 1, map_prob[1 + (m.mode >> 1)]); }
            head.put(!m.nonzero && !m.modes[0], coded_prob); head.put(1, INTRA); head.put(0, LAST); survey(mbs, i % s.mbw, i / s.mbw, v, n); int h = how[size_t(i)];
            head.put(h != 0, MODE_CONTEXTS[n[0]][0]); if (!h) continue; head.put(h != 1, MODE_CONTEXTS[n[1]][1]); if (h == 1) continue; head.put(h != 2, MODE_CONTEXTS[n[2]][2]); if (h == 2) continue; head.put(0, MODE_CONTEXTS[n[3]][3]);
            component(&head, m.mvy - v[0].y, 0); component(&head, m.mvx - v[0].x, 1);
        }
    } else {
        const uint8_t SAME[4] = {0, 2, 3, 1}; std::vector<uint8_t> up(size_t(s.mbw) * 4), left(4); // the block directions that stand for DC, vertical, horizontal and true motion
        for (int i = 0; i < count; i++) {
            const Macroblock &m = mbs[i]; const Vp8Intra &c = intra[i]; int x = i % s.mbw; if (!x) std::fill(left.begin(), left.end(), uint8_t(0));
            head.put(m.mode >> 1, map_prob[0]); head.put(m.mode & 1, map_prob[1 + (m.mode >> 1)]); head.put(!m.nonzero && !m.modes[0], coded_prob);
            head.put(c.luma != 4, 145); if (c.luma != 4) { int k = c.luma; head.put(k > 1, 156); head.put(k & 1, k > 1 ? 128 : 163); } // 11.2
            for (int b = 0; b < 16; b++) {
                uint8_t &a = up[size_t(x * 4 + (b & 3))], &l = left[size_t(b >> 2)]; int k = c.luma == 4 ? c.modes[b] : SAME[c.luma];
                if (c.luma == 4) { const uint8_t *p = KEY_BLOCK_MODE + (a * 10 + l) * 9; static const int8_t WAY[10][13] = {{0,0,-1}, {0,1,1,0,-1}, {0,1,1,1,2,0,-1}, {0,1,1,1,2,1,3,0,4,0,-1}, {0,1,1,1,2,1,3,1,6,0,-1}, {0,1,1,1,2,1,3,0,4,1,5,0,-1}, {0,1,1,1,2,1,3,0,4,1,5,1,-1}, {0,1,1,1,2,1,3,1,6,1,7,0,-1}, {0,1,1,1,2,1,3,1,6,1,7,1,8}, {0,1,1,1,2,1,3,1,6,1,7,1,8}};
                    if (k < 8) for (const int8_t *q = WAY[k]; *q >= 0; q += 2) head.put(q[1], p[q[0]]); else { for (int j = 0; j < 12; j += 2) head.put(WAY[k][j + 1], p[WAY[k][j]]); head.put(k == 9, p[8]); } }
                a = l = uint8_t(k);
            }
            int k = c.chroma; head.put(k != 0, 142); if (k) { head.put(k != 1, 114); if (k != 1) head.put(k == 3, 183); }
        }
    }
    head.finish(); out.clear(); uint32_t tag = uint32_t(!key) | 1u << 4 | uint32_t(head.out.size()) << 5; for (int i = 0; i < 3; i++) out.push_back(uint8_t(tag >> i * 8));
    if (key) { const uint8_t start[7] = {0x9d, 0x01, 0x2a, uint8_t(s.width), uint8_t(s.width >> 8), uint8_t(s.height), uint8_t(s.height >> 8)}; out.insert(out.end(), start, start + 7); }
    out.insert(out.end(), head.out.begin(), head.out.end()); for (size_t i = 0; i < parts.size(); i++) { write_tokens(found[i], parts[i]); parts[i].finish(); }
    for (size_t i = 0; i + 1 < parts.size(); i++) for (int k = 0; k < 3; k++) out.push_back(uint8_t(parts[i].out.size() >> k * 8));
    for (auto &p : parts) out.insert(out.end(), p.out.begin(), p.out.end());
    return out;
}
