// SPDX-License-Identifier: MIT
#include "cavlc.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
namespace {
// Table 9-5, [context][trailing ones][total coeff]: code length, then code value.
const uint8_t TOKEN_LEN[3][4][17] = {
    {{1,6,8,9,10,11,13,13,13,14,14,15,15,16,16,16,16},{0,2,6,8,9,10,11,13,13,14,14,15,15,15,16,16,16},{0,0,3,7,8,9,10,11,13,13,14,14,15,15,16,16,16},{0,0,0,5,6,7,8,9,10,11,13,14,14,15,15,16,16}},
    {{2,6,6,7,8,8,9,11,11,12,12,12,13,13,13,14,14},{0,2,5,6,6,7,8,9,11,11,12,12,13,13,14,14,14},{0,0,3,6,6,7,8,9,11,11,12,12,13,13,13,14,14},{0,0,0,4,4,5,6,6,7,9,11,11,12,13,13,13,14}},
    {{4,6,6,6,7,7,7,7,8,8,9,9,9,10,10,10,10},{0,4,5,5,5,5,6,6,7,8,8,9,9,9,10,10,10},{0,0,4,5,5,5,6,6,7,7,8,8,9,9,10,10,10},{0,0,0,4,4,4,4,4,5,6,7,8,8,9,10,10,10}}};
const uint8_t TOKEN_CODE[3][4][17] = {
    {{1,5,7,7,7,7,15,11,8,15,11,15,11,15,11,7,4},{0,1,4,6,6,6,6,14,10,14,10,14,10,1,14,10,6},{0,0,1,5,5,5,5,5,13,9,13,9,13,9,13,9,5},{0,0,0,3,3,4,4,4,4,4,12,12,8,12,8,12,8}},
    {{3,11,7,7,7,4,7,15,11,15,11,8,15,11,7,9,7},{0,2,7,10,6,6,6,6,14,10,14,10,14,10,11,8,6},{0,0,3,9,5,5,5,5,13,9,13,9,13,9,6,10,5},{0,0,0,5,4,6,8,4,4,4,12,8,12,12,8,1,4}},
    {{15,15,11,8,15,11,9,8,15,11,15,11,8,13,9,5,1},{0,14,15,12,10,8,14,10,14,14,10,14,10,7,12,8,4},{0,0,13,14,11,9,13,9,13,10,13,9,13,9,11,7,3},{0,0,0,12,11,10,9,8,13,12,12,12,8,12,10,6,2}}};
const uint8_t DC_TOKEN_LEN[4][5] = {{2,6,6,6,6},{0,1,6,7,8},{0,0,3,7,8},{0,0,0,6,7}};
const uint8_t DC_TOKEN_CODE[4][5] = {{1,7,4,3,2},{0,1,6,3,3},{0,0,1,2,2},{0,0,0,5,0}};
// Tables 9-7 and 9-8, [total coeff - 1][total zeros].
const uint8_t ZEROS_LEN[15][16] = {{1,3,3,4,4,5,5,6,6,7,7,8,8,9,9,9},{3,3,3,3,3,4,4,4,4,5,5,6,6,6,6},{4,3,3,3,4,4,3,3,4,5,5,6,5,6},{5,3,4,4,3,3,3,4,3,4,5,5,5},{4,4,4,3,3,3,3,3,4,5,4,5},
    {6,5,3,3,3,3,3,3,4,3,6},{6,5,3,3,3,2,3,4,3,6},{6,4,5,3,2,2,3,3,6},{6,6,4,2,2,3,2,5},{5,5,3,2,2,2,4},{4,4,3,3,1,3},{4,4,2,1,3},{3,3,1,2},{2,2,1},{1,1}};
const uint8_t ZEROS_CODE[15][16] = {{1,3,2,3,2,3,2,3,2,3,2,3,2,3,2,1},{7,6,5,4,3,5,4,3,2,3,2,3,2,1,0},{5,7,6,5,4,3,4,3,2,3,2,1,1,0},{3,7,5,4,6,5,4,3,3,2,2,1,0},{5,4,3,7,6,5,4,3,2,1,1,0},
    {1,1,7,6,5,4,3,2,1,1,0},{1,1,5,4,3,3,2,1,1,0},{1,1,1,3,3,2,2,1,0},{1,0,1,3,2,1,1,1},{1,0,1,3,2,1,1},{0,1,1,2,1,3},{0,1,1,1,1},{0,1,1,1},{0,1,1},{0,1}};
const uint8_t DC_ZEROS_LEN[3][4] = {{1,2,3,3},{1,2,2},{1,1}}, DC_ZEROS_CODE[3][4] = {{1,1,1,0},{1,1,0},{1,0}};
// Table 9-10, [min(zeros left, 7) - 1][run before].
const uint8_t RUN_LEN[7][15] = {{1,1},{1,2,2},{2,2,2,2},{2,2,2,3,3},{2,2,3,3,3,3},{2,3,3,3,3,3,3},{3,3,3,3,3,3,3,4,5,6,7,8,9,10,11}};
const uint8_t RUN_CODE[7][15] = {{1,0},{1,1,0},{3,2,1,0},{3,2,1,1,0},{3,2,3,2,1,0},{3,0,1,3,2,5,4},{7,6,5,4,3,2,1,1,1,1,1,1,1,1,1}};
// Table 9-4, inter column: coded_block_pattern -> codeNum.
const uint8_t CBP_INTER[48] = {0,2,3,7,4,8,17,13,5,18,9,14,10,15,16,11,1,32,33,36,34,37,44,40,35,45,38,41,39,42,43,19,6,24,25,20,26,21,46,28,27,47,22,29,23,30,31,12};
// Table 9-4, Intra_4x4 column.
const uint8_t CBP_INTRA[48] = {3,29,30,17,31,18,37,8,32,38,19,9,20,10,11,2,16,33,34,21,35,22,39,4,36,40,23,5,24,6,7,1,41,42,43,25,44,26,46,12,45,47,27,13,28,14,15,0};
const uint8_t LUMA_ORDER[16] = {0,1,4,5,2,3,6,7,8,9,12,13,10,11,14,15};
const int PPS_QP = 26, FRAME_NUM_BITS = 8;
int median(int a, int b, int c) { return std::max(std::min(a, b), std::min(std::max(a, b), c)); }
}
void Cavlc::Bits::put(uint32_t v, int len) {
    acc = (acc << len) | v; n += len;
    while (n >= 8) { n -= 8; b.push_back(uint8_t(acc >> n)); }
}
void Cavlc::Bits::ue(uint32_t v) { int len = 32 - __builtin_clz(v + 1); if (len > 1) put(0, len - 1); put(v + 1, len); }
void Cavlc::Bits::se(int v) { ue(v > 0 ? 2 * v - 1 : -2 * v); }
void Cavlc::Bits::end() { put(1, 1); if (n) put(0, 8 - n); }
Cavlc::Cavlc(const Stream &st) : s(st), luma_n(size_t(st.mbw * st.mbh * 16)), chroma_n(size_t(st.mbw * st.mbh * 8)), mvs(size_t(st.mbw * st.mbh * 2)) {}
void Cavlc::nal(int header, Bits &bits) {
    static const uint8_t start[4] = {0, 0, 0, 1}; out.insert(out.end(), start, start + 4); out.push_back(uint8_t(header));
    int zeros = 0;
    for (uint8_t v : bits.b) { if (zeros == 2 && v <= 3) { out.push_back(3); zeros = 0; } out.push_back(v); zeros = v ? 0 : zeros + 1; }
    bits.b.clear(); bits.acc = 0; bits.n = 0;
}
void Cavlc::parameter_sets() {
    static const struct { int mbs_per_s, mbs, idc; } LEVELS[] = {{11880, 396, 20}, {40500, 1620, 30}, {108000, 3600, 31}, {245760, 8192, 40}, {522240, 8704, 42}, {983040, 36864, 51}, {2073600, 36864, 52}};
    int mbs = s.mbw * s.mbh, level = 52; for (auto &l : LEVELS) if (mbs <= l.mbs && mbs * s.fps <= l.mbs_per_s) { level = l.idc; break; }
    // Baseline with constraint_set0..2: the stream also fits Main and Extended, and 42e0xx is the id every WebRTC peer
    // knows. The same stream is a legal High one that uses none of High's extra tools (4:2:0, 8 bit, no matrices).
    if (s.high) { w.put(100, 8); w.put(0, 8); } else { w.put(66, 8); w.put(0xE0, 8); }
    w.put(uint32_t(level), 8); w.ue(0); if (s.high) { w.ue(1); w.ue(0); w.ue(0); w.put(0, 2); }
    w.ue(FRAME_NUM_BITS - 4); w.ue(2); w.ue(1); w.put(0, 1); w.ue(uint32_t(s.mbw - 1)); w.ue(uint32_t(s.mbh - 1)); w.put(1, 1); w.put(1, 1);
    int cx = (s.mbw * 16 - s.width) / 2, cy = (s.mbh * 16 - s.height) / 2; w.put(cx || cy, 1); if (cx || cy) { w.ue(0); w.ue(uint32_t(cx)); w.ue(0); w.ue(uint32_t(cy)); }
    w.put(1, 1); w.put(0, 2);                                             // VUI: no aspect ratio, no overscan
    w.put(1, 1); w.put(5, 3); w.put(0, 1); w.put(1, 1); w.put(1, 8); w.put(1, 8); w.put(1, 8); // BT.709, limited range
    w.put(0, 1); w.put(1, 1); w.put(0, 16); w.put(1, 16); w.put(0, 16); w.put(uint32_t(s.fps * 2), 16); w.put(1, 1); // fixed frame rate
    w.put(0, 3); w.put(1, 1); w.put(1, 1); w.ue(0); w.ue(0); w.ue(16); w.ue(16); w.ue(0); w.ue(1); // no reordering: decoders output at once
    w.end(); nal(0x67, w);
    w.ue(0); w.ue(0); w.put(0, 2); w.ue(0); w.ue(0); w.ue(0); w.put(0, 3); w.se(PPS_QP - 26); w.se(0); w.se(0); w.put(1, 1); w.put(0, 2); w.end(); nal(0x68, w);
}
// nc: neighbour context, or -1 for chroma DC.
void Cavlc::block(const int16_t *c, int max, int nc, int *total_out) {
    int level[16], run[16], total = 0, zeros = 0, last = max - 1; while (last >= 0 && !c[last]) last--;
    for (int i = last, r = 0; i >= 0; i--) { if (c[i]) { if (total) run[total - 1] = r; level[total++] = c[i]; r = 0; } else { r++; zeros++; } if (!i) run[total - 1] = r; }
    if (total_out) *total_out = total;
    int ones = 0; while (ones < 3 && ones < total && std::abs(level[ones]) == 1) ones++;
    if (nc < 0) w.put(DC_TOKEN_CODE[ones][total], DC_TOKEN_LEN[ones][total]);
    else if (nc >= 8) w.put(total ? uint32_t((total - 1) << 2 | ones) : 3, 6);
    else { int t = nc < 2 ? 0 : nc < 4 ? 1 : 2; w.put(TOKEN_CODE[t][ones][total], TOKEN_LEN[t][ones][total]); }
    if (!total) return;
    for (int i = 0; i < ones; i++) w.put(level[i] < 0, 1);
    int suffix = total > 10 && ones < 3 ? 1 : 0;
    for (int i = ones; i < total; i++) {
        int code = level[i] > 0 ? 2 * level[i] - 2 : -2 * level[i] - 1; if (i == ones && ones < 3) code -= 2;
        if (!suffix && code < 14) w.put(1, code + 1);
        else if (!suffix && code < 30) { w.put(1, 15); w.put(uint32_t(code - 14), 4); }
        else if (suffix && code < 15 << suffix) { w.put(1, (code >> suffix) + 1); w.put(uint32_t(code & ((1 << suffix) - 1)), suffix); }
        else { w.put(1, 16); w.put(uint32_t(code - (suffix ? 15 << suffix : 30)), 12); }
        if (!suffix) suffix = 1;
        if (std::abs(level[i]) > 3 << (suffix - 1) && suffix < 6) suffix++;
    }
    if (total < max) { if (nc < 0) w.put(DC_ZEROS_CODE[total - 1][zeros], DC_ZEROS_LEN[total - 1][zeros]); else w.put(ZEROS_CODE[total - 1][zeros], ZEROS_LEN[total - 1][zeros]); }
    for (int i = 0; i < total - 1 && zeros > 0; i++) { int t = std::min(zeros, 7) - 1; w.put(RUN_CODE[t][run[i]], RUN_LEN[t][run[i]]); zeros -= run[i]; }
}
const std::vector<uint8_t> &Cavlc::frame(Macroblock *mbs, const int16_t *coefs, bool idr, int frame_num, int idr_id, int qp, bool deblock) {
    out.clear(); if (idr) parameter_sets();
    w.ue(0); w.ue(idr ? 7 : 5); w.ue(0); w.put(uint32_t(frame_num) & ((1 << FRAME_NUM_BITS) - 1), FRAME_NUM_BITS);
    if (idr) { w.ue(uint32_t(idr_id)); w.put(0, 2); } else { w.put(0, 1); w.put(0, 1); w.put(0, 1); }
    w.se(qp - PPS_QP); w.ue(deblock ? 0 : 1); if (deblock) { w.se(0); w.se(0); }
    const int bw = s.mbw; int skip = 0, last_qp = qp;
    for (int my = 0; my < s.mbh; my++) for (int mx = 0; mx < bw; mx++) {
        int mb = my * bw + mx; Macroblock &m = mbs[mb]; uint8_t *ln = &luma_n[size_t(mb) * 16], *cn = &chroma_n[size_t(mb) * 8]; bool left = mx > 0, top = my > 0;
        std::memset(ln, 0, 16); std::memset(cn, 0, 8);
        int wanted_qp = m.qp; if (!idr && !m.cbp) m.qp = uint8_t(last_qp); // without a residual a decoder keeps the previous QP
        if (!idr) {
            int16_t *mv = &mvs[size_t(mb) * 2]; mv[0] = m.mvx; mv[1] = m.mvy; bool corner = top && mx < bw - 1, diag = top && left;
            const int16_t zero[2] = {0, 0}, *a = left ? mv - 2 : zero, *b = top ? mv - 2 * bw : zero, *c = corner ? mv - 2 * bw + 2 : diag ? mv - 2 * bw - 2 : zero;
            int px, py, refs = left + top + (corner || diag);
            if (refs == 1) { const int16_t *o = left ? a : top ? b : c; px = o[0]; py = o[1]; } else { px = median(a[0], b[0], c[0]); py = median(a[1], b[1], c[1]); }
            bool still = !left || !top || !(a[0] | a[1]) || !(b[0] | b[1]);
            if (!m.cbp && m.mvx == (still ? 0 : px) && m.mvy == (still ? 0 : py)) { skip++; continue; }
            w.ue(uint32_t(skip)); skip = 0; w.ue(0); w.se(m.mvx - px); w.se(m.mvy - py); w.ue(CBP_INTER[m.cbp]); if (!m.cbp) continue;
        } else if (m.type == MB_INTRA4) {
            w.ue(0); auto mode_of = [](const Macroblock &o, int b) { return int(o.modes[b >> 3] >> ((b & 7) * 4)) & 15; };
            for (int i = 0; i < 16; i++) {
                int b = LUMA_ORDER[i], bx = b & 3, by = b >> 2, na = bx ? mode_of(m, b - 1) : left ? mode_of(mbs[mb - 1], b + 3) : -1, nb = by ? mode_of(m, b - 4) : top ? mode_of(mbs[mb - bw], b + 12) : -1;
                int likely = na < 0 || nb < 0 ? 2 : std::min(na, nb), mode = mode_of(m, b); w.put(mode == likely, 1); if (mode != likely) w.put(uint32_t(mode < likely ? mode : mode - 1), 3);
            }
            w.ue(m.chroma_mode); w.ue(CBP_INTRA[m.cbp]); if (!m.cbp) { m.qp = uint8_t(last_qp); continue; }
        } else { w.ue(uint32_t(1 + m.mode + 4 * (m.cbp >> 4) + ((m.cbp & 15) ? 12 : 0))); w.ue(m.chroma_mode); }
        w.se(wanted_qp - last_qp); last_qp = wanted_qp; const int16_t *co = coefs + size_t(mb) * COEF_PER_MB;
        auto context = [&](const uint8_t *n, int here, int width, bool l, bool t, int x, int y, int per, int rows) {
            int na = x ? n[here - 1] : l ? n[here - per + width - 1] : -1, nb = y ? n[here - width] : t ? n[here - per * bw + width * (rows - 1)] : -1;
            return na >= 0 && nb >= 0 ? (na + nb + 1) >> 1 : na >= 0 ? na : nb >= 0 ? nb : 0; };
        bool dc = m.type == MB_INTRA16; if (dc) block(co + COEF_LUMA_DC, 16, context(ln, 0, 4, left, top, 0, 0, 16, 4), nullptr);
        for (int i = 0; i < 16; i++) {
            if (!((m.cbp >> (i >> 2)) & 1)) continue;
            int r = LUMA_ORDER[i], n = 0, nc = context(ln, r, 4, left, top, r & 3, r >> 2, 16, 4);
            if (dc) block(co + r * 16 + 1, 15, nc, &n); else block(co + r * 16, 16, nc, &n);
            ln[r] = uint8_t(n);
        }
        if (m.cbp >> 4) for (int pl = 0; pl < 2; pl++) block(co + COEF_CHROMA_DC + pl * 4, 4, -1, nullptr);
        if (m.cbp >> 5) for (int pl = 0; pl < 2; pl++) for (int i = 0; i < 4; i++) {
            int n = 0; block(co + COEF_CHROMA_AC + (pl * 4 + i) * 16 + 1, 15, context(cn + pl * 4, i, 2, left, top, i & 1, i >> 1, 8, 2), &n); cn[pl * 4 + i] = uint8_t(n);
        }
    }
    if (skip) w.ue(uint32_t(skip));
    w.end(); nal(idr ? 0x65 : 0x41, w); return out;
}
