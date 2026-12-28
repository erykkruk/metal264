// Motion search of one 16x16 block by the 32 threads of a SIMD group, for HEVC and VP8. SPDX-License-Identifier: MIT
// One thread per block was three times slower: 32 searches of different length waited for each other.
struct Search { Pixels ref; int4 a, b; int st, w, h, x, y, px, py, lambda, reach; int2 pmv, best; int cost; }; // a, b: the eight source pixels of this thread
inline int own_sad(thread const Search &s, int2 at) { Pixels r = s.ref + (s.y + at.y + s.py) * s.st + s.x + at.x + s.px; return sum4(abs(s.a - load4(r)) + abs(s.b - load4(r + 4))); }
inline int whole_sad(thread const Search &s, int2 at) { return simd_sum(own_sad(s, at)); }
inline bool inside(thread const Search &s, int2 at) { int2 pos = int2(s.x, s.y) + at; return all(abs(at) <= s.reach) && all(pos >= 0) && all(pos <= int2(s.w, s.h) - 16); }
inline void try_whole(thread Search &s, int2 at) {
    if (!inside(s, at)) return;
    int c = whole_sad(s, at) + s.lambda * mv_bits(at * 4 - s.pmv); if (c < s.cost) { s.cost = c; s.best = at; }
}

// Whole samples first: no motion, what this block and its neighbours did in the last picture, then a shrinking diamond.
// Returns whether fractions are worth a look; `part` is then the first guess, in quarter samples from `mv`.
bool search_whole(thread Search &s, device const Macroblock *prev, int mb, int mx, int my, thread const FrameParams &p, float enough, int spare, thread int2 &mv, thread int2 &part) {
    try_whole(s, int2(0)); mv = 0; part = 0; if (s.cost <= int(256 * enough) + p.lambda * 8) return false;
    try_whole(s, (s.pmv + 2) >> 2);
    if (mx > 0) try_whole(s, (int2(prev[mb - 1].mvx, prev[mb - 1].mvy) + 2) >> 2);
    if (mx < p.mbw - 1) try_whole(s, (int2(prev[mb + 1].mvx, prev[mb + 1].mvy) + 2) >> 2);
    if (my > 0) try_whole(s, (int2(prev[mb - p.mbw].mvx, prev[mb - p.mbw].mvy) + 2) >> 2);
    if (my < p.mbh - 1) try_whole(s, (int2(prev[mb + p.mbw].mvx, prev[mb + p.mbw].mvy) + 2) >> 2);
    for (int step = 8; step >= 1;) {
        int2 c = s.best; try_whole(s, c + int2(step, 0)); try_whole(s, c - int2(step, 0)); try_whole(s, c + int2(0, step)); try_whole(s, c - int2(0, step));
        if (all(c == s.best)) step >>= 1;
    }
    mv = s.best * 4;
    // A parabola through the best position and its neighbours says where between the samples to look.
    int2 pos = int2(s.x, s.y) + s.best; if (any(pos < spare) || any(pos > int2(p.width, p.height) - 16 - spare - 1)) return false; // too near the edge for a fraction
    float m = float(whole_sad(s, s.best)), l = float(whole_sad(s, s.best - int2(1, 0))), r = float(whole_sad(s, s.best + int2(1, 0))), u = float(whole_sad(s, s.best - int2(0, 1))), d = float(whole_sad(s, s.best + int2(0, 1)));
    float2 bend = float2(l + r, u + d) - 2 * m, slope = float2(l - r, u - d); part = int2(rint(clamp(select(float2(0), 2 * slope / bend, bend > 0), -2.0f, 2.0f)));
    return true;
}

// ---- The four 8x8 quarters of the block, each with a vector of its own. A thread works for the quarter its pixels are
// in, so the four searches run side by side. ----
inline int quarter_of(uint t) { return int(t >> 4) * 2 + int(t & 1); }
template <class T> inline T quarter_sum(T v, int q) { vec<T, 4> s = simd_sum(select(vec<T, 4>(0), vec<T, 4>(v), int4(0, 1, 2, 3) == q)); return s[q]; }
inline int2 of_quarter(int2 mine, int q) { return simd_shuffle(mine, ushort((q >> 1) * 16 + (q & 1))); }
inline int part_bits(int2 mv, int2 whole) { int b = mv_bits(mv - whole); return all(mv == 0) ? min(b, 3) : b; } // a vector is near the one of the block or, at the edge of something that moves, zero
void try_part(thread Search &s, int q, int2 at, int2 whole, thread int2 &best, thread int &cost) {
    int2 pos = int2(s.x + (q & 1) * 8, s.y + (q >> 1) * 8) + at; bool ok = all(abs(at) <= s.reach) && all(pos >= 0) && all(pos <= int2(s.w, s.h) - 8);
    int c = quarter_sum(ok ? own_sad(s, at) : 0, q) + s.lambda * part_bits(at * 4, whole); if (ok && c < cost) { cost = c; best = at; }
}
// `mv` becomes the best whole-sample vector of this thread's quarter; returns the guess at its fraction.
int2 search_parts(thread Search &s, int q, device const Macroblock *prev, int mb, int mx, int my, thread const FrameParams &p, int2 whole, int spare, thread int2 &mv, thread bool &fraction) {
    int2 best = 0; int cost = INT_MAX; try_part(s, q, int2(0), whole, best, cost); try_part(s, q, (whole + 2) >> 2, whole, best, cost);
    int side = q & 1 ? (mx < p.mbw - 1 ? mb + 1 : mb) : mx > 0 ? mb - 1 : mb, line = q >> 1 ? (my < p.mbh - 1 ? mb + p.mbw : mb) : my > 0 ? mb - p.mbw : mb; // the blocks this quarter touches
    try_part(s, q, (int2(prev[mb].parts[q][0], prev[mb].parts[q][1]) + 2) >> 2, whole, best, cost); try_part(s, q, (int2(prev[side].mvx, prev[side].mvy) + 2) >> 2, whole, best, cost); try_part(s, q, (int2(prev[line].mvx, prev[line].mvy) + 2) >> 2, whole, best, cost);
    for (int step = 4, turns = 0; step >= 1 && turns < 8; turns++) { int2 c = best; try_part(s, q, c + int2(step, 0), whole, best, cost); try_part(s, q, c - int2(step, 0), whole, best, cost); try_part(s, q, c + int2(0, step), whole, best, cost); try_part(s, q, c - int2(0, step), whole, best, cost); if (simd_all(all(c == best))) step >>= 1; }
    mv = best * 4; int2 pos = int2(s.x + (q & 1) * 8, s.y + (q >> 1) * 8) + best; fraction = all(pos >= spare) && all(pos <= int2(s.w, s.h) - 8 - spare - 1); // not too near the edge
    int2 at = fraction ? best : int2(0); float m = float(quarter_sum(own_sad(s, at), q)), l = float(quarter_sum(own_sad(s, at - select(int2(0), int2(1, 0), fraction)), q)), r = float(quarter_sum(own_sad(s, at + select(int2(0), int2(1, 0), fraction)), q)), u = float(quarter_sum(own_sad(s, at - select(int2(0), int2(0, 1), fraction)), q)), d = float(quarter_sum(own_sad(s, at + select(int2(0), int2(0, 1), fraction)), q));
    float2 bend = float2(l + r, u + d) - 2 * m, slope = float2(l - r, u - d); return fraction ? int2(rint(clamp(select(float2(0), 2 * slope / bend, bend > 0), -2.0f, 2.0f))) : int2(0);
}
