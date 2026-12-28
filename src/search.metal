// Motion search of one 16x16 block by the 32 threads of a SIMD group, for HEVC and VP8. SPDX-License-Identifier: MIT
// One thread per block was three times slower: 32 searches of different length waited for each other.
struct Search { Pixels ref; int4 a, b; int st, w, h, x, y, px, py, lambda, reach; int2 pmv, best; int cost; }; // a, b: the eight source pixels of this thread
inline int whole_sad(thread const Search &s, int2 at) {
    Pixels r = s.ref + (s.y + at.y + s.py) * s.st + s.x + at.x + s.px; return simd_sum(sum4(abs(s.a - load4(r)) + abs(s.b - load4(r + 4))));
}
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
