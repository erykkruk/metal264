// HEVC kernels, written from ITU-T H.265. A 16x16 CTB is one coding unit or four, each with its own motion vector, and
// its residual is a tree of 16x16, 8x8 and 4x4 transforms. SPDX-License-Identifier: MIT
// How Macroblock is used here: mode = 1 when there are edges inside (split transforms or units) + 2 when there are four
// units, chroma_mode = which 8x8 blocks have 4x4 transforms, parts = the vectors of four units, nonzero = coded 4x4 luma blocks, modes[0] = coded chroma
// quadrants (Cb in bits 0-3, Cr in 4-7), modes[1] = the QP of every 8x8 block, filled in by the CPU.
constant float INTER_ROUND = 0.3; // the rounding offset of quantization
// What the entropy coder needs, roughly, for the choices between coding and dropping.
constant float BITS_ONE = 3.2, BITS_MORE = 3.5, BITS_FAR = 2.0, BITS_GROUP = 4.3, BITS_BLOCK = 6.7, BITS_SPLIT = 3.0, BITS_SMALL = 3.0, BITS_BLOCK_4 = 3.0, BITS_UNITS = 10.0;
constant float PARTS_FROM = 1.0; // a mean difference from which quarter blocks are tried
constant float LAMBDA_SQUARES = 0.8, LAMBDA_SUMS = 1.4; // the price of a bit in squared and in absolute differences, at QP 12
constant float SAME_BLOCK = 2.9, SAME_LOW = 19.0, SAME_LOW_CHROMA = 10.0; // below these many steps a difference is not coded
constant float STILL_ENOUGH = 1.8; // a mean difference with which no search is started
constant int SPARE = 5, REACH = 2048; // samples around a block that interpolation may read; the longest vector
inline FrameParams with_qp(FrameParams p, int qp) { p.qp = qp; p.qpc = HEVC_CHROMA_QP[qp]; p.lambda = max(1, int(rint(LAMBDA_SUMS * exp2(float(qp - 12) / 6)))); return p; }
inline float step_of(int qp) { return exp2(float(qp - 4) / 6); }
inline float rd_lambda(int qp) { return LAMBDA_SQUARES * exp2(float(qp - 12) / 3); }

// ---- Pass 1: CTBs that did not change are copied, the rest go to a work list. ----
// A small difference that is the same everywhere survives a 16x16 transform, so the low frequencies are checked
// as well as the sum of every 4x4 block.
inline float low_frequencies(thread int4 *sums) {
    for (int pass = 0; pass < 2; pass++) { int4 a = sums[0] + sums[1], b = sums[0] - sums[1], c = sums[2] + sums[3], d = sums[2] - sums[3]; sums[0] = a + c; sums[1] = a - c; sums[2] = b + d; sums[3] = b - d; transpose4(sums); }
    int4 m = max(max(abs(sums[0]), abs(sums[1])), max(abs(sums[2]), abs(sums[3]))); return float(max(max(m.x, m.y), max(m.z, m.w)));
}
kernel void classify(constant FrameParams &frame [[buffer(0)]], Pixels src [[buffer(1)]], Pixels ref [[buffer(2)]], device uchar *rec [[buffer(3)]],
                     device Macroblock *mbs [[buffer(4)]], device atomic_uint *count [[buffer(5)]], device uint *list [[buffer(6)]],
                     device const Macroblock *prev [[buffer(8)]], Pixels before [[buffer(12)]], uint2 id [[thread_position_in_grid]]) {
    int st = frame.width, ls = int(id.y) * 16 * st + int(id.x) * 16; int still = still_count(frame, src + ls, before + ls, prev[int(id.y) * frame.mbw + int(id.x)].still_frames);
    FrameParams p = with_qp(frame, adaptive_qp(frame, src + ls, still)); int cs = st * p.height + int(id.y) * 8 * st + int(id.x) * 16; float q = step_of(p.qp), qc = step_of(p.qpc);
    int worst = 0, cworst = 0; int4 sums[4], csums[2] = {0, 0};
    for (int b = 0; b < 4; b++) {
        int4 s = 0, t = 0;
        for (int y = b * 4; y < b * 4 + 4; y++) for (int x = 0; x < 16; x += 4) { int4 d = load4(src + ls + y * st + x) - load4(ref + ls + y * st + x); s[x >> 2] += sum4(abs(d)); t[x >> 2] += sum4(d); }
        sums[b] = t; worst = max(worst, max(max(s.x, s.y), max(s.z, s.w)));
    }
    for (int b = 0; b < 2; b++) {
        int4 s = 0;
        for (int y = b * 4; y < b * 4 + 4; y++) for (int x = 0; x < 16; x += 4) { int4 d = load4(src + cs + y * st + x) - load4(ref + cs + y * st + x), a = abs(d); int h = (x >> 3) * 2; s[h] += a.x + a.z; s[h + 1] += a.y + a.w; csums[b][h] += d.x + d.z; csums[b][h + 1] += d.y + d.w; }
        cworst = max(cworst, max(max(s.x, s.y), max(s.z, s.w)));
    }
    int4 u = csums[0], v = csums[1], c0 = int4(u.x + u.z, u.x - u.z, u.y + u.w, u.y - u.w), c1 = int4(v.x + v.z, v.x - v.z, v.y + v.w, v.y - v.w), cm = max(abs(c0 + c1), abs(c0 - c1));
    bool changed = float(worst) >= SAME_BLOCK * q || float(cworst) >= SAME_BLOCK * qc || low_frequencies(sums) >= SAME_LOW * q || float(max(max(cm.x, cm.y), max(cm.z, cm.w))) >= SAME_LOW_CHROMA * qc;
    uint mb = id.y * uint(p.mbw) + id.x; Macroblock m = {}; m.qp = uchar(p.qp); m.still_frames = uchar(still); put(mbs[mb], m);
    if (changed) { list[atomic_fetch_add_explicit(count, 1, memory_order_relaxed)] = mb; return; }
    for (int y = 0; y < 16; y++) *(device packed_uint4 *)(rec + ls + y * st) = *(device const packed_uint4 *)(ref + ls + y * st);
    for (int y = 0; y < 8; y++) *(device packed_uint4 *)(rec + cs + y * st) = *(device const packed_uint4 *)(ref + cs + y * st);
}
kernel void indirect_args(device const uint *count [[buffer(5)]], device uint *args [[buffer(10)]]) { args[0] = *count; args[1] = 1; args[2] = 1; }

// ---- Pass 2: motion search, residual and reconstruction of one listed CTB. The 32 threads of a SIMD group share
// the work on it. (One thread per CTB was three times slower: 32 searches of different length waited for each other.)
constant float TAPS[4][8] = {{0,0,0,64,0,0,0,0}, {-1,4,-10,58,17,-5,1,0}, {-1,4,-11,40,40,-11,4,-1}, {0,1,-5,17,58,-10,4,-1}}; // 8.5.3.3.3.1
constant float CTAPS[8][4] = {{0,64,0,0}, {-2,58,10,-2}, {-4,54,16,-2}, {-6,46,28,-4}, {-4,36,36,-4}, {-4,28,46,-6}, {-2,16,54,-4}, {-2,10,58,-2}};
// ---- Transforms (8.6.4.2) with the symmetry of the matrix taken out. Floats are the fast path of this GPU, and
// every sum here stays far below 2^24, so they are exact: a residual of 8 bits cannot make larger coefficients. ----
inline void forward_4(thread float *x) { float a = x[0] + x[3], b = x[1] + x[2], c = x[0] - x[3], d = x[1] - x[2]; x[0] = 64 * (a + b); x[2] = 64 * (a - b); x[1] = 83 * c + 36 * d; x[3] = 36 * c - 83 * d; }
inline void forward_8(thread float *x) {
    float e[4], o[4]; for (int i = 0; i < 4; i++) { e[i] = x[i] + x[7 - i]; o[i] = x[i] - x[7 - i]; }
    forward_4(e); for (int i = 0; i < 4; i++) x[i * 2] = e[i];
    for (int k = 0; k < 4; k++) { float s = 0; for (int i = 0; i < 4; i++) s += float(DCT16[k * 4 + 2][i]) * o[i]; x[k * 2 + 1] = s; }
}
inline void forward_16(thread float *x) {
    float e[8], o[8]; for (int i = 0; i < 8; i++) { e[i] = x[i] + x[15 - i]; o[i] = x[i] - x[15 - i]; }
    forward_8(e); for (int i = 0; i < 8; i++) x[i * 2] = e[i];
    for (int k = 0; k < 8; k++) { float s = 0; for (int i = 0; i < 8; i++) s += float(DCT16[k * 2 + 1][i]) * o[i]; x[k * 2 + 1] = s; }
}
inline void inverse_4(thread float *x) { float a = 64 * (x[0] + x[2]), b = 64 * (x[0] - x[2]), c = 83 * x[1] + 36 * x[3], d = 36 * x[1] - 83 * x[3]; x[0] = a + c; x[1] = b + d; x[2] = b - d; x[3] = a - c; }
inline void inverse_8(thread float *x) {
    float e[4], o[4]; for (int i = 0; i < 4; i++) { e[i] = x[i * 2]; float s = 0; for (int k = 0; k < 4; k++) s += float(DCT16[k * 4 + 2][i]) * x[k * 2 + 1]; o[i] = s; }
    inverse_4(e); for (int i = 0; i < 4; i++) { x[i] = e[i] + o[i]; x[7 - i] = e[i] - o[i]; }
}
inline void inverse_16(thread float *x) {
    float e[8], o[8]; for (int i = 0; i < 8; i++) { e[i] = x[i * 2]; float s = 0; for (int k = 0; k < 8; k++) s += float(DCT16[k * 2 + 1][i]) * x[k * 2 + 1]; o[i] = s; }
    inverse_8(e); for (int i = 0; i < 8; i++) { x[i] = e[i] + o[i]; x[15 - i] = e[i] - o[i]; }
}
inline void forward_1d(thread float *x, int n) { if (n == 16) forward_16(x); else if (n == 8) forward_8(x); else forward_4(x); }
inline void inverse_1d(thread float *x, int n) { if (n == 16) inverse_16(x); else if (n == 8) inverse_8(x); else inverse_4(x); }
inline float halves(float v, float unit) { return floor((v + unit / 2) / unit); } // the rounded shifts of the specification

// Codes a 16x16 area as blocks of NxN samples, `rows` x 16 of it. Thread t takes line t of the blocks. Returns, for every
// block, the rate-distortion cost of the better of coding and dropping its residual; bit b of `coded` says which.
typedef threadgroup float *Work; typedef threadgroup short *Levels;
template <int N> void code_area(Work res, Work tmp, Levels level, Work back, int rows, int qp, float lambda, uint t, thread float4 &cost, thread uint &coded) {
    const int log2n = N == 16 ? 4 : N == 8 ? 3 : 2, across = 16 / N, lines = rows * across; bool on = int(t) < lines; int bx = int(t) / rows * N, y = int(t) % rows, by = y / N * N; float x[N];
    const float s1 = float(1 << (log2n - 1)), s2 = float(1 << (log2n + 6)), gain = float(1 << (7 - log2n)); // gain: how much larger a coefficient is than in an orthonormal transform
    for (int i = 0; i < N; i++) x[i] = on ? res[y * 16 + bx + i] : 0;
    forward_1d(x, N); if (on) for (int i = 0; i < N; i++) tmp[(by + i) * 16 + bx + (y - by)] = halves(x[i], s1); // transposed inside the block
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Now a line is a column of the block: x[v] is the coefficient of vertical frequency v and horizontal frequency k.
    int k = y - by; for (int i = 0; i < N; i++) x[i] = on ? tmp[(by + k) * 16 + bx + i] : 0;
    forward_1d(x, N); float step = float(HEVC_DEQUANT[qp % 6] << (qp / 6)) / float(1 << (log2n - 1)), q[N]; float gained = 0, bits = 0; bool any = false; // the step of dequantization, before its rounding
    for (int g = 0; g < N; g += 4) {
        float won = 0, paid = 0; 
        for (int v = g; v < g + 4; v++) {
            float c = halves(x[v], s2), a = abs(c), l = floor(a / step + INTER_ROUND); q[v] = c < 0 ? -l : l; if (l == 0) continue;
            float d = a - l * step; won += a * a - d * d; paid += (l == 1 ? BITS_ONE : BITS_MORE + 2 * log2(l)) + BITS_FAR * float(k + v) / float(N);
        }
        won = quad_sum(won) / (gain * gain); paid = quad_sum(paid) + BITS_GROUP; bool keep = won > lambda * paid; // a 4x4 group of coefficients stays only when it is worth its bits
        for (int v = g; v < g + 4; v++) if (!keep) q[v] = 0;
        if (keep && (t & 3) == 0) { gained += won; bits += paid; any = true; }
    }
    // Every block spans N lines of threads; collect its totals.
    float4 g4 = 0, b4 = 0; int block = by / N * across + bx / N; if (N > 4) { for (int b = 0; b < 4; b++) { g4[b] = simd_sum(on && block == b ? gained : 0); b4[b] = simd_sum(on && block == b ? bits : 0); } }
    uint mine = on && any ? 1u << block : 0; coded = simd_or(mine);
    if (N == 4) { // a block is a quad group here; the costs are summed for the left and the right half
        bool use = quad_sum(gained) > lambda * (quad_sum(bits) + BITS_BLOCK_4); float own = use && any ? lambda * (bits + BITS_BLOCK_4) - gained : 0; coded = simd_or(use ? mine : 0u); cost = float4(simd_sum(on && bx < 8 ? own : 0), simd_sum(on && bx >= 8 ? own : 0), 0, 0);
    }
    if (N > 4) for (int b = 0; b < 4; b++) { bool use = (coded >> b & 1) && g4[b] > lambda * (b4[b] + BITS_BLOCK); if (!use) coded &= ~(1u << b); cost[b] = use ? lambda * (b4[b] + BITS_BLOCK) - g4[b] : 0; } // relative to dropping it
    bool live = on && (coded >> block & 1);
    for (int i = 0; i < N; i++) { float l = live ? q[i] : 0; if (on) level[(by + i) * 16 + bx + k] = short(l); float d = l * float(HEVC_DEQUANT[qp % 6] << (qp / 6)); x[i] = clamp(floor((d + float(1 << (log2n - 1) >> 1)) / float(1 << (log2n - 1))), -32768.0f, 32767.0f); }
    if (!coded) { threadgroup_barrier(mem_flags::mem_threadgroup); return; }
    inverse_1d(x, N); if (on) for (int i = 0; i < N; i++) tmp[(by + i) * 16 + bx + k] = clamp(halves(x[i], 128), -32768.0f, 32767.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < N; i++) x[i] = on ? tmp[y * 16 + bx + i] : 0;
    inverse_1d(x, N); if (on) for (int i = 0; i < N; i++) back[y * 16 + bx + i] = halves(x[i], 4096);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void encode_inter(constant FrameParams &frame [[buffer(0)]], Pixels src [[buffer(1)]], Pixels ref [[buffer(2)]], device uchar *rec [[buffer(3)]],
                         device Macroblock *mbs [[buffer(4)]], device const uint *list [[buffer(6)]],
                         device short *coefs [[buffer(7)]], device const Macroblock *prev [[buffer(8)]], uint item [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                         Work rows [[threadgroup(0)]], Work res [[threadgroup(1)]], Work tmp [[threadgroup(2)]], Work back [[threadgroup(3)]], Levels level [[threadgroup(4)]]) {
    int mb = int(list[item]); FrameParams p = with_qp(frame, mbs[mb].qp); int mx = mb % p.mbw, my = mb / p.mbw, st = p.width, ls = my * 16 * st + mx * 16, uv = st * p.height, cs = uv + my * 8 * st + mx * 16;
    int px = int(t & 1) * 8, py = int(t >> 1); // the eight pixels of this thread
    Search s = {ref, load4(src + ls + py * st + px), load4(src + ls + py * st + px + 4), st, p.width, p.height, mx * 16, my * 16, px, py, p.lambda, REACH, int2(prev[mb].mvx, prev[mb].mvy), int2(0), INT_MAX};
    int2 mv = 0, part = 0; bool moving = search_whole(s, prev, mb, mx, my, p, STILL_ENOUGH, SPARE, mv, part); float4 a = 0, b = 0; float lowest = float(s.cost);
    // The horizontal half of the interpolation for three neighbouring vectors, one row more on each side than one needs.
    if (moving) {
        int2 centre = mv + part; const int ROWS = 25; int top = my * 16 + (centre.y >> 2) - 4; // rows[column][y][x]
        for (int i = int(t); i < ROWS * 4; i += 32) for (int c = 0; c < 3; c++) {
            int vx = centre.x + c - 1, y = i / 4, x = (i & 3) * 4, f = vx & 3; float4 v = 0; Pixels r = ref + (top + y) * st + mx * 16 + (vx >> 2) + x; if (f == 0) v = 64 * float4(load4(r)); else for (int k = 0; k < 8; k++) v += TAPS[f][k] * float4(load4(r + k - 3));
            for (int k = 0; k < 4; k++) rows[(c * ROWS + y) * 16 + x + k] = v[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); lowest = INFINITY;
        for (int i = 0; i < 9; i++) {
            int c = i % 3, vy = centre.y + i / 3 - 1, f = vy & 3, at = (c * ROWS + (vy >> 2) - (centre.y >> 2) + 1 + py) * 16 + px; float4 u = 0, v = 0; // rows y - 3 to y + 4
            for (int k = 0; k < 8; k++) { float w = TAPS[f][k]; threadgroup float *r = rows + at + k * 16; u += w * float4(r[0], r[1], r[2], r[3]); v += w * float4(r[4], r[5], r[6], r[7]); }
            u = clamp(floor((floor(u / 64) + 32) / 64), 0.0f, 255.0f); v = clamp(floor((floor(v / 64) + 32) / 64), 0.0f, 255.0f);
            int2 w = int2(centre.x + c - 1, vy); float cost = simd_sum(dot(abs(u - float4(s.a)), float4(1)) + dot(abs(v - float4(s.b)), float4(1))) + float(p.lambda * mv_bits(w - s.pmv));
            if (cost < lowest) { lowest = cost; mv = w; a = u; b = v; }
        }
    } else { Pixels r = ref + (my * 16 + (mv.y >> 2) + py) * st + mx * 16 + (mv.x >> 2) + px; a = float4(load4(r)); b = float4(load4(r + 4)); }
    // The same for the four quarters, eight threads each: rows[quarter][column][y][x].
    int2 mvs[4] = {mv, mv, mv, mv}; bool units = false; int quarter = quarter_of(t);
    if (lowest > 256 * PARTS_FROM + float(p.lambda * 8)) {
        int2 at4 = int2(mx * 16 + (quarter & 1) * 8, my * 16 + (quarter >> 1) * 8), own; bool fraction; int2 guess = search_parts(s, quarter, prev, mb, mx, my, p, mv, SPARE, own, fraction), centre = own + guess; const int ROWS = 17; int lane = int(t >> 1 & 7), top = at4.y + (centre.y >> 2) - 4;
        for (int i = lane; i < ROWS * 2; i += 8) for (int c = 0; c < 3; c++) {
            int vx = centre.x + c - 1, y = i / 2, x = (i & 1) * 4, f = vx & 3; float4 v = 0; if (!fraction && (c != 1 || y < 4 || y > 11)) continue;
            Pixels r = ref + (top + y) * st + at4.x + (vx >> 2) + x; if (f == 0) v = 64 * float4(load4(r)); else for (int k = 0; k < 8; k++) v += TAPS[f][k] * float4(load4(r + k - 3));
            for (int k = 0; k < 4; k++) rows[((quarter * 3 + c) * ROWS + y) * 8 + x + k] = v[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); float4 pa = 0, pb = 0; int2 best = own; float least = INFINITY;
        for (int i = 0; i < 9; i++) {
            int c = i % 3, vy = centre.y + i / 3 - 1, f = vy & 3, at = ((quarter * 3 + c) * ROWS + (vy >> 2) - (centre.y >> 2) + 1 + lane) * 8; float4 u = 0, v = 0; bool valid = fraction || i == 4;
            if (valid) for (int k = 0; k < 8; k++) { float w = TAPS[f][k]; if (w == 0) continue; threadgroup float *r = rows + at + k * 8; u += w * float4(r[0], r[1], r[2], r[3]); v += w * float4(r[4], r[5], r[6], r[7]); }
            u = clamp(floor((floor(u / 64) + 32) / 64), 0.0f, 255.0f); v = clamp(floor((floor(v / 64) + 32) / 64), 0.0f, 255.0f);
            int2 w = int2(centre.x + c - 1, vy); float cost = quarter_sum(dot(abs(u - float4(s.a)), float4(1)) + dot(abs(v - float4(s.b)), float4(1)), quarter) + float(p.lambda * part_bits(w, mv));
            if (valid && cost < least) { least = cost; best = w; pa = u; pb = v; }
        }
        units = simd_sum(lane == 0 ? least : 0) + float(p.lambda) * BITS_UNITS < lowest; if (units) { a = pa; b = pb; for (int k = 0; k < 4; k++) mvs[k] = of_quarter(best, k); }
    }
    float lambda = rd_lambda(p.qp); Macroblock out = {short(mv.x), short(mv.y), MB_INTER, 0, 0, 0, 0, uchar(p.qp), mbs[mb].still_frames, {0, 0}, {0, 0}, {{0, 0}, {0, 0}, {0, 0}, {0, 0}}}; for (int k = 0; k < 4; k++) { out.parts[k][0] = short(mvs[k].x); out.parts[k][1] = short(mvs[k].y); }
    for (int i = 0; i < 4; i++) { res[py * 16 + px + i] = float(s.a[i]) - a[i]; res[py * 16 + px + 4 + i] = float(s.b[i]) - b[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 whole_cost = 0, part_cost = 0, upper = 0, lower = 0; uint whole = 0, parts = 0, over = 0, under = 0; device short *coef = coefs + mb * COEF_PER_MB; // three choices of transform, one after another in `level` and `back`
    if (!units) code_area<16>(res, tmp, level, back, 16, p.qp, lambda, t, whole_cost, whole);
    code_area<8>(res, tmp, level + 256, back + 256, 16, p.qp, lambda, t, part_cost, parts); code_area<4>(res, tmp, level + 512, back + 512, 8, p.qp, lambda, t, upper, over); code_area<4>(res + 128, tmp, level + 640, back + 640, 8, p.qp, lambda, t, lower, under);
    float4 small_cost = float4(upper.xy, lower.xy) + lambda * BITS_SMALL; uint small = 0, tiny = over | under << 8, split_mask = 0; float split_cost = lambda * BITS_SPLIT;
    for (int q = 0; q < 4; q++) { uint area = (0x33u << (q & 1) * 2) << (q >> 1) * 8; bool four = (tiny & area) && small_cost[q] < part_cost[q]; if (four) small |= 1u << q; split_mask |= four ? tiny & area : parts >> q & 1 ? area : 0u; split_cost += four ? small_cost[q] : part_cost[q]; }
    bool split = units || (split_mask && split_cost < whole_cost.x); out.mode = (split ? 1 : 0) | (units ? 2 : 0); out.chroma_mode = split ? uchar(small) : 0; out.nonzero = split ? split_mask : whole ? 0xffffu : 0u;
    { int from = split ? (small >> quarter & 1 ? 512 : 256) : 0, at = from + py * 16 + px; device uchar *w = rec + ls + py * st + px;
      for (int h = 0; h < 2; h++) if (out.nonzero >> ((py >> 2) * 4 + (px >> 2) + h) & 1) { int o = at + h * 4; *(device packed_short4 *)(coef + py * 16 + px + h * 4) = packed_short4(level[o], level[o + 1], level[o + 2], level[o + 3]); float4 d = float4(back[o], back[o + 1], back[o + 2], back[o + 3]); if (h) b += d; else a += d; }
      store4(w, int4(a)); store4(w + 4, int4(b)); }

    // Chroma, by 4x4 quarters because each can have its own vector, which is in eighths here: rows[quarter][y][x][plane].
    int2 cmax = int2(p.width, p.height) / 2 - 1; float clambda = rd_lambda(p.qpc);
    for (int i = int(t); i < 4 * 7 * 4; i += 32) {
        int q = i / 28, y0 = i % 28 / 4, x0 = i & 3; int2 cf = mvs[q] & 7, cat = int2(mx * 8 + (q & 1) * 4, my * 8 + (q >> 1) * 4) + (mvs[q] >> 3); int y = clamp(cat.y + y0 - 1, 0, cmax.y), x = cat.x + x0; float2 v = 0;
        for (int k = 0; k < 4; k++) { float w = CTAPS[cf.x][k]; if (w == 0) continue; int xx = clamp(x + k - 1, 0, cmax.x); v += w * float2(ref[uv + y * st + xx * 2], ref[uv + y * st + xx * 2 + 1]); }
        rows[i * 2] = v.x; rows[i * 2 + 1] = v.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int cy = int(t >> 2), cx = int(t & 3) * 4, plane = cx >> 3, first = (cx & 7) * 2 + plane; float4 c = 0; // four samples of one plane
    { int q = (cy >> 2) * 2 + (cx >> 2 & 1), f = mvs[q].y & 7; for (int k = 0; k < 4; k++) { threadgroup float *r = rows + ((q * 7 + (cy & 3) + k) * 4) * 2 + plane; c += CTAPS[f][k] * float4(r[0], r[2], r[4], r[6]); } }
    c = clamp(floor((floor(c / 64) + 32) / 64), 0.0f, 255.0f);
    for (int i = 0; i < 4; i++) res[cy * 16 + cx + i] = float(src[cs + cy * st + first + i * 2]) - c[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint planes = 0; float4 unused; if (split) code_area<4>(res, tmp, level, back, 8, p.qpc, clambda, t, unused, planes); else code_area<8>(res, tmp, level, back, 8, p.qpc, clambda, t, unused, planes);
    // Blocks count along the rows of the whole area; the bitstream wants Cb and Cr apart.
    if (split) out.modes[0] = (planes & 3) | (planes >> 2 & 12) | (planes >> 2 & 3) << 4 | (planes >> 6 & 3) << 6; else out.modes[0] = (planes & 1 ? 15u : 0u) | (planes & 2 ? 240u : 0u);
    bool any = planes >> (split ? (cy >> 2) * 4 + (cx >> 2) : plane) & 1; int at = cy * 16 + cx;
    for (int i = 0; i < 4; i++) { if (any) { coef[COEF_HEVC_CHROMA + plane * 64 + cy * 8 + (cx & 7) + i] = level[at + i]; c[i] += back[at + i]; } rec[cs + cy * st + first + i * 2] = uchar(clamp(c[i], 0.0f, 255.0f)); }
    if (t == 0) put(mbs[mb], out);
}

// ---- Deblocking (8.7.2). Edges lie on an 8x8 grid and a filter changes at most three samples on each side, so
// all vertical edges of a picture are independent, and then all horizontal ones. ----
constant uchar BETA[52] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,6,7,8,9,10,11,12,13,14,15,16,17,18,20,22,24,26,28,30,32,34,36,38,40,42,44,46,48,50,52,54,56,58,60,62,64};
constant uchar TC[54] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,5,5,6,6,7,8,9,10,11,13,14,16,18,20,22,24};
inline int2 mv_at(device const Macroblock &m, int bx, int by) { int q = (by >> 1) * 2 + (bx >> 1); return m.mode & 2 ? int2(m.parts[q][0], m.parts[q][1]) : int2(m.mvx, m.mvy); }
inline int qp_at(device const Macroblock &m, int bx, int by) { return int(m.modes[1] >> ((by >> 1) * 2 + (bx >> 1)) * 8) & 255; }
// Four lines of a luma edge; `a` steps across the edge, `b` along it.
void filter_luma(device uchar *s, int a, int b, int qp, int strength) {
    int beta = BETA[qp], tc = TC[min(53, qp + 2 * (strength - 1))]; if (!beta) return; int px[4][8];
    for (int i = 0; i < 4; i++) for (int k = 0; k < 8; k++) px[i][k] = s[i * b + (k - 4) * a]; // p3 p2 p1 p0 q0 q1 q2 q3
    int dp0 = abs(px[0][1] - 2 * px[0][2] + px[0][3]), dp3 = abs(px[3][1] - 2 * px[3][2] + px[3][3]), dq0 = abs(px[0][6] - 2 * px[0][5] + px[0][4]), dq3 = abs(px[3][6] - 2 * px[3][5] + px[3][4]);
    if (dp0 + dq0 + dp3 + dq3 >= beta) return;
    bool strong = true; for (int i = 0; i < 4; i += 3) strong = strong && 2 * (i ? dp3 + dq3 : dp0 + dq0) < beta >> 2 && abs(px[i][0] - px[i][3]) + abs(px[i][4] - px[i][7]) < beta >> 3 && abs(px[i][3] - px[i][4]) < (5 * tc + 1) >> 1;
    bool more_p = dp0 + dp3 < (beta + (beta >> 1)) >> 3, more_q = dq0 + dq3 < (beta + (beta >> 1)) >> 3;
    for (int i = 0; i < 4; i++) {
        int p3 = px[i][0], p2 = px[i][1], p1 = px[i][2], p0 = px[i][3], q0 = px[i][4], q1 = px[i][5], q2 = px[i][6], q3 = px[i][7]; device uchar *o = s + i * b;
        if (strong) {
            o[-a] = uchar(clamp((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3, p0 - 2 * tc, p0 + 2 * tc)); o[-2 * a] = uchar(clamp((p2 + p1 + p0 + q0 + 2) >> 2, p1 - 2 * tc, p1 + 2 * tc)); o[-3 * a] = uchar(clamp((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3, p2 - 2 * tc, p2 + 2 * tc));
            o[0] = uchar(clamp((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3, q0 - 2 * tc, q0 + 2 * tc)); o[a] = uchar(clamp((p0 + q0 + q1 + q2 + 2) >> 2, q1 - 2 * tc, q1 + 2 * tc)); o[2 * a] = uchar(clamp((p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3, q2 - 2 * tc, q2 + 2 * tc));
            continue;
        }
        int d = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4; if (abs(d) >= tc * 10) continue;
        d = clamp(d, -tc, tc); o[-a] = uchar(clamp(p0 + d, 0, 255)); o[0] = uchar(clamp(q0 - d, 0, 255));
        if (more_p) o[-2 * a] = uchar(clamp(p1 + clamp((((p2 + p0 + 1) >> 1) - p1 + d) >> 1, -(tc >> 1), tc >> 1), 0, 255));
        if (more_q) o[a] = uchar(clamp(q1 + clamp((((q2 + q0 + 1) >> 1) - q1 - d) >> 1, -(tc >> 1), tc >> 1), 0, 255));
    }
}
void filter_ctb(constant FrameParams &p, device uchar *rec, device const Macroblock *mbs, int2 id, bool vertical) {
    int mb = id.y * p.mbw + id.x, st = p.width, a = vertical ? 1 : st, b = vertical ? st : 1; device const Macroblock &q = mbs[mb]; bool picture_edge = vertical ? id.x == 0 : id.y == 0;
    for (int e = picture_edge ? 1 : 0; e < (q.mode ? 2 : 1); e++) {
        device const Macroblock &n = e ? q : mbs[mb - (vertical ? 1 : p.mbw)]; bool intra = q.type != MB_INTER || n.type != MB_INTER, units = (q.mode | n.mode) & 2;
        if (!intra && !units && !(q.nonzero | n.nonzero) && q.mvx == n.mvx && q.mvy == n.mvy) continue;
        for (int i = 0; i < 4; i++) {
            int across = e * 2, qx = vertical ? across : i, qy = vertical ? i : across, px = vertical ? (across + 3) & 3 : i, py = vertical ? i : (across + 3) & 3;
            bool moved = !intra && any(abs(mv_at(q, qx, qy) - mv_at(n, px, py)) >= 4);
            int strength = intra ? 2 : moved || (q.nonzero >> (qy * 4 + qx) & 1) || (n.nonzero >> (py * 4 + px) & 1) ? 1 : 0; if (!strength) continue;
            int qp = (qp_at(q, qx, qy) + qp_at(n, px, py) + 1) >> 1; filter_luma(rec + (id.y * 16 + qy * 4) * st + id.x * 16 + qx * 4, a, b, qp, strength);
            if (strength < 2 || e) continue; // chroma edges are 16 luma samples apart
            int tc = TC[min(53, int(HEVC_CHROMA_QP[qp]) + 2)], ca = vertical ? 2 : st, cb = vertical ? st : 2; if (!tc) continue;
            device uchar *c = rec + st * p.height + (id.y * 8 + (vertical ? i * 2 : 0)) * st + id.x * 16 + (vertical ? 0 : i * 4);
            for (int k = 0; k < 2; k++) for (int pl = 0; pl < 2; pl++) { device uchar *o = c + k * cb + pl; int p1 = o[-2 * ca], p0 = o[-ca], q0 = o[0], q1 = o[ca], d = clamp((((q0 - p0) << 2) + p1 - q1 + 4) >> 3, -tc, tc); o[-ca] = uchar(clamp(p0 + d, 0, 255)); o[0] = uchar(clamp(q0 - d, 0, 255)); }
        }
    }
}
kernel void filter_vertical(constant FrameParams &p [[buffer(0)]], device uchar *rec [[buffer(3)]], device const Macroblock *mbs [[buffer(4)]], uint2 id [[thread_position_in_grid]]) { filter_ctb(p, rec, mbs, int2(id), true); }
kernel void filter_horizontal(constant FrameParams &p [[buffer(0)]], device uchar *rec [[buffer(3)]], device const Macroblock *mbs [[buffer(4)]], uint2 id [[thread_position_in_grid]]) { filter_ctb(p, rec, mbs, int2(id), false); }

// ---- Keyframe. Directions are chosen for every block size at once, from the source picture, because the
// reconstruction is not there yet. The CPU then picks the sizes and reconstructs in order (hevc_intra.cpp). ----
// The three sizes of block are tried one after another. The 32 threads of a SIMD group share one CTB: a thread has eight
// pixels of a row, which belong to one 16x16 or 8x8 block or to two 4x4 blocks, so all blocks of a size run at once.
typedef threadgroup short *Lines;
// Sample `i` of the line of neighbours, taken from the source; a missing one repeats the nearest before it (8.4.4.2.2).
short source_neighbour(Pixels src, constant FrameParams &p, int2 ctb, int qx, int qy, int n, int i) {
    int x0 = ctb.x * 16 + qx * 4, y0 = ctb.y * 16 + qy * 4;
    for (int turn = 0, k = i; turn <= 4 * n; turn++, k = turn <= i ? i - turn : turn) {
        int x = k < 2 * n ? x0 - 1 : x0 + k - 2 * n - 1, y = k < 2 * n ? y0 + 2 * n - 1 - k : y0 - 1;
        if (x >= 0 && y >= 0 && x < p.width && y < p.height && decoded_before((x >> 2) - ctb.x * 4, (y >> 2) - ctb.y * 4, qx, qy)) return src[y * p.width + x];
    }
    return 128;
}
// One sample of intra_predict(), for luma.
inline int predicted(Lines e, int mode, int n, int log2n, int dc, int x, int y) {
    if (mode == INTRA_PLANAR) return ((n - 1 - x) * e[2 * n - 1 - y] + (x + 1) * e[3 * n + 1] + (n - 1 - y) * e[2 * n + 1 + x] + (y + 1) * e[n - 1] + n) >> (log2n + 1);
    if (mode == INTRA_DC) return x && y ? dc : x ? (e[2 * n + 1 + x] + 3 * dc + 2) >> 2 : y ? (e[2 * n - 1 - y] + 3 * dc + 2) >> 2 : (e[2 * n - 1] + 2 * dc + e[2 * n + 1] + 2) >> 2;
    bool vertical = mode >= 18; int angle = INTRA_ANGLE[mode], side = vertical ? 1 : -1, a = vertical ? y : x, b = vertical ? x : y, at = (a + 1) * angle, f = at & 31, k = (at >> 5) + 1 + b;
    if (angle == 0) return b ? e[2 * n + side * k] : clip_pixel(e[2 * n + side] + ((e[2 * n - side * (a + 1)] - e[2 * n]) >> 1));
    int inverse = angle < 0 ? INTRA_INVERSE[mode - 11] : 0; auto ref = [&](int i) { return int(e[2 * n + side * (i >= 0 ? i : -((i * inverse + 128) >> 8))]); };
    return ((32 - f) * ref(k) + (f ? f * ref(k + 1) : 0) + 16) >> 5;
}
inline int4 across_rows(int4 v, uint t, ushort distance) { int4 o = simd_shuffle_xor(v, distance); return t & distance ? o - v : v + o; } // a butterfly between two rows; rows are two threads apart
template <int N> void best_directions(Pixels src, constant FrameParams &p, int2 ctb, uint t, Lines line, Lines smooth, device uint *out) {
    const int LENGTH = 4 * N + 1, SIDE = 16 / N, LOG2 = N == 16 ? 4 : N == 8 ? 3 : 2; threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(t); i < LENGTH * SIDE * SIDE; i += 32) { int b = i / LENGTH; line[i] = source_neighbour(src, p, ctb, (b % SIDE) * (N / 4), (b / SIDE) * (N / 4), N, i % LENGTH); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (N > 4) { for (int i = int(t); i < LENGTH * SIDE * SIDE; i += 32) { int k = i % LENGTH; smooth[i] = k == 0 || k == 4 * N ? line[i] : short((line[i - 1] + 2 * line[i] + line[i + 1] + 2) >> 2); } threadgroup_barrier(mem_flags::mem_threadgroup); }
    int px = int(t & 1) * 8, py = int(t >> 1), row = py % N; int2 block = (py / N) * SIDE + int2(px, px + 4) / N, dc = N, best = INT_MAX, mode = INTRA_DC; // of the left and the right four pixels
    for (int h = 0; h < 2; h++) { Lines e = line + block[h] * LENGTH; for (int i = 0; i < N; i++) dc[h] += e[2 * N + 1 + i] + e[N + i]; } dc >>= LOG2 + 1;
    Pixels s = src + (ctb.y * 16 + py) * p.width + ctb.x * 16 + px; int4 left = load4(s), right = load4(s + 4);
    auto test = [&](int2 m, bool2 valid) {
        int4 d[2]; for (int h = 0; h < 2; h++) { int one = valid[h] ? m[h] : int(INTRA_DC); Lines e = (intra_smooths(one, N) ? smooth : line) + block[h] * LENGTH; for (int i = 0; i < 4; i++) d[h][i] = (h ? right[i] : left[i]) - predicted(e, one, N, LOG2, dc[h], (px + h * 4 + i) % N, row); }
        if (N > 4) { int4 a = d[0] + d[1], b = d[0] - d[1]; d[0] = a; d[1] = b; } int2 c; // Hadamard transform of 8x8 or 4x4 along the row, then across the rows
        for (int h = 0; h < 2; h++) { int4 v = d[h]; v = int4(v.xy + v.zw, v.xy - v.zw); v = int4(v.xz + v.yw, v.xz - v.yw); v = across_rows(v, t, 2); v = across_rows(v, t, 4); if (N > 4) v = across_rows(v, t, 8); c[h] = sum4(abs(v)); }
        c += simd_shuffle_xor(c, 2); c += simd_shuffle_xor(c, 4); if (N > 4) { c = c.x + c.y; c += simd_shuffle_xor(c, 8); }
        c /= N > 4 ? 4 : 2; if (N == 16) { c += simd_shuffle_xor(c, 1); c += simd_shuffle_xor(c, 16); }
        bool2 better = valid && c < best; best = select(best, c, better); mode = select(mode, m, better);
    };
    test(INTRA_PLANAR, true); test(INTRA_DC, true); for (int m = 2; m < INTRA_MODES; m += 4) test(m, true);
    bool2 angular = mode > int(INTRA_DC); int2 c = mode; test(select(int2(INTRA_HORIZONTAL - 2), c - 2, angular), !angular || c - 2 >= 2); test(select(int2(INTRA_VERTICAL - 2), c + 2, angular), !angular || c + 2 < int(INTRA_MODES)); // the exact axes are not multiples of four away from 2
    c = mode; test(c - 1, angular && c - 1 >= 2); test(c + 1, angular && c + 1 < int(INTRA_MODES)); test(INTRA_HORIZONTAL, true); test(INTRA_VERTICAL, true);
    if (row == 0) for (int h = 0; h < 2; h++) if ((px + h * 4) % N == 0) out[block[h]] = uint(best[h]) << 6 | uint(mode[h]);
}
kernel void choose_intra(constant FrameParams &p [[buffer(0)]], Pixels src [[buffer(1)]], device uint *choice [[buffer(11)]], uint2 id [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                         Lines line [[threadgroup(0)]], Lines smooth [[threadgroup(1)]]) {
    device uint *out = choice + (int(id.y) * p.mbw + int(id.x)) * CHOICES_PER_CTB; int2 ctb = int2(id);
    best_directions<16>(src, p, ctb, t, line, smooth, out + CHOICE_16); best_directions<8>(src, p, ctb, t, line, smooth, out + CHOICE_8); best_directions<4>(src, p, ctb, t, line, smooth, out + CHOICE_4);
}
kernel void prepare_intra(constant FrameParams &frame [[buffer(0)]], Pixels src [[buffer(1)]], device Macroblock *mbs [[buffer(4)]], device const Macroblock *prev [[buffer(8)]], Pixels before [[buffer(12)]],
                          uint2 id [[thread_position_in_grid]]) {
    int ls = int(id.y) * 16 * frame.width + int(id.x) * 16; uint mb = id.y * uint(frame.mbw) + id.x; int still = still_count(frame, src + ls, before + ls, prev[mb].still_frames);
    Macroblock m = {}; m.type = MB_INTRA16; m.still_frames = uchar(still); m.qp = uchar(adaptive_qp(frame, src + ls, still)); put(mbs[mb], m);
}
