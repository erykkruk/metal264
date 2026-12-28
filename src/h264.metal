// H.264 kernels, written from ITU-T H.264. SPDX-License-Identifier: MIT
constant int QUANT[6][3] = {{13107,5243,8066},{11916,4660,7490},{10082,4194,6554},{9362,3647,5825},{8192,3355,5243},{7282,2893,4559}};
constant int DEQUANT[6][3] = {{10,16,13},{11,18,14},{13,20,16},{14,23,18},{16,25,20},{18,29,23}};
constant int POS_CLASS[16] = {0,2,0,2, 2,1,2,1, 0,2,0,2, 2,1,2,1};
constant int ZIGZAG[16] = {0,1,4,8,5,2,3,6,9,12,13,10,7,11,14,15};
constant int MAX_LEVEL = 2000; // keeps CAVLC level_prefix <= 15, as Baseline requires
constant float INTER_ROUND = 0.33, CHROMA_ROUND = 0.235; // the rounding offsets of quantization
constant float BITS_ONE = 2.53, BITS_MORE = 4.5, BITS_FAR = 0.809, BITS_BLOCK = 2.85, BITS_GROUP = 2.0; // roughly what the entropy coder needs
constant float LAMBDA_SQUARES = 0.772, LAMBDA_SUMS = 1.0; // the price of a bit in squared and in absolute differences, at QP 12
constant float SAME_BLOCK = 3.1; // below these many steps the difference of a 4x4 block is not coded
constant float STILL_ENOUGH = 1.57; // a mean difference with which no search is started
constant int SPARE = 5, REACH = 2048; // samples around a block that interpolation may read; the longest vector
inline float rd_lambda(int qp) { return LAMBDA_SQUARES * exp2(float(qp - 12) / 3); }

// ---- Quantizer per macroblock. ----
constant uchar CHROMA_QP[52] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,29,30,31,32,32,33,34,34,35,35,36,36,37,37,37,38,38,38,39,39,39,39};
inline FrameParams with_qp(FrameParams p, int qp) { p.qp = qp; p.qpc = CHROMA_QP[qp]; p.lambda = max(1, int(rint(LAMBDA_SUMS * exp2(float(qp - 12) / 6)))); return p; }
// ---- 4x4 transform. A block is four rows of int4. ----
inline void forward_pass(thread int4 *m) {
    int4 a = m[0] + m[3], b = m[1] + m[2], c = m[1] - m[2], d = m[0] - m[3];
    m[0] = a + b; m[1] = 2 * d + c; m[2] = a - b; m[3] = d - 2 * c;
}
inline void forward4x4(thread int4 *m) { forward_pass(m); transpose4(m); forward_pass(m); transpose4(m); }
inline void inverse_pass(thread int4 *m) {
    int4 a = m[0] + m[2], b = m[0] - m[2], c = (m[1] >> 1) - m[3], d = m[1] + (m[3] >> 1);
    m[0] = a + d; m[1] = b + c; m[2] = b - c; m[3] = a - d;
}
// Rows first, then columns: the order is normative because of the >> 1.
inline void inverse4x4(thread int4 *m) {
    transpose4(m); inverse_pass(m); transpose4(m); inverse_pass(m);
    for (int i = 0; i < 4; i++) m[i] = (m[i] + 32) >> 6;
}
inline int quantize_dc(int c, int qp, int round_div) {
    int bits = 16 + qp / 6, l = int((uint(abs(c)) * uint(QUANT[qp % 6][0]) + uint((1 << bits) / round_div)) >> bits);
    l = min(l, MAX_LEVEL); return c < 0 ? -l : l;
}
inline int dequantize(int l, int qp, int cls) { return (l * DEQUANT[qp % 6][cls]) << (qp / 6); }

// ---- Pass 1 of a P frame: macroblocks that did not change are copied, the rest go to a work list. ----
kernel void classify(constant FrameParams &frame [[buffer(0)]], Pixels src [[buffer(1)]], Pixels ref [[buffer(2)]], device uchar *rec [[buffer(3)]],
                     device Macroblock *mbs [[buffer(4)]], device atomic_uint *count [[buffer(5)]], device uint *list [[buffer(6)]],
                     device const Macroblock *prev [[buffer(8)]], Pixels before [[buffer(12)]], uint2 id [[thread_position_in_grid]]) {
    int st = frame.width, ls = int(id.y) * 16 * st + int(id.x) * 16; int still = still_count(frame, src + ls, before + ls, prev[int(id.y) * frame.mbw + int(id.x)].still_frames);
    FrameParams p = with_qp(frame, adaptive_qp(frame, src + ls, still)); int cs = st * p.height + int(id.y) * 8 * st + int(id.x) * 16;
    // A 4x4 block with a sum of differences below about two quantizer steps cannot produce a nonzero level.
    int limit = int(SAME_BLOCK * exp2(float(p.qp - 4) / 6)), climit = int(SAME_BLOCK * exp2(float(p.qpc - 4) / 6)), worst = 0, cworst = 0;
    for (int by = 0; by < 16; by += 4) {
        int4 s = 0;
        for (int y = by; y < by + 4; y++) for (int x = 0; x < 16; x += 4) s[x >> 2] += sum4(abs(load4(src + ls + y * st + x) - load4(ref + ls + y * st + x)));
        worst = max(worst, max(max(s.x, s.y), max(s.z, s.w)));
    }
    for (int by = 0; by < 8; by += 4) {
        int4 s = 0;
        for (int y = by; y < by + 4; y++) for (int x = 0; x < 16; x += 4) { int4 d = abs(load4(src + cs + y * st + x) - load4(ref + cs + y * st + x)); s[(x >> 3) * 2] += d.x + d.z; s[(x >> 3) * 2 + 1] += d.y + d.w; }
        cworst = max(cworst, max(max(s.x, s.y), max(s.z, s.w)));
    }
    uint mb = id.y * uint(p.mbw) + id.x; Macroblock m = {}; m.qp = uchar(p.qp); m.still_frames = uchar(still); put(mbs[mb], m);
    if (worst >= limit || cworst >= climit) { list[atomic_fetch_add_explicit(count, 1, memory_order_relaxed)] = mb; return; }
    for (int y = 0; y < 16; y++) *(device packed_uint4 *)(rec + ls + y * st) = *(device const packed_uint4 *)(ref + ls + y * st);
    for (int y = 0; y < 8; y++) *(device packed_uint4 *)(rec + cs + y * st) = *(device const packed_uint4 *)(ref + cs + y * st);
}
kernel void indirect_args(device const uint *count [[buffer(5)]], device uint *args [[buffer(10)]]) { args[0] = *count; args[1] = 1; args[2] = 1; }

// ---- Pass 2 of a P frame: one listed macroblock for the 32 threads of a SIMD group. ----
// Luma sub-pixel prediction (8.4.2.2.1): every quarter position is the average of two samples from four grids, the
// whole samples and the halves to the right, below and both (Table 8-12): grid, then x and y offset.
constant uchar3 QPEL_A[16] = {{0,0,0},{0,0,0},{1,0,0},{1,0,0},{0,0,0},{1,0,0},{1,0,0},{1,0,0},{2,0,0},{2,0,0},{3,0,0},{3,0,0},{2,0,0},{2,0,0},{3,0,0},{1,0,1}};
constant uchar3 QPEL_B[16] = {{0,0,0},{1,0,0},{1,0,0},{0,1,0},{2,0,0},{2,0,0},{3,0,0},{2,1,0},{2,0,0},{3,0,0},{3,0,0},{2,1,0},{0,0,1},{1,0,1},{1,0,1},{2,1,0}};
constant int GRID = 20, GRID_ROWS = 19; // a grid covers the block and the samples around it that the nine vectors compared can touch
inline float taps(float a, float b, float c, float d, float e, float f) { return a - 5 * b + 20 * c + 20 * d - 5 * e + f; }
inline float4 taps(float4 a, float4 b, float4 c, float4 d, float4 e, float4 f) { return a - 5 * b + 20 * c + 20 * d - 5 * e + f; }
inline float level_bits(float l, int k) { return (l == 1 ? BITS_ONE : BITS_MORE + 2 * log2(l)) + BITS_FAR * float(k) / 8; }
kernel void encode_inter(constant FrameParams &frame [[buffer(0)]], Pixels src [[buffer(1)]], Pixels ref [[buffer(2)]], device uchar *rec [[buffer(3)]],
                         device Macroblock *mbs [[buffer(4)]], device const uint *list [[buffer(6)]],
                         device short *coefs [[buffer(7)]], device const Macroblock *prev [[buffer(8)]], uint item [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                         threadgroup float *grids [[threadgroup(0)]], threadgroup float *across [[threadgroup(1)]], threadgroup uchar *pred [[threadgroup(2)]]) {
    int mb = int(list[item]); FrameParams p = with_qp(frame, mbs[mb].qp); int mx = mb % p.mbw, my = mb / p.mbw, st = p.width, ls = my * 16 * st + mx * 16, uv = st * p.height, cs = uv + my * 8 * st + mx * 16;
    int px = int(t & 1) * 8, py = int(t >> 1);
    Search s = {ref, load4(src + ls + py * st + px), load4(src + ls + py * st + px + 4), st, p.width, p.height, mx * 16, my * 16, px, py, p.lambda, REACH, int2(prev[mb].mvx, prev[mb].mvy), int2(0), INT_MAX};
    int2 mv, part; bool moving = search_whole(s, prev, mb, mx, my, p, STILL_ENOUGH, SPARE, mv, part); float4 a, b;
    if (moving) {
        // The four grids start one sample up and left of the first vector's whole part; `across` holds the sums of horizontal taps from two rows above.
        int2 centre = mv + part, corner = (centre - 1) >> 2; Pixels o = ref + (my * 16 + corner.y) * st + mx * 16 + corner.x;
        for (int i = int(t); i < (GRID_ROWS + 5) * 5; i += 32) { int y = i / 5 - 2, x = i % 5 * 4; Pixels r = o + y * st + x; float4 v = taps(float4(load4(r - 2)), float4(load4(r - 1)), float4(load4(r)), float4(load4(r + 1)), float4(load4(r + 2)), float4(load4(r + 3))); for (int k = 0; k < 4; k++) across[(y + 2) * GRID + x + k] = v[k]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(t); i < GRID_ROWS * 5; i += 32) {
            int y = i / 5, x = i % 5 * 4, at = y * GRID + x; Pixels r = o + y * st + x; float4 rows[6]; for (int k = 0; k < 6; k++) { threadgroup float *q = across + (y + k) * GRID + x; rows[k] = float4(q[0], q[1], q[2], q[3]); }
            float4 g = float4(load4(r)), h = clamp(floor((rows[2] + 16) / 32), 0.0f, 255.0f), v = clamp(floor((taps(float4(load4(r - 2 * st)), float4(load4(r - st)), g, float4(load4(r + st)), float4(load4(r + 2 * st)), float4(load4(r + 3 * st))) + 16) / 32), 0.0f, 255.0f), c = clamp(floor((taps(rows[0], rows[1], rows[2], rows[3], rows[4], rows[5]) + 512) / 1024), 0.0f, 255.0f);
            for (int k = 0; k < 4; k++) { grids[at + k] = g[k]; grids[GRID * GRID_ROWS + at + k] = h[k]; grids[2 * GRID * GRID_ROWS + at + k] = v[k]; grids[3 * GRID * GRID_ROWS + at + k] = c[k]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); float lowest = INFINITY; int2 best = centre;
        for (int i = 0; i < 9; i++) {
            int2 w = centre + int2(i % 3 - 1, i / 3 - 1), whole = (w >> 2) - corner, f = w & 3; int3 qa = int3(QPEL_A[f.y * 4 + f.x]), qb = int3(QPEL_B[f.y * 4 + f.x]); int base = (whole.y + py) * GRID + whole.x + px;
            threadgroup float *ra = grids + (qa.x * GRID_ROWS + qa.z) * GRID + qa.y + base, *rb = grids + (qb.x * GRID_ROWS + qb.z) * GRID + qb.y + base; float4 u, v; for (int k = 0; k < 4; k++) { u[k] = floor((ra[k] + rb[k] + 1) / 2); v[k] = floor((ra[k + 4] + rb[k + 4] + 1) / 2); }
            float cost = simd_sum(dot(abs(u - float4(s.a)), float4(1)) + dot(abs(v - float4(s.b)), float4(1))) + float(p.lambda * mv_bits(w - s.pmv)); if (cost < lowest) { lowest = cost; best = w; a = u; b = v; }
        }
        mv = best;
    } else { Pixels r = ref + (my * 16 + (mv.y >> 2) + py) * st + mx * 16 + (mv.x >> 2) + px; a = float4(load4(r)); b = float4(load4(r + 4)); }
    for (int i = 0; i < 4; i++) { pred[py * 16 + px + i] = uchar(a[i]); pred[py * 16 + px + 4 + i] = uchar(b[i]); }
    // Chroma, both planes side by side below the luma: Cb in columns 0-7 (8.4.2.2.2).
    int2 ci = mv >> 3, cf = mv & 7, cmax = int2(p.width, p.height) / 2 - 1;
    { int2 at = int2(mx, my) * 8 + ci + int2(int(t & 1) * 4, int(t >> 1 & 7)); if (t < 16) for (int x = 0; x < 4; x++) {
        int2 q = clamp(at + int2(x, 0), int2(0), cmax), r = clamp(at + int2(x + 1, 1), int2(0), cmax); for (int pl = 0; pl < 2; pl++)
            pred[(16 + int(t >> 1)) * 16 + pl * 8 + int(t & 1) * 4 + x] = uchar(((8 - cf.x) * (8 - cf.y) * int(ref[uv + q.y * st + q.x * 2 + pl]) + cf.x * (8 - cf.y) * int(ref[uv + q.y * st + r.x * 2 + pl]) + (8 - cf.x) * cf.y * int(ref[uv + r.y * st + q.x * 2 + pl]) + cf.x * cf.y * int(ref[uv + r.y * st + r.x * 2 + pl]) + 32) >> 6); } }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // From here every thread has a 4x4 block: 0-15 luma in the order of 6.4.3, so that a quad group is an 8x8 block, 16-23 chroma.
    bool on = t < 24, luma = t < 16; int bx = luma ? int(t & 1) + int(t >> 2 & 1) * 2 : int(t & 1), by = luma ? int(t >> 1 & 1) + int(t >> 3) * 2 : int(t >> 1 & 1), plane = luma ? 0 : int(t - 16) >> 2, inc = luma ? 1 : 2, qp = luma ? p.qp : p.qpc;
    int at = luma ? ls + by * 4 * st + bx * 4 : cs + by * 4 * st + bx * 8 + plane, from = luma ? by * 64 + bx * 4 : (16 + by * 4) * 16 + plane * 8 + bx * 4; int4 m[4], base[4];
    for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) { int v = on ? int(pred[from + y * 16 + x]) : 0; base[y][x] = v; m[y][x] = on ? int(src[at + y * st + x * inc]) - v : 0; }
    forward4x4(m); int dc = m[0][0]; short level[16]; float won = 0, paid = 0, lambda = rd_lambda(qp); int first = luma ? 0 : 1; level[0] = 0; int bits = 15 + qp / 6; uint offset = uint(float(1 << bits) * (luma ? INTER_ROUND : CHROMA_ROUND));
    for (int k = first; k < 16; k++) {
        int r = ZIGZAG[k], cls = POS_CLASS[r], c = m[r >> 2][r & 3], l = min(int((uint(abs(c)) * uint(QUANT[qp % 6][cls]) + offset) >> bits), MAX_LEVEL); level[k] = short(c < 0 ? -l : l);
        if (l) { float norm = cls == 0 ? 1.0f / 16 : cls == 1 ? 1.0f / 100 : 1.0f / 40, step = float(1 << bits) / float(QUANT[qp % 6][cls]), full = float(abs(c)), d = full - float(l) * step; won += (full * full - d * d) * norm; paid += level_bits(float(l), k); } // norm: the squares of an orthonormal transform
    }
    if (paid > 0 && won < lambda * (paid + BITS_BLOCK)) { won = 0; paid = 0; for (int k = first; k < 16; k++) level[k] = 0; }
    bool mine = paid > 0, group; float gw = quad_sum(won), gb = quad_sum(paid + (mine ? BITS_BLOCK : 0));
    if (luma) group = gw > lambda * (gb + BITS_GROUP); else { float w = simd_sum(on && !luma ? won : 0), q = simd_sum(on && !luma ? paid + (mine ? BITS_BLOCK : 0) : 0); group = w > lambda * (q + BITS_GROUP); } // luma stays by 8x8 blocks, chroma all together (coded_block_pattern)
    if (!group) mine = false; device short *coef = coefs + mb * COEF_PER_MB; int4 r[4] = {0, 0, 0, 0};
    if (on && group) { int o = luma ? (by * 4 + bx) * 16 : COEF_CHROMA_AC + (int(t) - 16) * 16; for (int k = 0; k < 16; k++) coef[o + k] = k < first ? short(0) : level[k]; }
    if (mine) for (int k = first; k < 16; k++) { int q = ZIGZAG[k]; r[q >> 2][q & 3] = dequantize(level[k], qp, POS_CLASS[q]); }
    // The four averages of a chroma plane are a quad group too (8.5.11).
    int any = 0; if (!luma) {
        int4 d; for (int k = 0; k < 4; k++) d[k] = quad_shuffle(dc, ushort(k)); int4 h = int4(d.x + d.y + d.z + d.w, d.x - d.y + d.z - d.w, d.x + d.y - d.z - d.w, d.x - d.y - d.z + d.w), q; int n = int(t & 3);
        for (int k = 0; k < 4; k++) q[k] = quantize_dc(h[k], qp, 6); any = q.x | q.y | q.z | q.w; if (on) coef[COEF_CHROMA_DC + plane * 4 + n] = short(q[n]);
        int4 f = int4(q.x + q.y + q.z + q.w, q.x - q.y + q.z - q.w, q.x + q.y - q.z - q.w, q.x - q.y - q.z + q.w); r[0][0] = ((f[n] * (16 * DEQUANT[qp % 6][0])) << (qp / 6)) >> 5;
    }
    if (mine || !luma) inverse4x4(r);
    if (on) for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) rec[at + y * st + x * inc] = uchar(clamp(base[y][x] + r[y][x], 0, 255));
    uint coded = simd_or(luma && mine ? 1u << (by * 4 + bx) : 0u), groups = simd_or(luma && group ? 1u << (t >> 2) : 0u), chroma = simd_or(on && !luma ? (group ? 2u : 0u) | (any ? 1u : 0u) : 0u);
    if (t == 0) { Macroblock out = {short(mv.x), short(mv.y), MB_INTER, 0, 0, uchar(groups | (chroma & 2 ? 2u : chroma) << 4), coded, uchar(p.qp), mbs[mb].still_frames, {0, 0}, {0, 0}, {{0, 0}, {0, 0}, {0, 0}, {0, 0}}}; put(mbs[mb], out); }
}

// ---- Intra 4x4 (8.3.1.2). `e` holds the neighbours in one line: left bottom-up, corner, top left to right:
// left[y] = e[3 - y], corner = e[4], top[x] = e[5 + x] for x 0..7. ----
inline int three(int a, int b, int c) { return (a + 2 * b + c + 2) >> 2; }
int predict_4x4(int mode, thread const int *e, bool left, bool top, int x, int y) {
    thread const int *t = e + 5;
    switch (mode) {
        case 0: return t[x];
        case 1: return e[3 - y];
        case 2: { int a = t[0] + t[1] + t[2] + t[3], b = e[0] + e[1] + e[2] + e[3]; return top && left ? (a + b + 4) >> 3 : top ? (a + 2) >> 2 : left ? (b + 2) >> 2 : 128; }
        case 3: return x + y == 6 ? (t[6] + 3 * t[7] + 2) >> 2 : three(t[x + y], t[x + y + 1], t[x + y + 2]);
        case 4: return three(e[3 + x - y], e[4 + x - y], e[5 + x - y]);
        case 5: { int z = 2 * x - y, i = x - (y >> 1); return z >= 0 ? (z & 1 ? three(e[3 + i], e[4 + i], e[5 + i]) : (e[4 + i] + e[5 + i] + 1) >> 1) : z == -1 ? three(e[3], e[4], e[5]) : three(e[4 - y], e[5 - y], e[6 - y]); }
        case 6: { int z = 2 * y - x, i = y - (x >> 1); return z >= 0 ? (z & 1 ? three(e[5 - i], e[4 - i], e[3 - i]) : (e[4 - i] + e[3 - i] + 1) >> 1) : z == -1 ? three(e[3], e[4], e[5]) : three(e[4 + x], e[3 + x], e[2 + x]); }
        case 7: { int i = x + (y >> 1); return y & 1 ? three(t[i], t[i + 1], t[i + 2]) : (t[i] + t[i + 1] + 1) >> 1; }
        default: { int z = x + 2 * y, i = y + (x >> 1); return z > 5 ? e[0] : z == 5 ? (e[1] + 3 * e[0] + 2) >> 2 : z & 1 ? three(e[3 - i], e[2 - i], e[1 - i]) : (e[3 - i] + e[2 - i] + 1) >> 1; }
    }
}
// Mode choice for every 4x4 block at once. It looks at the source picture instead of the reconstruction, which
// is not there yet; that is what lets the whole picture run in parallel. Result: cost << 4 | mode.
kernel void choose_intra(constant FrameParams &p [[buffer(0)]], Pixels src [[buffer(1)]], device uint *choice [[buffer(11)]], uint2 id [[thread_position_in_grid]]) {
    int st = p.width, bx = int(id.x), by = int(id.y), x0 = bx * 4, y0 = by * 4; bool l = bx > 0, t = by > 0; Pixels s = src + y0 * st + x0; int e[13];
    int in = (by & 3) * 4 + (bx & 3); bool outside = in == 3; const uint NO_RIGHT = 1u << 3 | 1u << 5 | 1u << 7 | 1u << 11 | 1u << 13 | 1u << 15; // raster blocks whose upper right is coded later
    bool has_right = t && !((NO_RIGHT >> in) & 1) && x0 + 7 < st;
    for (int i = 0; i < 4; i++) { e[3 - i] = l ? int(s[i * st - 1]) : 128; e[5 + i] = t ? int(s[i - st]) : 128; }
    e[4] = l && t ? int(s[-st - 1]) : 128; for (int i = 4; i < 8; i++) e[5 + i] = has_right ? int(s[i - st]) : e[8];
    int4 px[4]; for (int y = 0; y < 4; y++) px[y] = load4(s + y * st);
    int best = INT_MAX, mode = 2;
    for (int m = 0; m < 9; m++) {
        if (!(m == 2 || (m == 0 ? t : m == 1 || m == 8 ? l : m == 3 || m == 7 ? t && !outside : l && t))) continue;
        int4 r[4]; for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) r[y][x] = px[y][x] - predict_4x4(m, e, l, t, x, y);
        for (int pass = 0; pass < 2; pass++) { int4 q0 = r[0] + r[1], q1 = r[0] - r[1], q2 = r[2] + r[3], q3 = r[2] - r[3]; r[0] = q0 + q2; r[1] = q0 - q2; r[2] = q1 - q3; r[3] = q1 + q3; transpose4(r); }
        int c = (sum4(abs(r[0])) + sum4(abs(r[1])) + sum4(abs(r[2])) + sum4(abs(r[3]))) / 2 + (m == 2 ? 0 : 1); if (c < best) { best = c; mode = m; }
    }
    choice[by * (st / 4) + bx] = uint(best) << 4 | uint(mode);
}
// ---- Keyframe: quantizer and stillness of every macroblock. The CPU reconstructs (intra.cpp). ----
kernel void prepare_intra(constant FrameParams &frame [[buffer(0)]], Pixels src [[buffer(1)]], device Macroblock *mbs [[buffer(4)]], device const Macroblock *prev [[buffer(8)]], Pixels before [[buffer(12)]],
                          uint2 id [[thread_position_in_grid]]) {
    int ls = int(id.y) * 16 * frame.width + int(id.x) * 16; uint mb = id.y * uint(frame.mbw) + id.x; int still = still_count(frame, src + ls, before + ls, prev[mb].still_frames);
    Macroblock m = {}; m.still_frames = uchar(still); m.qp = uchar(adaptive_qp(frame, src + ls, still)); put(mbs[mb], m);
}
