// VP8 kernels, written from RFC 6386. SPDX-License-Identifier: MIT
// How Macroblock is used here: mode = segment, nonzero = coded luma blocks in raster order, modes[0] = coded chroma
// blocks (U in bits 0-3, V in 4-7) and the block of luma averages (bit 8).
constant float INTER_ROUND = 0.25, AVERAGE_ROUND = 0.42; // the rounding offset of quantization, and that of the averages
constant float BITS_ONE = 4.5, BITS_MORE = 4.5, BITS_FAR = 1.8, BITS_BLOCK = 2.7, BITS_AVERAGES = 0.5; // roughly what the entropy coder needs
constant float LAMBDA_SQUARES = 0.78, LAMBDA_SUMS = 1.0; // the price of a bit in squared and in absolute differences, at QP 12
constant float SAME_BLOCK = 2.0, SAME_LOW = 16.0, SAME_LOW_CHROMA = 7.0; // below these many steps a difference is not coded
constant float STILL_ENOUGH = 1.6; // a mean difference with which no search is started
constant int SPARE = 4, REACH = 124; // samples around a block that interpolation may read; the longest vector, so that a difference of two fits the bitstream
inline FrameParams with_qp(FrameParams p, int qp) { p.qp = qp; p.lambda = max(1, int(rint(LAMBDA_SUMS * exp2(float(qp - 12) / 6)))); return p; }
inline float rd_lambda(int qp) { return LAMBDA_SQUARES * exp2(float(qp - 12) / 3); }
// The quantizer can only change between four segments, and sending the map of segments is expensive, so most
// pictures keep the map of an earlier one.
inline int pick_segment(constant FrameParams &p, int wanted, int before) { return p.update_map ? clamp((wanted - p.qp + VP8_SEGMENT_STEP * VP8_SEGMENT_ZERO + VP8_SEGMENT_STEP / 2) / VP8_SEGMENT_STEP, 0, VP8_SEGMENTS - 1) : before; }
inline int segment_qp(constant FrameParams &p, int segment) { return clamp(p.qp + (segment - VP8_SEGMENT_ZERO) * VP8_SEGMENT_STEP, 0, 51); }

inline float low_frequencies(thread int4 *sums) {
    for (int pass = 0; pass < 2; pass++) { int4 a = sums[0] + sums[1], b = sums[0] - sums[1], c = sums[2] + sums[3], d = sums[2] - sums[3]; sums[0] = a + c; sums[1] = a - c; sums[2] = b + d; sums[3] = b - d; transpose4(sums); }
    int4 m = max(max(abs(sums[0]), abs(sums[1])), max(abs(sums[2]), abs(sums[3]))); return float(max(max(m.x, m.y), max(m.z, m.w)));
}
kernel void classify(constant FrameParams &frame [[buffer(0)]], Pixels src [[buffer(1)]], Pixels ref [[buffer(2)]], device uchar *rec [[buffer(3)]],
                     device Macroblock *mbs [[buffer(4)]], device atomic_uint *count [[buffer(5)]], device uint *list [[buffer(6)]],
                     device const Macroblock *prev [[buffer(8)]], Pixels before [[buffer(12)]], uint2 id [[thread_position_in_grid]]) {
    int st = frame.width, ls = int(id.y) * 16 * st + int(id.x) * 16; uint mb = id.y * uint(frame.mbw) + id.x; int still = still_count(frame, src + ls, before + ls, prev[mb].still_frames);
    int segment = pick_segment(frame, adaptive_qp(frame, src + ls, still), prev[mb].mode), qp = segment_qp(frame, segment), cs = st * frame.height + int(id.y) * 8 * st + int(id.x) * 16; float q = exp2(float(qp - 4) / 6);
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
    bool changed = float(worst) >= SAME_BLOCK * q || float(cworst) >= SAME_BLOCK * q || low_frequencies(sums) >= SAME_LOW * q || float(max(max(cm.x, cm.y), max(cm.z, cm.w))) >= SAME_LOW_CHROMA * q;
    Macroblock m = {}; m.mode = uchar(segment); m.qp = uchar(qp); m.still_frames = uchar(still); put(mbs[mb], m);
    if (changed) { list[atomic_fetch_add_explicit(count, 1, memory_order_relaxed)] = mb; return; }
    for (int y = 0; y < 16; y++) *(device packed_uint4 *)(rec + ls + y * st) = *(device const packed_uint4 *)(ref + ls + y * st);
    for (int y = 0; y < 8; y++) *(device packed_uint4 *)(rec + cs + y * st) = *(device const packed_uint4 *)(ref + cs + y * st);
}
kernel void indirect_args(device const uint *count [[buffer(5)]], device uint *args [[buffer(10)]]) { args[0] = *count; args[1] = 1; args[2] = 1; }

// ---- Interpolation (18.3): six taps, and each direction rounds to whole pixel values. ----
constant float TAPS[8][6] = {{0,0,128,0,0,0}, {0,-6,123,12,-1,0}, {2,-11,108,36,-8,1}, {0,-9,93,50,-6,0}, {3,-16,77,77,-16,3}, {0,-6,50,93,-9,0}, {1,-8,36,108,-11,2}, {0,-1,12,123,-6,0}};
inline float4 rounded(float4 v) { return clamp(floor((v + 64) / 128), 0.0f, 255.0f); }

// ---- Transforms (14.3, 14.4). A coefficient is twice as large as in an orthonormal transform. ----
constant int ZIGZAG[16] = {0,1,4,8,5,2,3,6,9,12,13,10,7,11,14,15};
inline void forward4(thread float4 *m) {
    for (int pass = 0; pass < 2; pass++) { // rows of the matrix are vectors, so this transforms columns
        float4 a = m[0] + m[3], b = m[1] + m[2], c = m[0] - m[3], d = m[1] - m[2]; float4 r0 = 0.5f * (a + b), r2 = 0.5f * (a - b), r1 = 0.65328148f * c + 0.27059805f * d, r3 = 0.27059805f * c - 0.65328148f * d;
        m[0] = float4(r0.x, r1.x, r2.x, r3.x); m[1] = float4(r0.y, r1.y, r2.y, r3.y); m[2] = float4(r0.z, r1.z, r2.z, r3.z); m[3] = float4(r0.w, r1.w, r2.w, r3.w);
    }
    for (int i = 0; i < 4; i++) m[i] *= 2;
}
inline int4 high(int4 v, int c) { return (v * c) >> 16; }
inline void inverse4(thread int4 *m) {
    for (int pass = 0; pass < 2; pass++) {
        int4 a = m[0] + m[2], b = m[0] - m[2], c = high(m[1], 35468) - (m[3] + high(m[3], 20091)), d = m[1] + high(m[1], 20091) + high(m[3], 35468); m[0] = a + d; m[1] = b + c; m[2] = b - c; m[3] = a - d;
        if (pass) for (int i = 0; i < 4; i++) m[i] = (m[i] + 4) >> 3;
        transpose4(m);
    }
}
inline float level_bits(float l, int k) { return (l == 1 ? BITS_ONE : BITS_MORE + 2 * log2(l)) + BITS_FAR * float(k) / 8; }

// Every thread of the SIMD group takes one 4x4 block: 0-15 luma, 16-23 chroma.
kernel void encode_inter(constant FrameParams &frame [[buffer(0)]], Pixels src [[buffer(1)]], Pixels ref [[buffer(2)]], device uchar *rec [[buffer(3)]],
                         device Macroblock *mbs [[buffer(4)]], device const uint *list [[buffer(6)]],
                         device short *coefs [[buffer(7)]], device const Macroblock *prev [[buffer(8)]], uint item [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                         threadgroup float *rows [[threadgroup(0)]], threadgroup uchar *pred [[threadgroup(1)]], threadgroup float *averages [[threadgroup(2)]]) {
    int mb = int(list[item]); FrameParams p = with_qp(frame, mbs[mb].qp); int mx = mb % p.mbw, my = mb / p.mbw, st = p.width, ls = my * 16 * st + mx * 16, uv = st * p.height, cs = uv + my * 8 * st + mx * 16;
    int px = int(t & 1) * 8, py = int(t >> 1);
    Search s = {ref, load4(src + ls + py * st + px), load4(src + ls + py * st + px + 4), st, p.width, p.height, mx * 16, my * 16, px, py, p.lambda, REACH, int2(prev[mb].mvx, prev[mb].mvy), int2(0), INT_MAX};
    int2 mv, part; bool moving = search_whole(s, prev, mb, mx, my, p, STILL_ENOUGH, SPARE, mv, part);
    // The horizontal half of the interpolation for three neighbouring vectors: rows[column][y][x] starts three rows above the block.
    int2 centre = mv + part; const int ROWS = 23; int top = my * 16 + (centre.y >> 2) - 3, columns = moving ? 3 : 1;
    for (int i = int(t); i < ROWS * 4; i += 32) for (int c = 0; c < columns; c++) {
        int vx = centre.x + (moving ? c - 1 : 0), y = i / 4, x = (i & 3) * 4, f = vx & 3; float4 v = 0;
        if (moving) { Pixels r = ref + (top + y) * st + mx * 16 + (vx >> 2) + x; if (f == 0) v = float4(load4(r)); else { for (int k = 0; k < 6; k++) v += TAPS[f * 2][k] * float4(load4(r + k - 2)); v = rounded(v); } }
        else if (y >= 3 && y < 19) v = float4(load4(ref + (top + y) * st + mx * 16 + (vx >> 2) + x));
        for (int k = 0; k < 4; k++) rows[(c * ROWS + y) * 16 + x + k] = v[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 a = 0, b = 0; int2 best = centre; float lowest = INFINITY;
    for (int i = 0; i < (moving ? 9 : 1); i++) {
        int c = moving ? i % 3 : 0, vy = centre.y + (moving ? i / 3 - 1 : 0), f = vy & 3, at = (c * ROWS + (vy >> 2) - (centre.y >> 2) + 3 + py) * 16 + px; float4 u = 0, v = 0;
        if (f == 0) { threadgroup float *r = rows + at; u = float4(r[0], r[1], r[2], r[3]); v = float4(r[4], r[5], r[6], r[7]); }
        else { for (int k = 0; k < 6; k++) { float w = TAPS[f * 2][k]; threadgroup float *r = rows + at + (k - 2) * 16; u += w * float4(r[0], r[1], r[2], r[3]); v += w * float4(r[4], r[5], r[6], r[7]); } u = rounded(u); v = rounded(v); }
        if (!moving) { a = u; b = v; break; }
        int2 w = int2(centre.x + c - 1, vy); float cost = simd_sum(dot(abs(u - float4(s.a)), float4(1)) + dot(abs(v - float4(s.b)), float4(1))) + float(p.lambda * mv_bits(w - s.pmv));
        if (cost < lowest) { lowest = cost; best = w; a = u; b = v; }
    }
    mv = moving ? best : mv;
    for (int i = 0; i < 4; i++) { pred[py * 16 + px + i] = uchar(a[i]); pred[py * 16 + px + 4 + i] = uchar(b[i]); }
    // Chroma, both planes side by side below the luma: U in columns 0-7. The vector is in eighths of a sample here.
    int2 cat = int2(mx, my) * 8 + (mv >> 3), cf = mv & 7, cmax = int2(p.width, p.height) / 2 - 1; threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(t); i < 13 * 8; i += 32) {
        int y = clamp(cat.y + (i >> 3) - 2, 0, cmax.y), x = cat.x + (i & 7); float2 v = 0;
        if (cf.x == 0) { int xx = clamp(x, 0, cmax.x); v = float2(ref[uv + y * st + xx * 2], ref[uv + y * st + xx * 2 + 1]); }
        else { for (int k = 0; k < 6; k++) { int xx = clamp(x + k - 2, 0, cmax.x); v += TAPS[cf.x][k] * float2(ref[uv + y * st + xx * 2], ref[uv + y * st + xx * 2 + 1]); } v = clamp(floor((v + 64) / 128), 0.0f, 255.0f); }
        rows[(i >> 3) * 16 + (i & 7)] = v.x; rows[(i >> 3) * 16 + (i & 7) + 8] = v.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    { int cy = int(t >> 2), cx = int(t & 3) * 4; float4 c = 0; if (cf.y == 0) { threadgroup float *r = rows + (cy + 2) * 16 + cx; c = float4(r[0], r[1], r[2], r[3]); } else { for (int k = 0; k < 6; k++) { threadgroup float *r = rows + (cy + k) * 16 + cx; c += TAPS[cf.y][k] * float4(r[0], r[1], r[2], r[3]); } c = rounded(c); }
      for (int i = 0; i < 4; i++) pred[(16 + cy) * 16 + cx + i] = uchar(c[i]); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // This thread's block: where it is in the picture, and its samples there are `inc` apart.
    bool on = t < 24, luma = t < 16; int bx = luma ? int(t & 3) * 4 : int(t & 1) * 4, by = luma ? int(t >> 2) * 4 : int((t - 16) >> 1 & 1) * 4, plane = luma ? 0 : int(t - 16) >> 2, inc = luma ? 1 : 2;
    int at = luma ? ls + by * st + bx : cs + by * st + bx * 2 + plane, from = luma ? by * 16 + bx : (16 + by) * 16 + plane * 8 + bx; Vp8Steps steps = vp8_steps(p.qp); float lambda = rd_lambda(p.qp) * 4; // coefficients are twice, their squares four times as large
    float4 m[4]; int4 base[4]; for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) { int v = on ? int(pred[from + y * 16 + x]) : 0; base[y][x] = v; m[y][x] = on ? float(int(src[at + y * st + x * inc]) - v) : 0; }
    forward4(m); if (luma) averages[t] = m[0][0];
    float dcstep = float(luma ? steps.y1dc : steps.uvdc), acstep = float(luma ? steps.y1ac : steps.uvac), won = 0, paid = BITS_BLOCK; short level[16]; int first = luma ? 1 : 0; level[0] = 0;
    for (int k = first; k < 16; k++) {
        int r = ZIGZAG[k]; float step = k ? acstep : dcstep, c = m[r >> 2][r & 3], l = min(floor(abs(c) / step + INTER_ROUND), 2047.0f), d = abs(c) - l * step; level[k] = short(c < 0 ? -l : l);
        if (l > 0) { won += c * c - d * d; paid += level_bits(l, k); }
    }
    bool keep = on && won > lambda * paid; if (!keep) for (int k = 0; k < 16; k++) level[k] = 0;
    // The averages of the luma blocks have a transform of their own (14.3); thread k computes coefficient k.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constant char4 *WALSH = WALSH_ROWS; float y2 = 0; if (luma) for (int i = 0; i < 16; i++) y2 += float(WALSH[t >> 2][i >> 2] * WALSH[t & 3][i & 3]) * averages[i];
    y2 *= 0.5f; float ystep = float(t == 0 ? steps.y2dc : steps.y2ac), l2 = luma ? min(floor(abs(y2) / ystep + AVERAGE_ROUND), 2047.0f) : 0, d2 = abs(y2) - l2 * ystep;
    int scan = 0; for (int k = 0; k < 16; k++) if (ZIGZAG[k] == int(t)) scan = k;
    float won2 = simd_sum(l2 > 0 ? y2 * y2 - d2 * d2 : 0), paid2 = simd_sum(l2 > 0 ? level_bits(l2, scan) : 0) + BITS_AVERAGES; bool keep2 = won2 > lambda * 4 * paid2; if (!keep2) l2 = 0; // these are twice as large once more
    threadgroup_barrier(mem_flags::mem_threadgroup); float back2 = (y2 < 0 ? -l2 : l2) * ystep; if (luma) averages[t] = back2; threadgroup_barrier(mem_flags::mem_threadgroup);
    int dc = 0; if (luma && keep2) { float v = 0; for (int i = 0; i < 16; i++) v += float(WALSH[i >> 2][t >> 2] * WALSH[i & 3][t & 3]) * averages[i]; dc = (int(v) + 3) >> 3; }
    uint coded = simd_or(keep ? 1u << t : 0u); device short *coef = coefs + mb * COEF_PER_MB;
    if (on && keep) for (int k = 0; k < 16; k++) coef[t * 16 + k] = level[k];
    if (luma && keep2) coef[VP8_Y2 + scan] = short(y2 < 0 ? -l2 : l2);
    int4 r[4] = {0, 0, 0, 0}; if (keep) for (int k = first; k < 16; k++) { int q = ZIGZAG[k]; r[q >> 2][q & 3] = int(level[k]) * int(k ? acstep : dcstep); }
    if (luma) r[0][0] = dc; inverse4(r);
    if (on) for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) rec[at + y * st + x * inc] = uchar(clamp(base[y][x] + r[y][x], 0, 255));
    if (t == 0) { Macroblock out = {short(mv.x), short(mv.y), MB_INTER, mbs[mb].mode, 0, 0, coded & 0xffff, uchar(p.qp), mbs[mb].still_frames, {0, 0}, {0, 0}, {{0, 0}, {0, 0}, {0, 0}, {0, 0}}}; out.modes[0] = coded >> 16 | (keep2 ? 256u : 0u); put(mbs[mb], out); }
}

// ---- Keyframe: a direction for every 4x4 block and for every macroblock, from the source picture. The CPU
// reconstructs in order (vp8_intra.cpp). ----
inline int satd4(thread int4 *r) {
    for (int pass = 0; pass < 2; pass++) { int4 a = r[0] + r[1], b = r[0] - r[1], c = r[2] + r[3], d = r[2] - r[3]; r[0] = a + c; r[1] = a - c; r[2] = b - d; r[3] = b + d; transpose4(r); }
    return (sum4(abs(r[0])) + sum4(abs(r[1])) + sum4(abs(r[2])) + sum4(abs(r[3]))) / 2;
}
kernel void choose_intra(constant FrameParams &p [[buffer(0)]], Pixels src [[buffer(1)]], device uint *choice [[buffer(11)]], uint2 id [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    int st = p.width, mb = int(id.y) * p.mbw + int(id.x), x0 = int(id.x) * 16, y0 = int(id.y) * 16; if (t >= 16) return; int bx = int(t & 3), by = int(t >> 2); Pixels m = src + y0 * st + x0, s = m + by * 4 * st + bx * 4; int4 px[4]; for (int y = 0; y < 4; y++) px[y] = load4(s + y * st);
    short e[13]; bool top = y0 + by > 0, left = x0 + bx > 0; Pixels corner = m - st; // e: left from the bottom up, corner, eight above
    for (int i = 0; i < 4; i++) { e[3 - i] = left ? s[i * st - 1] : 129; e[5 + i] = top ? s[i - st] : 127; }
    e[4] = !top ? 127 : !left ? 129 : s[-st - 1];
    for (int i = 0; i < 4; i++) e[9 + i] = bx < 3 ? (top ? s[4 + i - st] : 127) : y0 == 0 ? 127 : x0 + 16 < st ? corner[16 + i] : corner[15];
    int best = INT_MAX, mode = 0;
    for (int k = 0; k < VP8_BLOCK_MODES; k++) { short q[16]; vp8_predict_block(k, e, q); int4 r[4]; for (int y = 0; y < 4; y++) r[y] = px[y] - int4(q[y * 4], q[y * 4 + 1], q[y * 4 + 2], q[y * 4 + 3]); int c = satd4(r); if (c < best) { best = c; mode = k; } }
    choice[mb * VP8_CHOICES + t] = uint(best) << 4 | uint(mode);
    int sums[2] = {0, 0}; if (y0) for (int i = int(t); i < 16; i += 16) sums[0] += corner[i]; if (x0) sums[1] += m[int(t) * st - 1]; int above = simd_sum(sums[0]), beside = simd_sum(sums[1]), dc = y0 && x0 ? (above + beside + 16) >> 5 : y0 || x0 ? (above + beside + 8) >> 4 : 128, whole = INT_MAX, pick = 0;
    for (int k = 0; k < 4; k++) {
        int4 r[4]; for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) { int A = y0 ? int(corner[bx * 4 + x]) : 127, L = x0 ? int(m[(by * 4 + y) * st - 1]) : 129, P = !y0 ? 127 : !x0 ? 129 : int(corner[-1]); r[y][x] = px[y][x] - (k == 0 ? dc : k == 1 ? A : k == 2 ? L : clamp(L + A - P, 0, 255)); }
        int c = simd_sum(satd4(r)); if (c < whole) { whole = c; pick = k; }
    }
    if (t == 0) choice[mb * VP8_CHOICES + 16] = uint(whole) << 4 | uint(pick);
}
kernel void prepare_intra(constant FrameParams &frame [[buffer(0)]], Pixels src [[buffer(1)]], device Macroblock *mbs [[buffer(4)]], device const Macroblock *prev [[buffer(8)]], Pixels before [[buffer(12)]],
                          uint2 id [[thread_position_in_grid]]) {
    int ls = int(id.y) * 16 * frame.width + int(id.x) * 16; uint mb = id.y * uint(frame.mbw) + id.x; int still = still_count(frame, src + ls, before + ls, prev[mb].still_frames), segment = pick_segment(frame, adaptive_qp(frame, src + ls, still), 0);
    Macroblock m = {}; m.type = MB_INTRA16; m.mode = uchar(segment); m.still_frames = uchar(still); m.qp = uchar(segment_qp(frame, segment)); put(mbs[mb], m);
}
