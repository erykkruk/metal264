// metal264 kernels, written from ITU-T H.264. SPDX-License-Identifier: MIT
constant int QUANT[6][3] = {{13107,5243,8066},{11916,4660,7490},{10082,4194,6554},{9362,3647,5825},{8192,3355,5243},{7282,2893,4559}};
constant int DEQUANT[6][3] = {{10,16,13},{11,18,14},{13,20,16},{14,23,18},{16,25,20},{18,29,23}};
constant int POS_CLASS[16] = {0,2,0,2, 2,1,2,1, 0,2,0,2, 2,1,2,1};
constant int ZIGZAG[16] = {0,1,4,8,5,2,3,6,9,12,13,10,7,11,14,15};
constant float AQ_NEUTRAL = 14.5, AQ_RANGE = 6; constant int MIN_MB_QP = 14;
constant int MAX_LEVEL = 2000; // keeps CAVLC level_prefix <= 15, as Baseline requires

typedef device const uchar *Pixels;
inline int4 load4(Pixels p) { return int4(*(device const packed_uchar4 *)p); }
inline void store4(device uchar *p, int4 v) { *(device packed_uchar4 *)p = packed_uchar4(uchar4(clamp(v, 0, 255))); }
inline int sum4(int4 v) { return v.x + v.y + v.z + v.w; }

// ---- Quantizer per macroblock. ----
constant uchar CHROMA_QP[52] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,29,30,31,32,32,33,34,34,35,35,36,36,37,37,37,38,38,38,39,39,39,39};
inline FrameParams with_qp(FrameParams p, int qp) { p.qp = qp; p.qpc = CHROMA_QP[qp]; p.lambda = max(1, int(rint(exp2(float(qp - 12) / 6)))); return p; }
// Errors show in flat areas and hide in busy ones, so the quantizer follows the log of the variance.
inline int adaptive_qp(FrameParams p, Pixels luma) {
    if (p.aq <= 0) return p.qp;
    int sum = 0, squares = 0;
    for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x += 4) { int4 v = load4(luma + y * p.width + x); sum += sum4(v); squares += sum4(v * v); }
    float energy = float(squares) - float(sum) * float(sum) / 256;
    return clamp(p.qp + int(rint(clamp(p.aq * (log2(max(energy, 1.0f)) - AQ_NEUTRAL), -AQ_RANGE, AQ_RANGE))), MIN_MB_QP, 51);
}

// ---- 4x4 transform. A block is four rows of int4. ----
inline void transpose4(thread int4 *m) {
    int4 a = m[0], b = m[1], c = m[2], d = m[3];
    m[0] = int4(a.x,b.x,c.x,d.x); m[1] = int4(a.y,b.y,c.y,d.y); m[2] = int4(a.z,b.z,c.z,d.z); m[3] = int4(a.w,b.w,c.w,d.w);
}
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
inline int quantize(int c, int qp, int cls, int round_div) {
    int bits = 15 + qp / 6, l = int((uint(abs(c)) * uint(QUANT[qp % 6][cls]) + uint((1 << bits) / round_div)) >> bits);
    l = min(l, MAX_LEVEL); return c < 0 ? -l : l;
}
inline int quantize_dc(int c, int qp, int round_div) {
    int bits = 16 + qp / 6, l = int((uint(abs(c)) * uint(QUANT[qp % 6][0]) + uint((1 << bits) / round_div)) >> bits);
    l = min(l, MAX_LEVEL); return c < 0 ? -l : l;
}
inline int dequantize(int l, int qp, int cls) { return (l * DEQUANT[qp % 6][cls]) << (qp / 6); }

// Quantizes `m` from zigzag position `first` into `out`; returns sum of |level|, big levels weigh more.
inline int quantize_block(thread int4 *m, thread short *out, int qp, int first, int round_div) {
    int cost = 0; if (first) out[0] = 0;
    for (int k = first; k < 16; k++) {
        int r = ZIGZAG[k], l = quantize(m[r >> 2][r & 3], qp, POS_CLASS[r], round_div);
        out[k] = short(l); cost += abs(l) > 1 ? 9 : abs(l);
    }
    return cost;
}
inline void dequantize_block(thread const short *in, thread int4 *m, int qp, int first) {
    for (int k = first; k < 16; k++) { int r = ZIGZAG[k]; m[r >> 2][r & 3] = dequantize(in[k], qp, POS_CLASS[r]); }
}

// ---- Chroma residual, shared by inter and intra. Prediction is already in `rec` form in pred[plane][row]. ----
// Returns the chroma part of coded_block_pattern (0, 1 = DC, 2 = DC + AC).
int code_chroma(Pixels src, device uchar *rec, int stride, thread const uchar *pred, device short *coef, int qpc, int round_div) {
    thread short level[8][16]; int4 dc[2]; int ac_cost = 0, dc_any = 0;
    for (int pl = 0; pl < 2; pl++) for (int b = 0; b < 4; b++) {
        int bx = (b & 1) * 4, by = (b >> 1) * 4; int4 m[4];
        for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++)
            m[y][x] = int(src[(by + y) * stride + (bx + x) * 2 + pl]) - int(pred[pl * 64 + (by + y) * 8 + bx + x]);
        forward4x4(m); dc[pl][b] = m[0][0];
        ac_cost += quantize_block(m, level[pl * 4 + b], qpc, 1, round_div);
    }
    bool ac = ac_cost > 3;
    for (int pl = 0; pl < 2; pl++) {
        int4 d = dc[pl], h = int4(d.x + d.y + d.z + d.w, d.x - d.y + d.z - d.w, d.x + d.y - d.z - d.w, d.x - d.y - d.z + d.w), q;
        for (int i = 0; i < 4; i++) { q[i] = quantize_dc(h[i], qpc, round_div); coef[COEF_CHROMA_DC + pl * 4 + i] = short(q[i]); dc_any |= q[i]; }
        int4 f = int4(q.x + q.y + q.z + q.w, q.x - q.y + q.z - q.w, q.x + q.y - q.z - q.w, q.x - q.y - q.z + q.w);
        dc[pl] = ((f * (16 * DEQUANT[qpc % 6][0])) << (qpc / 6)) >> 5;
    }
    for (int pl = 0; pl < 2; pl++) for (int b = 0; b < 4; b++) {
        int bx = (b & 1) * 4, by = (b >> 1) * 4, i = pl * 4 + b; int4 m[4] = {0, 0, 0, 0};
        if (ac) dequantize_block(level[i], m, qpc, 1);
        for (int k = 0; k < 16; k++) coef[COEF_CHROMA_AC + i * 16 + k] = ac && k ? level[i][k] : short(0);
        m[0][0] = dc[pl][b]; inverse4x4(m);
        for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++)
            rec[(by + y) * stride + (bx + x) * 2 + pl] = uchar(clamp(m[y][x] + int(pred[pl * 64 + (by + y) * 8 + bx + x]), 0, 255));
    }
    return ac ? 2 : dc_any ? 1 : 0;
}

// ---- Pass 1 of a P frame: macroblocks that did not change are copied, the rest go to a work list. ----
kernel void classify(constant FrameParams &frame [[buffer(0)]], Pixels src [[buffer(1)]], Pixels ref [[buffer(2)]], device uchar *rec [[buffer(3)]],
                     device Macroblock *mbs [[buffer(4)]], device atomic_uint *count [[buffer(5)]], device uint *list [[buffer(6)]],
                     uint2 id [[thread_position_in_grid]]) {
    int st = frame.width, ls = int(id.y) * 16 * st + int(id.x) * 16; FrameParams p = with_qp(frame, adaptive_qp(frame, src + ls)); int cs = st * p.height + int(id.y) * 8 * st + int(id.x) * 16;
    // SAD of a 4x4 block below ~2 quantizer steps cannot produce a nonzero level.
    int limit = (DEQUANT[p.qp % 6][0] << (p.qp / 6)) >> 3, climit = (DEQUANT[p.qpc % 6][0] << (p.qpc / 6)) >> 3, worst = 0, cworst = 0;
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
    uint mb = id.y * uint(p.mbw) + id.x; Macroblock m = {}; m.qp = uchar(p.qp); mbs[mb] = m;
    if (worst >= limit || cworst >= climit) { list[atomic_fetch_add_explicit(count, 1, memory_order_relaxed)] = mb; return; }
    for (int y = 0; y < 16; y++) *(device packed_uint4 *)(rec + ls + y * st) = *(device const packed_uint4 *)(ref + ls + y * st);
    for (int y = 0; y < 8; y++) *(device packed_uint4 *)(rec + cs + y * st) = *(device const packed_uint4 *)(ref + cs + y * st);
}
// Sizes the next two passes; a frame without changes skips both.
kernel void indirect_args(constant FrameParams &p [[buffer(0)]], device const uint *count [[buffer(5)]], device uint *args [[buffer(10)]]) {
    bool any = *count > 0; args[0] = (*count + 31) / 32; args[1] = 1; args[2] = 1;
    args[3] = any ? uint(p.width / 4 + 31) / 32 : 0; args[4] = uint(p.height) / 4; args[5] = 1;
}

// ---- Luma sub-pixel prediction (8.4.2.2.1), four pixels at a time. ----
inline int4 tap(int4 a, int4 b, int4 c, int4 d, int4 e, int4 f) { return a - 5 * b + 20 * c + 20 * d - 5 * e + f; }
inline int4 row_tap(Pixels r) { return tap(load4(r - 2), load4(r - 1), load4(r), load4(r + 1), load4(r + 2), load4(r + 3)); }
inline int4 half_h(Pixels r) { return clamp((row_tap(r) + 16) >> 5, 0, 255); }
inline int4 half_v(Pixels r, int st) { return clamp((tap(load4(r - 2*st), load4(r - st), load4(r), load4(r + st), load4(r + 2*st), load4(r + 3*st)) + 16) >> 5, 0, 255); }
inline int4 half_c(Pixels r, int st) { return clamp((tap(row_tap(r - 2*st), row_tap(r - st), row_tap(r), row_tap(r + st), row_tap(r + 2*st), row_tap(r + 3*st)) + 512) >> 10, 0, 255); }
inline int4 avg(int4 a, int4 b) { return (a + b + 1) >> 1; }
// The reference as four planes: full, half-right, half-down, half-both. Computed once per frame, so a
// search step is two loads instead of up to 36.
kernel void interpolate(constant FrameParams &p [[buffer(0)]], Pixels ref [[buffer(2)]], device uchar *planes [[buffer(9)]], uint2 id [[thread_position_in_grid]]) {
    if (int(id.x) >= p.width / 4) return;
    int st = p.width, o = int(id.y) * st + int(id.x) * 4, n = st * p.height; Pixels r = ref + o;
    store4(planes + o, load4(r)); // vectors never read half samples this close to an edge, see try_mv
    if (int(id.x) == 0 || int(id.x) >= st / 4 - 1 || int(id.y) < 2 || int(id.y) >= p.height - 3) {
        bool wide = int(id.x) > 0 && int(id.x) < st / 4 - 1, tall = int(id.y) >= 2 && int(id.y) < p.height - 3;
        if (wide) store4(planes + n + o, half_h(r)); 
        if (tall) store4(planes + 2 * n + o, half_v(r, st));
        for (int x = 0; x < 4; x++) {
            int px = int(id.x) * 4 + x; if (px < 2 || px >= st - 3) continue; int c[6], h = 0;
            for (int j = 0; j < 6; j++) { int y = clamp(int(id.y) + j - 2, 0, p.height - 1) - int(id.y); Pixels q = r + y * st + x; c[j] = q[-2] - 5 * q[-1] + 20 * q[0] + 20 * q[1] - 5 * q[2] + q[3]; }
            h = clamp((c[2] + 16) >> 5, 0, 255); planes[n + o + x] = uchar(h);
            planes[3 * n + o + x] = uchar(clamp((c[0] - 5 * c[1] + 20 * c[2] + 20 * c[3] - 5 * c[4] + c[5] + 512) >> 10, 0, 255));
        }
        return;
    }
    store4(planes + n + o, half_h(r)); store4(planes + 2 * n + o, half_v(r, st)); store4(planes + 3 * n + o, half_c(r, st));
}
// Every quarter position is the average of two samples from those planes (Table 8-12): plane, then x and y offset.
constant uchar3 QPEL_A[16] = {{0,0,0},{0,0,0},{1,0,0},{1,0,0},{0,0,0},{1,0,0},{1,0,0},{1,0,0},{2,0,0},{2,0,0},{3,0,0},{3,0,0},{2,0,0},{2,0,0},{3,0,0},{1,0,1}};
constant uchar3 QPEL_B[16] = {{0,0,0},{1,0,0},{1,0,0},{0,1,0},{2,0,0},{2,0,0},{3,0,0},{2,1,0},{2,0,0},{3,0,0},{3,0,0},{2,1,0},{0,0,1},{1,0,1},{1,0,1},{2,1,0}};
struct Predictor { Pixels a, b; };
inline Predictor predictor(Pixels planes, int n, int st, int2 pos, int2 f) {
    int3 a = int3(QPEL_A[f.y * 4 + f.x]), b = int3(QPEL_B[f.y * 4 + f.x]); int o = pos.y * st + pos.x;
    return {planes + a.x * n + a.z * st + a.y + o, planes + b.x * n + b.z * st + b.y + o};
}
inline int4 predict4(Predictor p, int o) { return avg(load4(p.a + o), load4(p.b + o)); }
inline int mv_bits(int2 d) { uint2 u = uint2(abs(d)) * 2 + 1; return 2 * int(64 - clz(u.x) - clz(u.y)) - 2; }

struct Search { Pixels src, planes; int st, w, h, x, y, lambda; int2 pmv, best; int cost; };
void try_mv(thread Search &s, int2 mv) {
    int2 i = mv >> 2, f = mv & 3, pos = int2(s.x, s.y) + i;
    int2 lo = select(int2(0), int2(2), f != 0), hi = int2(s.w, s.h) - 16 - select(int2(0), int2(3), f != 0);
    if (any(pos < lo) || any(pos > hi)) return;
    int c = s.lambda * mv_bits(mv - s.pmv); Predictor r = predictor(s.planes, s.w * s.h, s.st, pos, f);
    for (int y = 0; y < 16 && c < s.cost; y++) for (int x = 0; x < 16; x += 4) c += sum4(abs(load4(s.src + y * s.st + x) - predict4(r, y * s.st + x)));
    if (c < s.cost) { s.cost = c; s.best = mv; }
}

// ---- Pass 2 of a P frame: motion search, residual and reconstruction of the listed macroblocks. ----
kernel void encode_inter(constant FrameParams &frame [[buffer(0)]], Pixels src [[buffer(1)]], Pixels ref [[buffer(2)]], device uchar *rec [[buffer(3)]],
                         device Macroblock *mbs [[buffer(4)]], device const uint *count [[buffer(5)]], device const uint *list [[buffer(6)]],
                         device short *coefs [[buffer(7)]], device const Macroblock *prev [[buffer(8)]], Pixels planes [[buffer(9)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= *count) return;
    int mb = int(list[tid]); FrameParams p = with_qp(frame, mbs[mb].qp); int mx = mb % p.mbw, my = mb / p.mbw, st = p.width, ls = my * 16 * st + mx * 16, uv = st * p.height, cs = uv + my * 8 * st + mx * 16;
    Search s = {src + ls, planes, st, p.width, p.height, mx * 16, my * 16, p.lambda, int2(0), int2(0), INT_MAX};
    s.pmv = int2(prev[mb].mvx, prev[mb].mvy);
    try_mv(s, int2(0));
    if (s.cost > 256 + p.lambda * 8) {
        try_mv(s, s.pmv);
        if (mx > 0) try_mv(s, int2(prev[mb - 1].mvx, prev[mb - 1].mvy));
        if (mx < p.mbw - 1) try_mv(s, int2(prev[mb + 1].mvx, prev[mb + 1].mvy));
        if (my > 0) try_mv(s, int2(prev[mb - p.mbw].mvx, prev[mb - p.mbw].mvy));
        if (my < p.mbh - 1) try_mv(s, int2(prev[mb + p.mbw].mvx, prev[mb + p.mbw].mvy));
        s.best &= ~3; s.cost = INT_MAX; try_mv(s, s.best);
        for (int step = 32; step >= 4;) {
            int2 c = s.best;
            try_mv(s, c + int2(step, 0)); try_mv(s, c - int2(step, 0)); try_mv(s, c + int2(0, step)); try_mv(s, c - int2(0, step));
            if (all(c == s.best)) step >>= 1;
        }
        for (int step = 2; step >= 1; step--) {
            int2 c = s.best;
            for (int dy = -step; dy <= step; dy += step) for (int dx = -step; dx <= step; dx += step) if (dx || dy) try_mv(s, c + int2(dx, dy));
        }
    }
    int2 mv = s.best, i = mv >> 2, f = mv & 3; Predictor r = predictor(planes, uv, st, int2(mx, my) * 16 + i, f); device short *coef = coefs + mb * COEF_PER_MB;
    Macroblock out = {short(mv.x), short(mv.y), MB_INTER, 0, 0, 0, 0, uchar(p.qp), {0, 0, 0}, {0, 0}};
    for (int q = 0; q < 4; q++) {
        thread short level[4][16]; int4 pred[4][4]; int cost = 0, qx = (q & 1) * 8, qy = (q >> 1) * 8;
        for (int b = 0; b < 4; b++) {
            int bx = qx + (b & 1) * 4, by = qy + (b >> 1) * 4; int4 m[4];
            for (int y = 0; y < 4; y++) { pred[b][y] = predict4(r, (by + y) * st + bx); m[y] = load4(src + ls + (by + y) * st + bx) - pred[b][y]; }
            forward4x4(m); cost += quantize_block(m, level[b], p.qp, 0, 4);
        }
        bool coded = cost > 2; if (coded) out.cbp |= 1 << q;
        for (int b = 0; b < 4; b++) {
            int bx = qx + (b & 1) * 4, by = qy + (b >> 1) * 4, any = 0; int4 m[4] = {0, 0, 0, 0};
            if (coded) {
                for (int k = 0; k < 16; k++) { coef[(by + bx / 4) * 16 + k] = level[b][k]; any |= level[b][k]; }
                if (any) { out.nonzero |= 1u << (by + bx / 4); dequantize_block(level[b], m, p.qp, 0); inverse4x4(m); }
            }
            for (int y = 0; y < 4; y++) store4(rec + ls + (by + y) * st + bx, pred[b][y] + m[y]);
        }
    }
    thread uchar cp[128]; int2 ci = mv >> 3, cf = mv & 7, cmax = int2(p.width, p.height) / 2 - 1;
    for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) {
        int2 a = clamp(int2(mx, my) * 8 + ci + int2(x, y), int2(0), cmax), b = clamp(int2(mx, my) * 8 + ci + int2(x, y) + 1, int2(0), cmax);
        for (int pl = 0; pl < 2; pl++)
            cp[pl * 64 + y * 8 + x] = uchar(((8 - cf.x) * (8 - cf.y) * int(ref[uv + a.y * st + a.x * 2 + pl]) + cf.x * (8 - cf.y) * int(ref[uv + a.y * st + b.x * 2 + pl]) +
                (8 - cf.x) * cf.y * int(ref[uv + b.y * st + a.x * 2 + pl]) + cf.x * cf.y * int(ref[uv + b.y * st + b.x * 2 + pl]) + 32) >> 6);
    }
    out.cbp |= uchar(code_chroma(src + cs, rec + cs, st, cp, coef, p.qpc, 6) << 4);
    mbs[mb] = out;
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
kernel void choose_intra4(constant FrameParams &p [[buffer(0)]], Pixels src [[buffer(1)]], device uint *choice [[buffer(11)]], uint2 id [[thread_position_in_grid]]) {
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
constant uchar LUMA_ORDER[16] = {0,1,4,5,2,3,6,7,8,9,12,13,10,11,14,15};
inline int mode_at(uint2 modes, int block) { return int((modes[block >> 3] >> ((block & 7) * 4)) & 15); }

// ---- Intra frame, one anti-diagonal of macroblocks per dispatch. ----
kernel void encode_intra(constant FrameParams &frame [[buffer(0)]], Pixels src [[buffer(1)]], device uchar *rec [[buffer(3)]], device Macroblock *mbs [[buffer(4)]],
                         device short *coefs [[buffer(7)]], device const uint *choice [[buffer(11)]], uint tid [[thread_position_in_grid]]) {
    int mx = max(0, frame.diagonal - frame.mbh + 1) + int(tid), my = frame.diagonal - mx, mb = my * frame.mbw + mx, st = frame.width, ls = my * 16 * st + mx * 16;
    FrameParams p = with_qp(frame, adaptive_qp(frame, src + ls)); int cs = st * p.height + my * 8 * st + mx * 16; bool left = mx > 0, top = my > 0;
    device short *coef = coefs + mb * COEF_PER_MB; Macroblock out = {0, 0, MB_INTRA16, 2, 0, 0, 0, uchar(p.qp), {0, 0, 0}, {0x22222222u, 0x22222222u}};
    int dc = 0; if (top) for (int i = 0; i < 16; i++) dc += rec[ls - st + i]; if (left) for (int i = 0; i < 16; i++) dc += rec[ls + i * st - 1];
    dc = top && left ? (dc + 16) >> 5 : top || left ? (dc + 8) >> 4 : 128;
    int3 sad = 0;
    for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) { int v = src[ls + y * st + x]; sad += int3(top ? abs(v - rec[ls - st + x]) : 256, left ? abs(v - rec[ls + y * st - 1]) : 256, abs(v - dc)); }
    out.mode = uchar(sad.x <= sad.y && sad.x <= sad.z ? 0 : sad.y <= sad.z ? 1 : 2);
    int cost16 = min3(sad.x, sad.y, sad.z), cost4 = p.lambda * 80; uint2 modes = 0; // 80: what sixteen modes cost in bits, roughly
    for (int b = 0; b < 16; b++) { uint c = choice[(my * 4 + (b >> 2)) * (st / 4) + mx * 4 + (b & 3)]; cost4 += int(c >> 4); modes[b >> 3] |= (c & 15) << ((b & 7) * 4); }
    bool small = cost4 < cost16; thread uchar local[16][16]; thread short small_level[16][16]; uint small_nonzero = 0; int small_cost[4] = {0, 0, 0, 0};
    // Blocks depend on each other, so they are reconstructed in coding order, in a local copy.
    for (int n = 0; n < 16 && small; n++) {
        int b = LUMA_ORDER[n], bx = (b & 3) * 4, by = (b >> 2) * 4, mode = mode_at(modes, b); bool l = bx > 0 || left, t = by > 0 || top; int e[13];
        auto at = [&](int x, int y) -> int { return x >= 0 && y >= 0 && x < 16 ? int(local[y][x]) : int(rec[ls + y * st + x]); };
        for (int i = 0; i < 4; i++) { e[3 - i] = l ? at(bx - 1, by + i) : 128; e[5 + i] = t ? at(bx + i, by - 1) : 128; }
        e[4] = l && t ? at(bx - 1, by - 1) : 128;
        bool has_right = t && !(n == 3 || n == 5 || n == 7 || n == 11 || n == 13 || n == 15); // n == 5: modes 3 and 7 are never chosen there
        for (int i = 4; i < 8; i++) e[5 + i] = has_right ? at(bx + i, by - 1) : e[8];
        int4 m[4], pr[4];
        for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) { pr[y][x] = predict_4x4(mode, e, l, t, x, y); m[y][x] = int(src[ls + (by + y) * st + bx + x]) - pr[y][x]; }
        forward4x4(m); int c = quantize_block(m, small_level[b], p.qp, 0, 3); small_cost[n >> 2] += c;
        for (int y = 0; y < 4; y++) m[y] = 0;
        if (c) { small_nonzero |= 1u << b; dequantize_block(small_level[b], m, p.qp, 0); inverse4x4(m); }
        for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) local[by + y][bx + x] = uchar(clamp(pr[y][x] + m[y][x], 0, 255));
    }
    if (small) {
        out.type = MB_INTRA4; out.mode = 0; out.modes[0] = modes.x; out.modes[1] = modes.y; out.nonzero = small_nonzero;
        for (int q = 0; q < 4; q++) if (small_cost[q]) out.cbp |= 1 << q;
        for (int b = 0; b < 16; b++) for (int i = 0; i < 16; i++) coef[b * 16 + i] = small_level[b][i];
        for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) rec[ls + y * st + x] = local[y][x];
    } else {
    thread uchar pred[256];
    for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) pred[y * 16 + x] = out.mode == 0 ? rec[ls - st + x] : out.mode == 1 ? rec[ls + y * st - 1] : uchar(dc);
    thread short level[16][16]; int4 d[4]; int ac_cost = 0;
    for (int b = 0; b < 16; b++) {
        int bx = (b & 3) * 4, by = (b >> 2) * 4; int4 m[4];
        for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) m[y][x] = int(src[ls + (by + y) * st + bx + x]) - int(pred[(by + y) * 16 + bx + x]);
        forward4x4(m); d[b >> 2][b & 3] = m[0][0]; ac_cost += quantize_block(m, level[b], p.qp, 1, 3);
    }
    for (int pass = 0; pass < 2; pass++) { int4 a = d[0]+d[1], b = d[0]-d[1], c = d[2]+d[3], e = d[2]-d[3]; d[0] = a+c; d[1] = a-c; d[2] = b-e; d[3] = b+e; transpose4(d); }
    int4 q[4];
    for (int k = 0; k < 16; k++) { int z = ZIGZAG[k], v = d[z >> 2][z & 3]; v = (v + (v >= 0 ? 1 : 0)) >> 1; int l = quantize_dc(v, p.qp, 3); q[z >> 2][z & 3] = l; coef[COEF_LUMA_DC + k] = short(l); }
    for (int pass = 0; pass < 2; pass++) { int4 a = q[0]+q[1], b = q[0]-q[1], c = q[2]+q[3], e = q[2]-q[3]; q[0] = a+c; q[1] = a-c; q[2] = b-e; q[3] = b+e; transpose4(q); }
    int scale = 16 * DEQUANT[p.qp % 6][0], qd = p.qp / 6; bool ac = ac_cost > 0; if (ac) out.cbp = 15;
    for (int b = 0; b < 16; b++) {
        int bx = (b & 3) * 4, by = (b >> 2) * 4, any = 0; int4 m[4] = {0, 0, 0, 0};
        if (ac) dequantize_block(level[b], m, p.qp, 1);
        for (int k = 0; k < 16; k++) { short v = ac && k ? level[b][k] : short(0); coef[b * 16 + k] = v; any |= v; }
        if (any) out.nonzero |= 1u << b;
        int v = q[b >> 2][b & 3] * scale; m[0][0] = qd >= 6 ? v << (qd - 6) : (v + (1 << (5 - qd))) >> (6 - qd); inverse4x4(m);
        for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) rec[ls + (by + y) * st + bx + x] = uchar(clamp(m[y][x] + int(pred[(by + y) * 16 + bx + x]), 0, 255));
    }
    }
    thread uchar cp[128]; int3 csad = 0; int cdc[2][4];
    for (int pl = 0; pl < 2; pl++) for (int b = 0; b < 4; b++) {
        int t = 0, l = 0, bx = b & 1, by = b >> 1;
        if (top) for (int k = 0; k < 4; k++) t += rec[cs - st + (bx * 4 + k) * 2 + pl];
        if (left) for (int k = 0; k < 4; k++) l += rec[cs + (by * 4 + k) * st - 2 + pl];
        bool ut = top && !(b == 2 && left), ul = left && !(b == 1 && top);
        cdc[pl][b] = ut && ul ? (t + l + 4) >> 3 : ut ? (t + 2) >> 2 : ul ? (l + 2) >> 2 : 128;
    }
    for (int pl = 0; pl < 2; pl++) for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) {
        int v = src[cs + y * st + x * 2 + pl];
        csad += int3(abs(v - cdc[pl][(y >> 2) * 2 + (x >> 2)]), left ? abs(v - rec[cs + y * st - 2 + pl]) : 256, top ? abs(v - rec[cs - st + x * 2 + pl]) : 256);
    }
    out.chroma_mode = uchar(csad.x <= csad.y && csad.x <= csad.z ? 0 : csad.y <= csad.z ? 1 : 2);
    for (int pl = 0; pl < 2; pl++) for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++)
        cp[pl * 64 + y * 8 + x] = out.chroma_mode == 0 ? uchar(cdc[pl][(y >> 2) * 2 + (x >> 2)]) : out.chroma_mode == 1 ? rec[cs + y * st - 2 + pl] : rec[cs - st + x * 2 + pl];
    out.cbp |= uchar(code_chroma(src + cs, rec + cs, st, cp, coef, p.qpc, 3) << 4);
    mbs[mb] = out;
}

// ---- Input from an IOSurface: read on the GPU, extended to whole macroblocks, one 2x2 block per thread. ----
kernel void stage_nv12(constant FrameParams &p [[buffer(0)]], device uchar *out [[buffer(1)]], texture2d<uint, access::read> luma [[texture(0)]], texture2d<uint, access::read> chroma [[texture(1)]],
                       uint2 id [[thread_position_in_grid]]) {
    int2 at = int2(id) * 2, last = int2(p.source_width, p.source_height) - 1;
    for (int i = 0; i < 4; i++) { int2 q = at + int2(i & 1, i >> 1); out[q.y * p.width + q.x] = uchar(luma.read(uint2(min(q, last))).r); }
    uint2 c = chroma.read(uint2(min(int2(id), last / 2))).rg; device uchar *uv = out + p.width * p.height + int(id.y) * p.width + int(id.x) * 2; uv[0] = uchar(c.x); uv[1] = uchar(c.y);
}
kernel void stage_bgra(constant FrameParams &p [[buffer(0)]], device uchar *out [[buffer(1)]], texture2d<float, access::read> image [[texture(0)]], uint2 id [[thread_position_in_grid]]) {
    int2 at = int2(id) * 2, last = int2(p.source_width, p.source_height) - 1; float3 mean = 0; const float3 weights = float3(0.2126, 0.7152, 0.0722); // BT.709
    for (int i = 0; i < 4; i++) {
        int2 q = at + int2(i & 1, i >> 1); float3 c = image.read(uint2(min(q, last))).rgb; mean += c * 0.25;
        out[q.y * p.width + q.x] = uchar(rint(16 + 219 * dot(c, weights)));
    }
    float y = dot(mean, weights); device uchar *uv = out + p.width * p.height + int(id.y) * p.width + int(id.x) * 2;
    uv[0] = uchar(rint(128 + 224 * (mean.b - y) / 1.8556)); uv[1] = uchar(rint(128 + 224 * (mean.r - y) / 1.5748));
}
