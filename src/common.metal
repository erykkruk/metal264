// Shared by every codec: pixels, quantizer choice, input staging. SPDX-License-Identifier: MIT
constant float AQ_NEUTRAL = 14.5, AQ_RANGE = 6; constant int MIN_MB_QP = 14, STILL_NOISE = 2, STILL_FRAMES = 30;

typedef device const uchar *Pixels;
inline int4 load4(Pixels p) { return int4(*(device const packed_uchar4 *)p); }
inline void store4(device uchar *p, int4 v) { *(device packed_uchar4 *)p = packed_uchar4(uchar4(clamp(v, 0, 255))); }
inline int sum4(int4 v) { return v.x + v.y + v.z + v.w; }

// Errors show in flat areas and hide in busy ones, so the quantizer follows the log of the variance.
//
// Content that has stood still will probably stand still for a while, and every coming frame is copied from this
// one. x264 finds such places by looking ahead (macroblock tree); without a delay the past has to do.
inline int still_count(FrameParams p, Pixels luma, Pixels before, int count) {
    int4 most = 0; for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x += 4) most = max(most, abs(load4(luma + y * p.width + x) - load4(before + y * p.width + x)));
    return max(max(most.x, most.y), max(most.z, most.w)) <= STILL_NOISE ? min(count + 1, STILL_FRAMES) : 0;
}
inline int adaptive_qp(FrameParams p, Pixels luma, int still) {
    float calm = p.still * log2(1.0f + float(still));
    if (p.aq <= 0) return clamp(p.qp - int(rint(calm)), MIN_MB_QP, 51);
    int sum = 0, squares = 0;
    for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x += 4) { int4 v = load4(luma + y * p.width + x); sum += sum4(v); squares += sum4(v * v); }
    float energy = float(squares) - float(sum) * float(sum) / 256;
    return clamp(p.qp + int(rint(clamp(p.aq * (log2(max(energy, 1.0f)) - AQ_NEUTRAL), -AQ_RANGE, AQ_RANGE) - calm)), MIN_MB_QP, 51);
}

inline void transpose4(thread int4 *m) {
    int4 a = m[0], b = m[1], c = m[2], d = m[3];
    m[0] = int4(a.x,b.x,c.x,d.x); m[1] = int4(a.y,b.y,c.y,d.y); m[2] = int4(a.z,b.z,c.z,d.z); m[3] = int4(a.w,b.w,c.w,d.w);
}

// Field by field: with shader validation on, Metal loses the fields of a structure that is stored as a whole.
inline void put(device Macroblock &to, thread const Macroblock &m) {
    to.mvx = m.mvx; to.mvy = m.mvy; to.type = m.type; to.mode = m.mode; to.chroma_mode = m.chroma_mode; to.cbp = m.cbp; to.nonzero = m.nonzero; to.qp = m.qp; to.still_frames = m.still_frames;
    for (int i = 0; i < 2; i++) { to.unused[i] = 0; to.modes[i] = m.modes[i]; }
    for (int i = 0; i < 4; i++) { to.parts[i][0] = m.parts[i][0]; to.parts[i][1] = m.parts[i][1]; }
}
inline int mv_bits(int2 d) { uint2 u = uint2(abs(d)) * 2 + 1; return 2 * int(64 - clz(u.x) - clz(u.y)) - 2; }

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
