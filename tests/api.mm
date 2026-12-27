// The public API: every way in gives the same stream, and misuse is refused. SPDX-License-Identifier: MIT
#include "../include/metal264.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static int failures = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL api: line %d: %s\n", __LINE__, #c); failures++; } } while (0)
const int W = 854, H = 482, FRAMES = 12;
typedef std::vector<uint8_t> Bytes;
static void rgb(int x, int y, int n, int *c) { c[0] = (x + n * 5) & 255; c[1] = (y * 2 + n) & 255; c[2] = ((x / 40 + y / 40 + n / 4) & 1) * 200 + 20; }
static Bytes picture(int n) { // the same conversion as stage_bgra, on the CPU
    Bytes p(size_t(W * H * 3 / 2)); auto luma = [](const double *c) { return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]; };
    for (int y = 0; y < H; y += 2) for (int x = 0; x < W; x += 2) {
        double m[3] = {0, 0, 0};
        for (int i = 0; i < 4; i++) { int c[3]; rgb(x + (i & 1), y + (i >> 1), n, c); double d[3]; for (int k = 0; k < 3; k++) { d[k] = c[k] / 255.0; m[k] += d[k] / 4; } p[size_t((y + (i >> 1)) * W + x + (i & 1))] = uint8_t(std::lround(16 + 219 * luma(d))); }
        size_t o = size_t(W * H + y / 2 * W + x); p[o] = uint8_t(std::lround(128 + 224 * (m[2] - luma(m)) / 1.8556)); p[o + 1] = uint8_t(std::lround(128 + 224 * (m[0] - luma(m)) / 1.5748));
    }
    return p;
}
static CVPixelBufferRef surface(int n, OSType format) {
    CVPixelBufferRef b = nullptr; NSDictionary *a = @{(id)kCVPixelBufferIOSurfacePropertiesKey: @{}}; CVPixelBufferCreate(nullptr, W, H, format, (__bridge CFDictionaryRef)a, &b); CVPixelBufferLockBaseAddress(b, 0);
    if (format == kCVPixelFormatType_32BGRA) for (int y = 0; y < H; y++) { uint8_t *r = (uint8_t *)CVPixelBufferGetBaseAddress(b) + size_t(y) * CVPixelBufferGetBytesPerRow(b); for (int x = 0; x < W; x++) { int c[3]; rgb(x, y, n, c); uint8_t v[4] = {uint8_t(c[2]), uint8_t(c[1]), uint8_t(c[0]), 255}; memcpy(r + x * 4, v, 4); } }
    else { Bytes p = picture(n); for (int i = 0; i < 2; i++) for (int y = 0; y < H >> i; y++) memcpy((uint8_t *)CVPixelBufferGetBaseAddressOfPlane(b, size_t(i)) + size_t(y) * CVPixelBufferGetBytesPerRowOfPlane(b, size_t(i)), &p[size_t((i ? W * H : 0) + y * W)], W); }
    CVPixelBufferUnlockBaseAddress(b, 0); return b;
}
static m264_encoder *make() { m264_config c; m264_default_config(&c); c.width = W; c.height = H; c.bitrate_kbps = 2000; char e[256] = ""; m264_encoder *m = m264_create(&c, e, sizeof e); if (!m) { printf("FAIL api: %s\n", e); exit(1); } return m; }
int main() {
    @autoreleasepool {
        m264_encoder *a = make(), *b = make(), *c = make(), *d = make(); m264_packet p, q; double worst = 0;
        for (int n = 0; n < FRAMES; n++) {
            Bytes f = picture(n); CVPixelBufferRef nv12 = surface(n, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange), bgra = surface(n, kCVPixelFormatType_32BGRA); const uint8_t *uv = f.data() + W * H; int key = n == 7;
            CHECK(!m264_encode_nv12(a, f.data(), W, uv, W, key, &p)); CHECK(p.keyframe == (n == 0 || n == 7)); Bytes want(p.data, p.data + p.size);
            CHECK(!m264_submit_pixel_buffer(b, nv12, key)); CHECK(!m264_submit_nv12(c, f.data(), W, uv, W, key)); // two encoders in flight
            CHECK(m264_submit_nv12(c, f.data(), W, uv, W, key) == -1);                                          // one picture at a time
            CHECK(!m264_receive(c, &q)); CHECK(q.size == want.size() && !memcmp(q.data, want.data(), q.size));
            CHECK(!m264_receive(b, &q)); CHECK(q.size == want.size() && !memcmp(q.data, want.data(), q.size));
            CHECK(!m264_encode_pixel_buffer(d, bgra, key, &q)); Bytes r(f.size()), s(f.size()); m264_copy_reconstruction(a, r.data()); m264_copy_reconstruction(d, s.data());
            double e = 0; for (size_t i = 0; i < r.size(); i++) e += std::abs(r[i] - s[i]); worst = std::fmax(worst, e / double(r.size())); CVPixelBufferRelease(nv12); CVPixelBufferRelease(bgra);
        }
        CHECK(worst < 0.5); CHECK(m264_receive(a, &p) == -1); CHECK(m264_encode_pixel_buffer(a, nullptr, 0, &p) == -1);
        CVPixelBufferRef full = nullptr; CVPixelBufferCreate(nullptr, 640, 360, kCVPixelFormatType_32BGRA, (__bridge CFDictionaryRef)@{(id)kCVPixelBufferIOSurfacePropertiesKey: @{}}, &full); CHECK(m264_encode_pixel_buffer(a, full, 0, &p) == -1); CVPixelBufferRelease(full);
        Bytes f = picture(0); CHECK(!m264_submit_nv12(a, f.data(), W, f.data() + W * H, W, 0)); // destroying with a picture in flight is allowed
        for (m264_encoder *m : {a, b, c, d}) m264_destroy(m);
        m264_config bad; m264_default_config(&bad); bad.width = 1921; char err[64] = ""; CHECK(!m264_create(&bad, err, sizeof err) && *err);
        if (!failures) printf("ok   api: NV12, pixel buffers and async agree, BGRA differs by %.3f levels on average\n", worst); return failures ? 1 : 0;
    }
}
