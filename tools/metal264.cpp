// metal264 <in.nv12> <width> <height> <out.h264> [--kbps N] [--qp N] [--fps N] [--aq X] [--still X] [--hevc | --vp8] [--no-deblock] [--high] [--keyint N] [--recon out.nv12]
// SPDX-License-Identifier: MIT
#include "../include/metal264.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: metal264 in.nv12 width height out.h264 [--kbps N] [--qp N] [--fps N] [--aq X] [--still X] [--hevc | --vp8] [--no-deblock] [--high] [--keyint N] [--recon file]\n"); return 2; }
    m264_config c; m264_default_config(&c); c.width = atoi(argv[2]); c.height = atoi(argv[3]); const char *recon = nullptr;
    for (int i = 5; i < argc; i++) {
        auto is = [&](const char *n) { return !strcmp(argv[i], n); };
        if (is("--hevc")) c.codec = M264_HEVC; else if (is("--vp8")) c.codec = M264_VP8; else if (is("--no-deblock")) c.deblock = 0; else if (is("--high")) c.high_profile = 1;
        else if (i + 1 >= argc) { fprintf(stderr, "bad option %s\n", argv[i]); return 2; }
        else if (is("--kbps")) c.bitrate_kbps = atoi(argv[++i]); else if (is("--qp")) c.fixed_qp = atoi(argv[++i]); else if (is("--still")) c.still_strength = float(atof(argv[++i])); else if (is("--aq")) c.aq_strength = float(atof(argv[++i])); else if (is("--fps")) c.fps = atoi(argv[++i]);
        else if (is("--keyint")) c.keyframe_interval = atoi(argv[++i]); else if (is("--recon")) recon = argv[++i]; else { fprintf(stderr, "bad option %s\n", argv[i]); return 2; }
    }
    char err[1024] = ""; m264_encoder *e = m264_create(&c, err, sizeof err); if (!e) { fprintf(stderr, "%s\n", err); return 1; }
    FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[4], "wb"), *rec = recon ? fopen(recon, "wb") : nullptr; if (!in || !out) { perror("open"); return 1; }
    size_t y = size_t(c.width) * size_t(c.height); std::vector<uint8_t> f(y * 3 / 2), r(y * 3 / 2); std::vector<double> g; double cpu = 0, bytes = 0, qp = 0, biggest = 0; int n = 0;
    while (fread(f.data(), 1, f.size(), in) == f.size()) {
        m264_packet p; if (m264_encode_nv12(e, f.data(), size_t(c.width), f.data() + y, size_t(c.width), 0, &p)) return 1;
        if (c.codec == M264_VP8) { // an IVF file: a header for the stream and one for every frame
            auto put = [&](uint64_t v, int bytes) { for (int i = 0; i < bytes; i++) fputc(int(v >> i * 8 & 255), out); }; if (!n) { fwrite("DKIF\0\0\x20\0VP80", 1, 12, out); put(uint64_t(c.width), 2); put(uint64_t(c.height), 2); put(uint64_t(c.fps), 4); put(1, 4); put(0, 8); } put(p.size, 4); put(uint64_t(n), 8); }
        fwrite(p.data, 1, p.size, out); if (rec) { m264_copy_reconstruction(e, r.data()); fwrite(r.data(), 1, r.size(), rec); }
        if (p.keyframe) printf("keyframe %d: %zu bytes, qp %d, gpu %.2f ms, cpu %.2f ms\n", n, p.size, p.qp, p.gpu_ms, p.cpu_ms);
        else { g.push_back(p.gpu_ms); cpu += p.cpu_ms; biggest = std::max(biggest, double(p.size)); } bytes += double(p.size); qp += p.qp; n++;
    }
    fclose(out); if (rec) fclose(rec); if (g.empty()) return 0; double s = 0; for (double v : g) s += v; size_t k = g.size(); std::sort(g.begin(), g.end());
    printf("%d frames, %.0f kb/s, qp %.1f, P frames: gpu %.2f ms (p95 %.2f), cpu %.2f ms, biggest %.0f KB\n", n, bytes * 8 / n * c.fps / 1000, qp / n, s / double(k), g[k * 95 / 100], cpu / double(k), biggest / 1000);
    m264_destroy(e);
}
