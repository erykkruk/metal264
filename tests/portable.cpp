// The parts of VP8 that run on the CPU use nothing from Apple, so that a port to another GPU can keep them. This feeds
// them pictures and levels from a fixed random sequence and prints a hash; every architecture must print the same one.
// c++ -std=c++17 -O2 -ffp-contract=off tests/portable.cpp src/vp8.cpp src/vp8_intra.cpp src/vp8_filter.cpp
// SPDX-License-Identifier: MIT
#include "../src/vp8.h"
#include "../src/vp8_common.h"
#include <cstdio>
#include <cstring>
#include <vector>
static uint32_t state = 12345;
static int roll(int n) { state = state * 1664525u + 1013904223u; return int((state >> 8) % uint32_t(n)); }
static uint64_t hash(uint64_t h, const void *data, size_t size) { const uint8_t *p = static_cast<const uint8_t *>(data); for (size_t i = 0; i < size; i++) h = (h ^ p[i]) * 1099511628211ull; return h; }
int main() {
    const int MBW = 24, MBH = 44, W = MBW * 16, H = MBH * 16, N = MBW * MBH; Vp8 coder({W - 6, H - 10, MBW, MBH, true}); std::vector<uint8_t> source(size_t(W * H * 3 / 2)), picture(source.size() + 16); std::vector<Macroblock> mbs(static_cast<size_t>(N)); std::vector<Vp8Intra> intra(static_cast<size_t>(N)); std::vector<int16_t> coefs(size_t(N * COEF_PER_MB)); std::vector<uint32_t> choice(size_t(N * VP8_CHOICES));
    for (int y = 0; y < H * 3 / 2; y++) for (int x = 0; x < W; x++) source[size_t(y * W + x)] = uint8_t(((x * 3 + y * 5) >> 2) + roll(1 + (x * y >> 9) % 40));
    uint64_t h = 14695981039346656037ull;
    for (int f = 0; f < 6; f++) {
        bool key = f == 0; int qp = 24 + f * 4;
        for (int i = 0; i < N; i++) {
            Macroblock &m = mbs[size_t(i)]; m = {}; m.mode = uint8_t(roll(4)); m.qp = uint8_t(qp + (m.mode - VP8_SEGMENT_ZERO) * VP8_SEGMENT_STEP); if (key) { for (int c = 0; c < VP8_CHOICES; c++) choice[size_t(i * VP8_CHOICES + c)] = uint32_t(roll(400) * (c == 16 ? 14 : 1)) << 4 | uint32_t(roll(c == 16 ? 4 : 10)); continue; }
            if (roll(3)) { m.mvx = int16_t(roll(3) ? roll(9) - 4 : roll(900) - 450); m.mvy = int16_t(roll(9) - 4); } if (roll(3)) { m.nonzero = uint32_t(roll(65536)) & uint32_t(roll(65536)); m.modes[0] = uint32_t(roll(512)) & uint32_t(roll(512)); }
            for (int k = 0; k < COEF_PER_MB; k++) coefs[size_t(i * COEF_PER_MB + k)] = int16_t(roll(3) ? 0 : roll(12) ? roll(5) - 2 : roll(4095) - 2047);
        }
        if (key) reconstruct_vp8_intra(source.data(), picture.data(), mbs.data(), intra.data(), coefs.data(), choice.data(), MBW, MBH);
        const std::vector<uint8_t> &out = coder.frame(mbs.data(), key ? intra.data() : nullptr, coefs.data(), qp, key || f == 3); coder.commit(); filter_vp8(picture.data(), mbs.data(), qp, MBW, MBH, key); h = hash(hash(h, out.data(), out.size()), picture.data(), source.size());
    }
    printf("%016llx\n", static_cast<unsigned long long>(h));
}
