// NAL units in Annex B form, the same for H.264 and H.265. SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <vector>
struct BitWriter {
    std::vector<uint8_t> b; uint64_t acc = 0; int n = 0;
    void put(uint32_t v, int len) { acc = acc << len | (len == 32 ? v : v & ((1u << len) - 1)); n += len; while (n >= 8) { n -= 8; b.push_back(uint8_t(acc >> n)); } }
    void ue(uint32_t v) { v++; int len = 32 - __builtin_clz(v); put(0, len - 1); put(v, len); }
    void se(int v) { ue(v > 0 ? uint32_t(v) * 2 - 1 : uint32_t(-v) * 2); }
    void end() { put(1, 1); if (n) put(0, 8 - n); } // rbsp_trailing_bits
};
// A start code, the header, and the payload with 03 inserted wherever it would look like a start code.
inline void append_nal(std::vector<uint8_t> &out, const uint8_t *header, size_t header_size, const std::vector<uint8_t> &payload) {
    out.insert(out.end(), {0, 0, 0, 1}); out.insert(out.end(), header, header + header_size); int zeros = 0;
    for (uint8_t v : payload) { if (zeros >= 2 && v <= 3) { out.push_back(3); zeros = 0; } out.push_back(v); zeros = v ? 0 : zeros + 1; }
}
