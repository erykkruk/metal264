// The arithmetic coder of H.264 and H.265, encoder side (H.265 clause 9.3.4). SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
namespace cabac {
extern const uint8_t RANGE_LPS[64][4], NEXT_LPS[64];
// The bits not written yet are the top of `low`, above the 9 bits the range works on. A carry can still reach the
// bytes already written; it ripples back through any 0xff.
class Coder {
public:
    std::vector<uint8_t> out;
    void start() { out.clear(); low = 0; range = 510; waiting = 0; }
    // A context is its state in bits 1-6 and the more probable symbol in bit 0.
    inline void bin(uint8_t &ctx, int v) {
        uint32_t state = ctx >> 1, lps = RANGE_LPS[state][range >> 6 & 3]; range -= lps;
        if (v == (ctx & 1)) { if (state < 62) ctx = uint8_t(ctx + 2); if (range >= 256) return; range <<= 1; low <<= 1; waiting++; }
        else { low += range; int shift = __builtin_clz(lps) - 23; range = lps << shift; low <<= shift; waiting += shift; if (!state) ctx ^= 1; ctx = uint8_t(NEXT_LPS[state] << 1 | (ctx & 1)); }
        if (waiting >= 32) flush_bytes();
    }
    inline void bypass(uint32_t v, int count) { // most significant first, up to 16 at once
        low = (low << count) + uint64_t(range) * v; waiting += count; if (waiting >= 32) flush_bytes();
    }
    void terminate(int v) {
        range -= 2; if (v) { low += range; low <<= 7; range = 256; waiting += 7; } else if (range < 256) { range <<= 1; low <<= 1; waiting++; }
        if (waiting >= 32) flush_bytes();
    }
    // After terminate(1). The last bit written is the stop bit of the slice; the rest of the byte is zero.
    void finish() {
        flush_bytes(); uint64_t v = low >> 7 | 1; int bits = waiting + 2, pad = (8 - bits % 8) % 8; v <<= pad; bits += pad;
        if (v >> bits) carry(); for (; bits > 0; bits -= 8) out.push_back(uint8_t(v >> (bits - 8)));
    }
private:
    uint64_t low = 0; uint32_t range = 510; int waiting = 0;
    void carry() { for (size_t i = out.size(); i-- > 0;) if (++out[i]) break; }
    void flush_bytes() {
        while (waiting >= 8) { waiting -= 8; uint64_t v = low >> (waiting + 9); if (v > 255) carry(); out.push_back(uint8_t(v)); low &= (uint64_t(1) << (waiting + 9)) - 1; }
    }
};
}
