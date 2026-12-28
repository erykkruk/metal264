// VP8 bitstream writer, written from RFC 6386. SPDX-License-Identifier: MIT
#pragma once
#include "shared.h"
#include <vector>
// How a macroblock of a keyframe is predicted; written by intra reconstruction, read by the entropy coder. `luma` 0-3 is
// one direction for all, 4 is one for every block. Macroblock.type is MB_INTRA4 for the latter.
struct Vp8Intra { uint8_t luma, chroma, modes[16]; };
class Vp8 {
public:
    struct Stream { int width, height, mbw, mbh; bool filter; };
    explicit Vp8(const Stream &s);
    // One frame. `intra` is null for a P frame. The probabilities it leaves behind count only after commit().
    const std::vector<uint8_t> &frame(const Macroblock *mbs, const Vp8Intra *intra, const int16_t *coefs, int qp, bool update_map);
    void commit() { kept = now; }
    static int filter_level(int segment_qp, const Macroblock &m); // of one macroblock, after every adjustment in the frame header
private:
    struct Bool { std::vector<uint8_t> out; uint64_t low = 0; uint32_t range = 255; int waiting = 0; void put(int v, int prob); void bits(uint32_t v, int n); void finish(); void flush(); };
    struct Probabilities { uint8_t coeff[96][11], mv[2][19]; };
    struct Vector { int x, y; bool operator==(const Vector &o) const { return x == o.x && y == o.y; } };
    void tokens(const Macroblock *mbs, const int16_t *coefs); void block(const int16_t *c, int plane, int first, bool coded, uint8_t &above, uint8_t &left, std::vector<uint32_t> &out); void write_tokens(const std::vector<uint32_t> &in, Bool &w);
    void survey(const Macroblock *mbs, int x, int y, Vector out[3], int counts[4]) const; void component(Bool *w, int v, int which); void header(bool key, int qp, bool update_map, const Macroblock *mbs);
    Stream s; Probabilities kept, now; Bool head; std::vector<Bool> parts; std::vector<std::vector<uint32_t>> found; std::vector<uint8_t> out, above; uint32_t seen[96][11][2], mv_seen[2][19][2];
};
void reconstruct_vp8_intra(const uint8_t *src, uint8_t *rec, Macroblock *mbs, Vp8Intra *intra, int16_t *coefs, const uint32_t *choice, int mbw, int mbh);
void filter_vp8(uint8_t *rec, const Macroblock *mbs, int frame_qp, int mbw, int mbh, bool key);
