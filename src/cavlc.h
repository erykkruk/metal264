// Bitstream writer and CAVLC entropy coder, written from ITU-T H.264 clauses 7.3 and 9.2. SPDX-License-Identifier: MIT
#pragma once
#include "shared.h"
#include <vector>
class Cavlc {
public:
    struct Stream { int width, height, fps, mbw, mbh; bool high; };
    explicit Cavlc(const Stream &s);
    // One access unit in Annex B form. Sets every macroblock's qp to the one a decoder will use.
    const std::vector<uint8_t> &frame(Macroblock *mbs, const int16_t *coefs, bool idr, int frame_num, int idr_id, int qp, bool deblock);
private:
    struct Bits { std::vector<uint8_t> b; uint64_t acc = 0; int n = 0; void put(uint32_t v, int len); void ue(uint32_t v); void se(int v); void end(); };
    void nal(int header, Bits &bits);
    void parameter_sets();
    void block(const int16_t *c, int max, int nc, int *total);
    Stream s; Bits w; std::vector<uint8_t> out, luma_n, chroma_n; std::vector<int16_t> mvs;
};
