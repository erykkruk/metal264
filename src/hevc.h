// HEVC bitstream writer, written from ITU-T H.265 clauses 7.3 and 9.3. SPDX-License-Identifier: MIT
#pragma once
#include "cabac.h"
#include "shared.h"
#include <vector>
// How a CTB of a keyframe is split and predicted; written by intra reconstruction, read by the entropy coder.
struct HevcIntra { uint8_t split, quarters, chroma, unused; uint8_t modes[16]; }; // quarters: bit per 8x8 block predicted as four 4x4; modes: one per 4x4 block in raster order
class Hevc {
public:
    struct Stream { int width, height, fps, mbw, mbh; bool deblock; };
    explicit Hevc(const Stream &s);
    // One access unit in Annex B form. Fills modes[1] of every macroblock with the QPs a decoder will use. `intra` is null for a P frame.
    const std::vector<uint8_t> &frame(Macroblock *mbs, const HevcIntra *intra, const int16_t *coefs, int poc, int qp);
    static bool fits(int width, int height); // levels above 4.1 do not allow a 16x16 CTB
private:
    enum { CTX_SPLIT = 0, CTX_SKIP = 3, CTX_MERGE = 6, CTX_MERGE_INDEX, CTX_PART, CTX_PRED_MODE = CTX_PART + 2, CTX_INTRA_LUMA, CTX_INTRA_CHROMA, CTX_MVD, CTX_QP_DELTA = CTX_MVD + 2, CTX_ROOT_CBF = CTX_QP_DELTA + 2,
        CTX_TRANSFORM_SPLIT, CTX_CBF_LUMA = CTX_TRANSFORM_SPLIT + 3, CTX_CBF_CHROMA = CTX_CBF_LUMA + 2, CTX_LAST_X = CTX_CBF_CHROMA + 4, CTX_LAST_Y = CTX_LAST_X + 18, CTX_GROUP = CTX_LAST_Y + 18, CTX_SIG = CTX_GROUP + 4,
        CTX_ABOVE_ONE = CTX_SIG + 42, CTX_ABOVE_TWO = CTX_ABOVE_ONE + 24, CTX_MVP = CTX_ABOVE_TWO + 6, CTX_COUNT };
    void parameter_sets(); void profile_tier_level(struct BitWriter &w); void reset_contexts(bool intra, int qp);
    void inter_ctb(Macroblock *mbs, int x, int y, const int16_t *coefs); void inter_cu(Macroblock &m, int x, int y, int bx, int by, int size, const int16_t *coefs); void transform_8(const Macroblock &m, int q, bool coded_u, bool coded_v, int depth, const int16_t *coefs); void intra_ctb(Macroblock *mbs, const HevcIntra *intra, int x, int y, const int16_t *coefs);
    void intra_cu(Macroblock &m, const HevcIntra &c, int x, int y, int qx, int qy, int size, const int16_t *coefs); void qp_delta(); int luma_mode_at(int bx, int by) const;
    void residual(const int16_t *level, int stride, int log2n, bool luma, int scan); void mvd(int x, int y); void terminate_ctb(bool last);
    struct Vector { int x, y; bool there; bool same(const Vector &o) const { return there && o.there && x == o.x && y == o.y; } };
    Stream s; cabac::Coder w; std::vector<Vector> vectors; uint8_t ctx[CTX_COUNT]; std::vector<uint8_t> out, skipped, modes, depths; int qp_before = 0, qp_now = 0; bool qp_sent = false;
};
