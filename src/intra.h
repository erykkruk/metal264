// SPDX-License-Identifier: MIT
#pragma once
#include "shared.h"
// Reconstructs a keyframe on the CPU. Every block needs its finished neighbours, so a GPU spends this step waiting;
// the part that can run in parallel, choosing 4x4 directions and quantizers, has already been done there.
// `choice`: cost << 4 | mode per 4x4 block. Reads type-independent fields of `mbs` (qp), writes the rest.
void reconstruct_intra(const uint8_t *src, uint8_t *rec, Macroblock *mbs, int16_t *coefs, const uint32_t *choice, int mbw, int mbh, const int *chroma_qp);
