// SPDX-License-Identifier: MIT
#pragma once
#include "hevc.h"
// Reconstructs a keyframe: block sizes, prediction, transform and reconstruction in coding order. `choice` comes from choose_intra.
void reconstruct_hevc_intra(const uint8_t *src, uint8_t *rec, Macroblock *mbs, HevcIntra *intra, int16_t *coefs, const uint32_t *choice, int mbw, int mbh);
