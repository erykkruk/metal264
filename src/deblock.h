// SPDX-License-Identifier: MIT
#pragma once
#include "shared.h"
// In-loop filter on the CPU. Its macroblock order is sequential, so a GPU spends the frame waiting on
// barriers; unified memory lets the CPU filter the GPU's picture in place.
void deblock_picture(uint8_t *nv12, const Macroblock *mbs, int mbw, int mbh, const int *chroma_qp);
