// Layout shared by the CPU and the GPU. SPDX-License-Identifier: MIT
#pragma once
#ifdef __METAL_VERSION__
typedef short m_i16; typedef uchar m_u8; typedef uint m_u32; typedef int m_i32;
#else
#include <cstdint>
typedef int16_t m_i16; typedef uint8_t m_u8; typedef uint32_t m_u32; typedef int32_t m_i32;
#endif
enum { MB_INTER = 0, MB_INTRA16 = 1, MB_INTRA4 = 2 };
// Per-macroblock coefficient layout, zigzag order inside each block, luma blocks in raster order.
enum { COEF_LUMA = 0, COEF_LUMA_DC = 256, COEF_CHROMA_DC = 272, COEF_CHROMA_AC = 280, COEF_PER_MB = 408 };
// HEVC keeps levels where they are in the block: luma as 16x16, then Cb and Cr as 8x8.
enum { COEF_HEVC_CHROMA = 256 };
struct FrameParams { m_i32 width, height, mbw, mbh, source_width, source_height, qp, qpc, lambda; float aq, still; m_i32 update_map; };
struct Macroblock { m_i16 mvx, mvy; m_u8 type, mode, chroma_mode, cbp; m_u32 nonzero; m_u8 qp, still_frames, unused[2]; m_u32 modes[2]; m_i16 parts[4][2]; }; // modes: 4 bits per luma block in raster order
