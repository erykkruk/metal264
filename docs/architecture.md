# Architecture

| File | What is in it |
|---|---|
| `include/metal264.h` | public C API |
| `src/metal264.mm` | encoder object, GPU command encoding, rate control |
| `src/common.metal`, `src/search.metal` | GPU code all codecs share: adaptive quantizer, motion search |
| `src/h264.metal`, `src/hevc.metal`, `src/vp8.metal` | the rest of the GPU code of each codec |
| `src/cavlc.cpp`, `src/intra.cpp`, `src/deblock.cpp` | H.264: bitstream, keyframe reconstruction, loop filter |
| `src/hevc.cpp`, `src/cabac.cpp`, `src/hevc_intra.cpp` | HEVC: bitstream, arithmetic coder, keyframe reconstruction |
| `src/vp8.cpp`, `src/vp8_intra.cpp`, `src/vp8_filter.cpp` | VP8: bitstream, keyframe reconstruction, loop filter; portable C++ |
| `src/hevc_common.h`, `src/vp8_common.h` | what the CPU and the GPU both compile for one codec |
| `src/shared.h` | structures used by both the CPU and the GPU |
| `tests/run.sh`, `tests/api.mm`, `tests/portable.cpp`, `tests/gstreamer.py` | conformance, API, portability and GStreamer tests |

The shaders are embedded in the library as source. The first encoder in a process compiles them and the others share the result.

## One P frame of H.264

| Step | Where | Clause |
|---|---|---|
| `stage_nv12`, `stage_bgra` | GPU, only for pixel buffers | |
| `classify` | GPU, one thread per macroblock | |
| `encode_inter` | GPU, 32 threads per macroblock, indirect dispatch over the work list | 8.4, 8.5 |
| CAVLC | CPU | 7.3, 9.2 |
| Deblocking | CPU | 8.7 |

**Classify.** If the difference of every 4x4 block from the previous picture is below about two quantizer steps, no coefficient can survive quantization. The macroblock is copied and never searched. This pass also chooses the quantizer of each macroblock. If nothing changed, the next pass has nothing to do.

**One block, one SIMD group.** The first versions gave every macroblock to one thread. A SIMD group then ran 32 searches of different length and always waited for the longest. Now the 32 threads of a group work on one block, eight pixels each, and add up their results with SIMD sums. Interpolated samples live in threadgroup memory instead of whole planes in device memory. For H.264 this halved the GPU time, for HEVC it was five to six times faster.

**Which coefficients are worth their bits.** Every block, group of blocks and single coefficient is dropped when the error it removes is smaller than the estimated bits times lambda. The estimates are constants at the top of each `.metal` file, found by a search over game clips.

**Encode inter.** Candidates are zero motion and the previous frame's vectors of this macroblock and its four neighbours, then a shrinking diamond of whole samples. The differences around the best one say, through a parabola, where between the samples the minimum should be, and the nine quarter positions around that guess are tried.

**The search does not know the real predictor.** The vector predictor depends on neighbours that are encoded at the same moment, so the search uses the previous frame's vector as an estimate. The CPU computes the true one when it writes the stream. The stream stays correct and only a few bits are lost.

## Keyframes

Intra prediction needs the finished left and top neighbours. On the GPU that meant one dispatch per anti-diagonal of macroblocks: 40 ms for a 1080p keyframe, and 100 ms with other encoders running. So the work is split. The GPU picks a quantizer for every macroblock and one of nine directions for every 4x4 block, all at once, looking at the source instead of the reconstruction. The CPU (`src/intra.cpp`) then reconstructs in order. A keyframe now takes about 12 ms, entropy coding included.

One 4x4 block has its upper right neighbour in the next macroblock. The two directions that read it are not used there.

## HEVC

A coding tree block is 16x16, the smallest the standard allows, so that a block is the same piece of work in every codec. Between keyframes it is one coding unit or four, each with its own vector; the four searches of the quarters run side by side, eight threads each, and only when the whole block fits badly. The residual is tried as one 16x16 transform, as 8x8 and as 4x4 transforms. The CPU finds the merge candidates and predictors in order and writes CABAC.

The loop filter of HEVC works on a grid of 8x8 and its vertical edges do not depend on each other, nor do the horizontal ones. So it is two dispatches on the GPU. It starts when the CPU has settled the quantizer of every block, and nobody waits for it: the next picture is on the same queue.

Keyframes try all three sizes of block and 17 of the 35 directions for each. One thread per block tree took a fixed 5 ms, however small the picture, because the time was that of one thread. A SIMD group per block tree takes about 1.5 ms at 1080p.

## VP8

The kernel is close to that of H.264: 16x16 motion and 4x4 transforms. The interpolation filters are those of RFC 6386. The quantizer cannot change freely from block to block, only between four segments, so the adaptive quantizer is rounded to one of four steps, and the map of segments is sent every 15 frames. The filter depends on the order of blocks and stays on the CPU.

The CPU half uses compiler vectors instead of NEON and nothing from Apple. `tests/portable.cpp` feeds it fixed random pictures and compares a hash; ARM and x86-64 give the same.

## Places that stand still

A picture part that has not changed for a while will probably be copied for a while, so bits spent on it are shared by all those frames. Its quantizer goes down with the logarithm of the time it has stood still. x264 finds such places by looking ahead (macroblock tree); looking back needs no delay. In x264, on our clip, the look-ahead version was worth 2 dB and CABAC, 8x8 transforms and trellis together 0.3 dB, so this came first.

Regular keyframes get their own bit budget: the frames between them each save a share, so quality does not drop after every keyframe.

## Why the deblocking filter is on the CPU

The filter must follow macroblock order. On the GPU that means 254 dependent dispatches for 1080p. It was correct, and it took 6 ms per frame, nearly all of it waiting. The NEON version filters the same shared memory in under 0.2 ms.

## Rate control

One base QP per frame, predicted from the bits and QP of earlier frames. Each macroblock moves away from it with the logarithm of its variance, because errors show in flat areas and hide in busy ones. A macroblock without a residual cannot carry a QP: the decoder keeps the previous one, so the CPU writes that value back before the deblocking filter uses it. A frame larger than 6 average frames (10 for a keyframe) is encoded again at a higher QP, up to four times. The GPU pass is cheap, and a huge frame would stall a viewer on a constant-rate link.

## Known weak spots

- After a scene cut, a still background can stay soft for a while.
- Still areas are found one frame at a time. Nothing remembers that a region has been still for long.
- New content in a P frame is coded as an inter residual, because there is no intra in P frames yet.
- One picture in flight per encoder.

## A trap in shader validation

With `MTL_SHADER_VALIDATION=1`, macOS 27.2 loses fields of a structure that a kernel stores as a whole (`blocks[i] = block;` left the quantizer at 0, even when it was a constant). Stored field by field it is right, which is what `put()` in `src/common.metal` is for. The normal output was never affected.

## Tried and rejected

On the game clip, at 4.35 Mb/s:

| Change | Result |
|---|---|
| Deblocking of H.264 on the GPU | 6 ms per frame instead of 0.2 ms on the CPU |
| Interpolated planes for the whole picture | twice the GPU time of interpolating per block in threadgroup memory |
| Search every changed macroblock | PSNR 0.5 dB lower |
| Search only clearly changed macroblocks | PSNR 0.3 dB lower, 5% less GPU time |
| Keep isolated small coefficients | SSIM +0.0003, PSNR 0.2 dB lower |
| Adaptive quantization at 0.8 instead of 0.3 | SSIM 0.001 lower, PSNR 1.3 dB lower |
