# Architecture

| File | What is in it |
|---|---|
| `include/metal264.h` | public C API |
| `src/metal264.mm` | encoder object, GPU command encoding, rate control |
| `src/kernels.metal` | all GPU code |
| `src/cavlc.cpp` | parameter sets, slice header, macroblock syntax, CAVLC |
| `src/intra.cpp` | keyframe reconstruction |
| `src/deblock.cpp` | in-loop filter, NEON |
| `src/shared.h` | structures used by both the CPU and the GPU |
| `tests/run.sh`, `tests/api.mm` | conformance and API tests |

The shaders are embedded in the library as source. The first encoder in a process compiles them and the others share the result.

## One P frame

| Step | Where | Clause |
|---|---|---|
| `stage_nv12`, `stage_bgra` | GPU, only for pixel buffers | |
| `classify` | GPU, one thread per macroblock | |
| `interpolate` | GPU, one thread per 4 samples | 8.4.2.2.1 |
| `encode_inter` | GPU, indirect dispatch over the work list | 8.4, 8.5 |
| CAVLC | CPU | 7.3, 9.2 |
| Deblocking | CPU | 8.7 |

**Classify.** If the difference of every 4x4 block from the previous picture is below about two quantizer steps, no coefficient can survive quantization. The macroblock is copied and never searched. This pass also chooses the quantizer of each macroblock. If nothing changed, the next two passes are skipped.

**Interpolate.** Four planes: full, half right, half down, half both. Every quarter position is the average of two samples from them, so a search step costs two loads per four pixels instead of up to 36. This made the whole encoder about five times faster with an identical bitstream.

**Encode inter.** Candidates are zero motion and the previous frame's vectors of this macroblock and its four neighbours, then a shrinking diamond, then half and quarter refinement. An 8x8 block with only one or two coefficients of size 1 is dropped.

**The search does not know the real predictor.** The vector predictor depends on neighbours that are encoded at the same moment, so the search uses the previous frame's vector as an estimate. The CPU computes the true one when it writes the stream. The stream stays correct and only a few bits are lost.

## Keyframes

Intra prediction needs the finished left and top neighbours. On the GPU that meant one dispatch per anti-diagonal of macroblocks: 40 ms for a 1080p keyframe, and 100 ms with other encoders running. So the work is split. The GPU picks a quantizer for every macroblock and one of nine directions for every 4x4 block, all at once, looking at the source instead of the reconstruction. The CPU (`src/intra.cpp`) then reconstructs in order. A keyframe now takes about 12 ms, entropy coding included.

One 4x4 block has its upper right neighbour in the next macroblock. The two directions that read it are not used there.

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

## Tried and rejected

On the game clip, at 4.35 Mb/s:

| Change | Result |
|---|---|
| Deblocking on the GPU | 6 ms per frame instead of 0.2 ms on the CPU |
| Search every changed macroblock | PSNR 0.5 dB lower |
| Search only clearly changed macroblocks | PSNR 0.3 dB lower, 5% less GPU time |
| Keep isolated small coefficients | SSIM +0.0003, PSNR 0.2 dB lower |
| Adaptive quantization at 0.8 instead of 0.3 | SSIM 0.001 lower, PSNR 1.3 dB lower |
