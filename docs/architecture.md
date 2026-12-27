# Architecture

| File | What is in it |
|---|---|
| `include/metal264.h` | public C API |
| `src/metal264.mm` | encoder object, GPU command encoding, rate control |
| `src/kernels.metal` | all GPU code |
| `src/cavlc.cpp` | parameter sets, slice header, macroblock syntax, CAVLC |
| `src/deblock.cpp` | in-loop filter, NEON |
| `src/shared.h` | structures used by both the CPU and the GPU |
| `tests/run.sh` | conformance tests |

The shaders are embedded in the library as source and compiled when an encoder is created.

## One P frame

| Step | Where | Clause |
|---|---|---|
| `classify` | GPU, one thread per macroblock | |
| `interpolate` | GPU, one thread per 4 samples | 8.4.2.2.1 |
| `encode_inter` | GPU, indirect dispatch over the work list | 8.4, 8.5 |
| CAVLC | CPU | 7.3, 9.2 |
| Deblocking | CPU | 8.7 |

**Classify.** If the difference of every 4x4 block from the previous picture is below about two quantizer steps, no coefficient can survive quantization. The macroblock is copied and never searched.

**Interpolate.** Four planes: full, half right, half down, half both. Every quarter position is the average of two samples from them, so a search step costs two loads per four pixels instead of up to 36. This made the whole encoder about five times faster with an identical bitstream.

**Encode inter.** Candidates are zero motion and the previous frame's vectors of this macroblock and its four neighbours, then a shrinking diamond, then half and quarter refinement. An 8x8 block with only one or two coefficients of size 1 is dropped.

**The search does not know the real predictor.** The vector predictor depends on neighbours that are encoded at the same moment, so the search uses the previous frame's vector as an estimate. The CPU computes the true one when it writes the stream. The stream stays correct and only a few bits are lost.

## Keyframes

Intra prediction needs the left and top neighbours, so `encode_intra` runs one anti-diagonal per dispatch. That is slower than a P frame, but keyframes are rare.

## Why the deblocking filter is on the CPU

The filter must follow macroblock order. On the GPU that means 254 dependent dispatches for 1080p. It was correct, and it took 6 ms per frame, nearly all of it waiting. The NEON version filters the same shared memory in under 0.2 ms.

## Rate control

One QP per frame, predicted from the bits and QP of earlier frames. A frame larger than 6 average frames (10 for a keyframe) is encoded again at a higher QP, up to four times. The GPU pass is cheap, and a huge frame would stall a viewer on a constant-rate link.

## Known weak spots

- One QP for the whole picture: after a scene cut, a still background can stay soft for a while.
- New content in a P frame is coded as an inter residual, because there is no intra in P frames yet.
- The input picture is copied once on the CPU.
- `m264_encode_nv12` waits for the GPU.
