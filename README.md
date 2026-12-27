# metal264

A real-time H.264 encoder that runs on the shader cores of Apple GPUs instead of the fixed-function media engine.

**Status: early prototype.** The bitstream is verified against ffmpeg, but the API may change and it has not been used in production.

## Why

Apple's hardware encoder is excellent, until you need many streams on one machine. On an M5 Max (two encode engines) we measured:

- about 1,100 megapixels per second in total: 17 streams of 1080p30, and the 18th slows all of them down;
- at most 32 open hardware encoder sessions per machine, across all processes.

metal264 has no session limit and leaves the media engine free, so both can run side by side.

## Numbers

M5 Max, 1080p30, 8 seconds of an animated game scene at 4.35 Mb/s. Quality is measured on raw decoded pixels.

| | metal264 | VideoToolbox (Baseline, real time) |
|---|---|---|
| PSNR luma | 44.1 dB | 43.3 dB |
| SSIM luma | 0.9908 | 0.9933 |
| GPU time per frame | 0.5 ms | - |
| CPU time per frame | 0.7 ms | - |
| 20 processes at full speed | 2,052 fps (68 x 1080p30) | 17 x 1080p30 |

One clip and one machine: measure your own content. The throughput figure is with nothing else on the GPU.

## How it works

Unified memory lets each processor do what it is good at, without copying a picture:

1. **GPU: classify.** Macroblocks whose residual would quantize to zero are copied; the rest go to a work list, so still backgrounds are almost free.
2. **GPU: interpolate.** Half-sample planes are computed once per frame. Any quarter-sample position is then the average of two loads.
3. **GPU: search, transform, reconstruct** for the listed macroblocks.
4. **CPU: CAVLC and the deblocking filter.** Both are sequential by design. On the GPU the filter needs 254 dependent passes and took 6 ms; with NEON it takes under 0.2 ms.

A frame that would be too large for a constant-rate link is encoded again at a higher QP, so a scene cut does not stall the viewer.

Output is Constrained Baseline: I and P frames, one reference, 16x16 inter and intra, quarter-sample motion, CAVLC, in-loop deblocking, no reordering.

## Build and use

Needs macOS 13 or later on Apple silicon and the Xcode command line tools.

```bash
make
build/metal264 in.nv12 1920 1080 out.h264 --kbps 4500
make test    # needs ffmpeg
```

The C API is in [`include/metal264.h`](include/metal264.h). Input is NV12, BT.709, limited range.

## Not there yet

- intra macroblocks inside P frames, smaller partitions, 4x4 intra
- adaptive quantization
- IOSurface input without a copy, asynchronous encoding
- a GStreamer element

## Credits

Written from the ITU-T H.264 specification; no code was taken from other encoders. Ideas came from [x264](https://www.videolan.org/developers/x264.html) (precomputed half-sample planes, dropping isolated coefficients) and [cu264](https://github.com/cabra-lat/cu264) (GPU for pixels, CPU for entropy coding).

MIT license. H.264 may be covered by patents in your country; the license does not grant any patent rights.
