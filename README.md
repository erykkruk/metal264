# metal264: H.264 encoder on Apple GPU shader cores (Metal)

[![CI](https://github.com/erykkruk/metal264/actions/workflows/ci.yml/badge.svg)](https://github.com/erykkruk/metal264/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

metal264 is an open source, real-time **H.264 / AVC video encoder written in Metal compute shaders** for Apple silicon Macs. It does not use VideoToolbox or the media engine, so it keeps working after the hardware encoder is full: cloud gaming, pixel streaming, WebRTC servers, multi-camera recording, Mac render farms.

**Status: early prototype.** Every test stream decodes in ffmpeg to exactly the picture the encoder reconstructed, and the shaders pass Metal's memory validation on an M5 Max. It has not run in production, and the API may change.

## When you need it

Use VideoToolbox first. It is excellent and costs no GPU time. metal264 is for the point where it runs out. On an M5 Max (two video encode engines) we measured:

| VideoToolbox H.264, 30 fps streams | Frames that came out |
|---|---|
| 17 x 1080p | 29.9 fps |
| 20 x 1080p | 26.5 fps, for every stream |
| 26 x 1080p | 20.3 fps, for every stream |
| 33rd open session on the machine, any process | fails with error -12903 (`kVTInvalidSessionErr`) |

`PrioritizeEncodingSpeedOverQuality` made no difference. Check your own Mac with [`tools/vtbench.swift`](tools/vtbench.swift).

## Numbers

M5 Max, 1080p, 8 seconds of an animated game scene at about 4.35 Mb/s, quality measured on raw decoded samples:

| | metal264 | VideoToolbox (Baseline, real time) |
|---|---|---|
| PSNR luma | 44.5 dB | 43.3 dB |
| SSIM luma | 0.9924 | 0.9933 |
| GPU time per frame | 0.5 ms | none |
| CPU time per frame | 0.7 ms | not measured |
| Total, nothing else on the GPU | about 2,400 fps with 20 processes | 17 x 1080p30 |

With a keyframe every second, as in fragmented MP4 (PSNR luma / SSIM):

| | metal264 | VideoToolbox Baseline | VideoToolbox High |
|---|---|---|---|
| 1080p, 4 Mb/s | 41.9 dB / 0.9907 | 41.8 dB / 0.9924 | 42.6 dB / 0.9931 |
| 720p, 2.5 Mb/s | 44.5 dB / 0.9936 | not measured | 44.1 dB / 0.9946 |

This is one clip on one machine, with large still areas that suit the encoder. Camera footage will be slower and look worse. Results from other Macs are very welcome: [open a benchmark report](https://github.com/erykkruk/metal264/issues/new?template=benchmark.yml).

## Quick start

macOS 13 or later, Apple silicon, Xcode command line tools. ffmpeg is only needed for the examples and tests.

```bash
git clone https://github.com/erykkruk/metal264 && cd metal264
make
ffmpeg -i input.mp4 -vf scale=1920:1080,fps=30 -pix_fmt nv12 -f rawvideo in.nv12
build/metal264 in.nv12 1920 1080 out.h264 --kbps 4500
ffmpeg -r 30 -i out.h264 -c copy out.mp4
```

| Option | Meaning |
|---|---|
| `--kbps N` | target bitrate, default 4500 |
| `--qp N` | constant quantizer 18 to 51 instead of a bitrate |
| `--fps N` | frame rate, default 30 |
| `--aq X` | adaptive quantization: 0 is off, default 0.3, higher favours flat areas |
| `--keyint N` | keyframe every N frames; default is only the first |
| `--no-deblock` | turn the in-loop filter off |
| `--recon file` | also write the reconstructed picture |

### C API

```c
#include "metal264.h"

m264_config config;
m264_default_config(&config);          // 1080p, 30 fps, 4500 kb/s
char error[256];
m264_encoder *encoder = m264_create(&config, error, sizeof error);

m264_packet packet;                    // Annex B, valid until the next call
if (m264_encode_nv12(encoder, y, y_stride, uv, uv_stride, /*force_keyframe*/ 0, &packet) == 0)
    send(packet.data, packet.size);
m264_destroy(encoder);
```

Two more ways in:

- **`m264_encode_pixel_buffer`** takes a `CVPixelBufferRef` (32BGRA or 420v) from a screen capture, a renderer or a decoder. The GPU reads it in place and converts the colours, so the CPU never touches the picture.
- **`m264_submit_*` and `m264_receive`** split the call, so your thread is free while the GPU works.

Link `build/libmetal264.a` with `-framework Metal -framework Foundation -framework CoreVideo -framework IOSurface -lc++`. Use one encoder from one thread at a time. The full API is in [`include/metal264.h`](include/metal264.h).

## How it works

Unified memory lets each processor do what it is good at, without copying a picture:

1. **GPU:** copy macroblocks that would code to nothing, list the rest.
2. **GPU:** build half-sample planes once per frame.
3. **GPU:** motion search, transform and reconstruction for the listed macroblocks.
4. **CPU:** keyframe reconstruction, CAVLC and the deblocking filter, which are sequential by design.

[docs/architecture.md](docs/architecture.md) explains each step, the measurements behind it, and what did not work.

## What it supports

| | |
|---|---|
| Profile | Constrained Baseline: plays in browsers, on phones and TVs, and over WebRTC |
| Frames | I and P, one reference, no reordering, keyframe on request |
| Prediction | 16x16 inter with quarter-sample motion, 16x16 and 4x4 intra in keyframes |
| Input | NV12 in memory, or an IOSurface in 32BGRA or 420v; BT.709 limited range out; even sizes up to 4096x2304 |
| Rate control | constant bitrate or constant QP, adaptive quantization, a limit on frame size |

Not supported: B frames, CABAC, High profile, 10-bit, HEVC, AV1, Intel Macs.

## FAQ

**Does VideoToolbox not use the GPU already?** No. Apple's hardware encoder is a separate block, the media engine. It has a fixed capacity however idle the GPU is.

**Can I use both at once?** Yes, that is the point. Fill the hardware encoder first and send the overflow here.

**Does it run on iPhone or iPad?** Not tried. Nothing in the shaders is specific to macOS.

**Is there a GStreamer or FFmpeg plugin?** GStreamer: `make gstreamer` builds the `metal264enc` element (NV12 in; `bitrate` can change while playing; requested keyframes work). Point `GST_PLUGIN_PATH` at `build/`. FFmpeg: not yet.

## Roadmap and contributing

Open work is in the [issues](https://github.com/erykkruk/metal264/issues); the ones marked [good first issue](https://github.com/erykkruk/metal264/labels/good%20first%20issue) need no knowledge of the whole encoder. [CONTRIBUTING.md](CONTRIBUTING.md) covers setup, tests and what a pull request needs. Benchmarks and sample clips that look bad help as much as code.

## Credits

Written from the ITU-T H.264 specification; no code was taken from other encoders. Ideas came from [x264](https://www.videolan.org/developers/x264.html) (half-sample planes, dropping isolated coefficients) and [cu264](https://github.com/cabra-lat/cu264) (GPU for pixels, CPU for entropy coding; use that one on NVIDIA).

[MIT license](LICENSE). H.264 may be covered by patents in your country; the license grants no patent rights.
