# metal264: H.264, HEVC and VP8 encoders on Apple GPU shader cores (Metal)

[![CI](https://github.com/erykkruk/metal264/actions/workflows/ci.yml/badge.svg)](https://github.com/erykkruk/metal264/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

metal264 is an open source, real-time **video encoder for H.264 / AVC, HEVC / H.265 and VP8, written in Metal compute shaders** for Apple silicon Macs. It does not use VideoToolbox or the media engine, so it keeps working after the hardware encoder is full, and it makes VP8, which the hardware cannot: cloud gaming, pixel streaming, WebRTC servers, multi-camera recording, Mac render farms.

**Status: early prototype.** Every test stream decodes in ffmpeg (VP8 also in libvpx) to exactly the picture the encoder reconstructed, and the shaders pass Metal's memory validation on an M5 Max. It has not run in production, and the API may change.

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

M5 Max, macOS 27.2, three clips of 8 seconds from animated games, quality measured on raw decoded samples (PSNR luma / SSIM). 1080p with a keyframe every second, as in fragmented MP4; VideoToolbox in real-time mode, High profile for H.264:

| | metal264 | VideoToolbox |
|---|---|---|
| H.264, 4 Mb/s, clip 1 | 41.9 dB / 0.9908 | **42.6 dB / 0.9931** |
| H.264, clip 2 | **47.8 dB / 0.9958** | 43.9 dB / 0.9935 |
| H.264, clip 3 | **47.5 dB / 0.9925** | 45.0 dB / 0.9875 |
| HEVC, 2.7 Mb/s, clip 1 | 41.1 dB / 0.9892 | **41.5 dB / 0.9906** |
| HEVC, clip 2 | **46.2 dB / 0.9941** | 42.8 dB / 0.9908 |
| HEVC, clip 3 | **46.9 dB / 0.9912** | 44.6 dB / 0.9866 |

On clips 2 and 3 VideoToolbox used 8% less than the bitrate it was given, which explains a part of the difference, not all of it.

VP8 at 720p and 1.5 Mb/s with one keyframe, against libvpx in its real-time mode. On clips 2 and 3 metal264 reached its best quantizer and stopped below the target:

| | metal264 | libvpx |
|---|---|---|
| Clip 1 | 43.3 dB at 1,515 kb/s | 42.1 dB at 1,489 kb/s |
| Clip 2 | 47.3 dB at 868 kb/s | 46.6 dB at 1,449 kb/s |
| Clip 3 | 47.1 dB at 1,109 kb/s | 46.5 dB at 1,456 kb/s |
| CPU time per frame | 0.4 to 0.6 ms | 3.4 to 4.5 ms |

Speed at 1080p, 24 processes at once with a keyframe every second and nothing else on the machine:

| | Frames per second, all together | CPU time per frame, reading the file included |
|---|---|---|
| H.264 | 5,400 | 1.7 ms |
| HEVC | 2,200 | 2.3 ms |
| VP8 | 3,800 | 3.0 ms |

These clips have large still areas, which suit the encoder. Camera footage will be slower and look worse. Results from other Macs are very welcome: [open a benchmark report](https://github.com/erykkruk/metal264/issues/new?template=benchmark.yml).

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
| `--hevc`, `--vp8` | another codec than H.264; VP8 is written as an IVF file |
| `--kbps N` | target bitrate, default 4500 |
| `--qp N` | constant quantizer 18 to 51 instead of a bitrate |
| `--fps N` | frame rate, default 30 |
| `--aq X` | adaptive quantization: 0 is off, default 0.3, higher favours flat areas |
| `--keyint N` | keyframe N frames after the last one; default is only the first |
| `--no-deblock` | turn the in-loop filter off |
| `--recon file` | also write the reconstructed picture |

### C API

```c
#include "metal264.h"

m264_config config;
m264_default_config(&config);          // H.264, 1080p, 30 fps, 4500 kb/s
config.codec = M264_HEVC;              // or M264_VP8
char error[256];
m264_encoder *encoder = m264_create(&config, error, sizeof error);

m264_packet packet;                    // Annex B (one frame for VP8), valid until the next call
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
2. **GPU:** motion search, transform, choice of coefficients and reconstruction for the listed blocks, 32 threads to a block.
3. **CPU:** keyframe reconstruction and entropy coding, which are sequential by design, and the loop filter of H.264 and VP8, which has to go block by block.
4. **GPU:** the loop filter of HEVC, which does not.

[docs/architecture.md](docs/architecture.md) explains each step, the measurements behind it, and what did not work.

## What it supports

| | H.264 | HEVC | VP8 |
|---|---|---|---|
| Profile | Constrained Baseline, or announced as High | Main | version 0 |
| Motion | 16x16, quarter sample | 16x16 and 8x8, quarter sample | 16x16, quarter sample |
| Keyframes | intra 16x16 and 4x4 | intra 16x16, 8x8 and 4x4, all 35 directions | intra 16x16 and 4x4 |
| Transforms | 4x4 | 16x16, 8x8, 4x4 | 4x4 |
| Entropy coding | CAVLC | CABAC | boolean coder |
| Largest picture | 4096x2304 | 2,228,224 samples, such as 2048x1088 | 4096x2304 |

For all: I and P frames, one reference, no reordering, keyframe on request; NV12 in memory or an IOSurface in 32BGRA or 420v, BT.709 limited range out, even sizes; constant bitrate or constant QP, adaptive quantization, a limit on frame size.

Not supported: B frames, CABAC in H.264, 10-bit, VP9, AV1, Intel Macs.

## FAQ

**Does VideoToolbox not use the GPU already?** No. Apple's hardware encoder is a separate block, the media engine. It has a fixed capacity however idle the GPU is.

**Can I use both at once?** Yes, that is the point. Fill the hardware encoder first and send the overflow here.

**Why VP8 in this decade?** Every WebRTC peer has to support it, some devices play it better than H.264, and no Apple hardware encodes it. The usual answer is libvpx on the CPU, at six to ten times the CPU time.

**Does it work without a Mac?** The kernels do not. The CPU half of VP8 (`src/vp8*.cpp`) uses nothing from Apple and gives the same bytes on x86-64, so a port to another GPU can keep it. [cudavp8](https://github.com/erykkruk/cudavp8) is doing that for NVIDIA.

**Does it run on iPhone or iPad?** Not tried. Nothing in the shaders is specific to macOS.

**Is there a GStreamer or FFmpeg plugin?** GStreamer: `make gstreamer` builds the elements `metal264enc`, `metal265enc` and `metalvp8enc` (NV12 in; `bitrate` can change while playing; requested keyframes work). Point `GST_PLUGIN_PATH` at `build/`. FFmpeg: not yet.

## Roadmap and contributing

Open work is in the [issues](https://github.com/erykkruk/metal264/issues); the ones marked [good first issue](https://github.com/erykkruk/metal264/labels/good%20first%20issue) need no knowledge of the whole encoder. [CONTRIBUTING.md](CONTRIBUTING.md) covers setup, tests and what a pull request needs. Benchmarks and sample clips that look bad help as much as code.

## Credits

Written from the specifications ITU-T H.264 and H.265 and RFC 6386; no code was taken from other encoders. The probability tables of VP8 are those of RFC 6386. Ideas came from [x264](https://www.videolan.org/developers/x264.html) (half-sample planes, dropping isolated coefficients) and [cu264](https://github.com/cabra-lat/cu264) (GPU for pixels, CPU for entropy coding; use that one on NVIDIA).

[MIT license](LICENSE). H.264 and HEVC may be covered by patents in your country; the license grants no patent rights.
