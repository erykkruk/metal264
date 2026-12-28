# Changelog

## 0.6.0 - 2026-12-28

- **HEVC** (`M264_HEVC`, `--hevc`): Main profile with 8x8 and 16x16 motion, transforms from 4x4 to 16x16, all intra directions, CABAC, and the loop filter on the GPU.
- **VP8** (`M264_VP8`, `--vp8`): the picture work on the GPU. The CPU half is portable C++ with the same bytes on ARM and x86-64.
- GStreamer elements `metal265enc` and `metalvp8enc` next to `metal264enc`.
- H.264 takes half the GPU time at slightly better quality: 32 threads share a macroblock instead of one thread each.
- `m264_prepare` compiles the kernels early; the GStreamer elements do it on the way to READY. Processes that start together take turns, so none compiles again what macOS already has: of twelve, the slowest now takes 0.3 s instead of 1.3 s.
- The keyframe interval counts from the last keyframe, a requested one included. Before, a muxer that asks for keyframes itself got two in a row.
- Every test source runs through every codec, and VP8 is read back by two decoders.
- **Changed:** `m264_config` starts with the new field `codec`, so recompile your code.

## 0.5.0 - 2026-12-27

- `high_profile`: announce High profile, for players that were opened with it. The GStreamer element does this by itself when downstream asks for `profile=high`.
- Baseline streams now carry the 42e0xx id that WebRTC peers expect.
- **Changed:** `m264_config` has a new field, so recompile your code.

## 0.4.0 - 2026-12-27

- Places that stand still get a lower quantizer (`still_strength`, `--still`).
- Keyframes are reconstructed on the CPU: about 12 ms instead of 40 to 100 ms.
- Regular keyframes may be larger. With one every second, the game clip gained 0.7 dB.
- **Changed:** `m264_config` has a new field, so recompile your code.

## 0.3.0 - 2026-12-27

- Intra 4x4 prediction with nine directions. With a keyframe every second, the game clip gained 2.2 dB.
- Rate control plans for regular keyframes.
- `metal264enc`, a GStreamer element (`make gstreamer`).

## 0.2.0 - 2026-12-27

- `m264_encode_pixel_buffer`: IOSurface input in 32BGRA or 420v, read and converted on the GPU.
- `m264_submit_*` and `m264_receive`: encoding without blocking the calling thread.
- Adaptive quantization (`aq_strength`, `--aq`) and better rounding: SSIM on the game clip went from 0.9908 to 0.9915.
- Encoders in one process share the compiled shaders. Frames without changes skip two GPU passes.
- `make validate` runs every test under Metal's API and shader validation.
- **Changed:** `m264_config` has a new field, so recompile your code. Linking needs CoreVideo and IOSurface.

## 0.1.0 - 2026-12-27

First public version: Constrained Baseline encoder with I and P frames, quarter-sample motion, CAVLC, in-loop deblocking, constant bitrate and constant QP, a C API and a command line tool.
