# Changelog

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
