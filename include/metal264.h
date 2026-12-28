/* metal264: H.264, HEVC and VP8 encoders on Metal compute. SPDX-License-Identifier: MIT */
#ifndef METAL264_H
#define METAL264_H
#include <CoreVideo/CVPixelBuffer.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct m264_encoder m264_encoder;

typedef enum {
    M264_H264 = 0,         /* Constrained Baseline */
    M264_HEVC = 1,         /* Main profile, up to level 4.1: 2,228,224 luma samples, enough for 1080p60 */
    M264_VP8 = 2
} m264_codec;

typedef struct {
    m264_codec codec;
    int width, height;     /* luma size, even, up to 4096x2304 */
    int fps;               /* constant frame rate */
    int bitrate_kbps;      /* target; ignored when fixed_qp > 0 */
    int fixed_qp;          /* 0 = rate control, else 18..51 */
    int deblock;           /* 1 = in-loop deblocking filter */
    int high_profile;      /* H.264 only. 1 = announce High profile, for players opened with it; the coding tools stay the same */
    float aq_strength;     /* 0 = same quantizer everywhere; higher favours flat areas */
    float still_strength;  /* 0 = off; higher spends more on places that have not changed for a while */
    int keyframe_interval; /* 0 = only the first frame and on request */
} m264_config;

typedef struct {
    const uint8_t *data;   /* Annex B access unit, or a VP8 frame; valid until the next encode call */
    size_t size;
    int keyframe;
    int qp;
    double gpu_ms;         /* GPU execution time of this frame */
    double cpu_ms;         /* entropy coding and deblocking time */
} m264_packet;

void m264_default_config(m264_config *config);
/* Optional: compiles the kernels of a codec now, so that the first m264_create() does not have to. Up to a second when
   a program runs for the first time, milliseconds later. 0 on success, -1 on failure. Any thread. */
int m264_prepare(m264_codec codec, char *error, size_t error_size);
/* NULL on failure; the reason goes to `error` when given. */
m264_encoder *m264_create(const m264_config *config, char *error, size_t error_size);
void m264_destroy(m264_encoder *encoder);
/* Encode one picture and wait for it. 0 on success, -1 on failure. */
int m264_encode_nv12(m264_encoder *encoder, const uint8_t *y, size_t y_stride, const uint8_t *uv, size_t uv_stride,
                     int force_keyframe, m264_packet *packet); /* BT.709, limited range */
int m264_encode_pixel_buffer(m264_encoder *encoder, CVPixelBufferRef pixels, int force_keyframe, m264_packet *packet);

/* The same in two steps: submit returns at once, receive waits. One picture at a time: receive before the next
   submit. A pixel buffer must not change until its receive returns. It needs an IOSurface, the encoder's size
   and format 32BGRA or 420v, and is read by the GPU without a copy on the CPU. */
int m264_submit_nv12(m264_encoder *encoder, const uint8_t *y, size_t y_stride, const uint8_t *uv, size_t uv_stride, int force_keyframe);
int m264_submit_pixel_buffer(m264_encoder *encoder, CVPixelBufferRef pixels, int force_keyframe);
int m264_receive(m264_encoder *encoder, m264_packet *packet);
void m264_set_bitrate(m264_encoder *encoder, int bitrate_kbps);
/* Copies the reconstructed picture (what a decoder shows) as tight NV12. */
void m264_copy_reconstruction(const m264_encoder *encoder, uint8_t *nv12);

#ifdef __cplusplus
}
#endif
#endif
