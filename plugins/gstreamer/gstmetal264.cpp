// GStreamer elements metal264enc, metal265enc and metalvp8enc: NV12 in system memory to H.264, HEVC and VP8.
// SPDX-License-Identifier: MIT
#include "../../include/metal264.h"
#include <gst/gst.h>
#include <gst/video/video.h>

struct Metal264Enc { GstVideoEncoder parent; m264_encoder *encoder; GstVideoCodecState *input; guint bitrate, keyframe_interval; gfloat aq; gint new_bitrate; };
struct Metal264EncClass { GstVideoEncoderClass parent; m264_codec codec; };
struct Kind { m264_codec codec; const char *name, *type, *title, *caps; };
static const Kind KINDS[] = {
    {M264_H264, "metal264enc", "Metal264Enc", "metal264 H.264 encoder", "video/x-h264, stream-format=byte-stream, alignment=au, profile={constrained-baseline, high}"},
    {M264_HEVC, "metal265enc", "Metal265Enc", "metal264 HEVC encoder", "video/x-h265, stream-format=byte-stream, alignment=au, profile=main"},
    {M264_VP8, "metalvp8enc", "MetalVp8Enc", "metal264 VP8 encoder", "video/x-vp8, profile=(string)0"}};
GST_DEBUG_CATEGORY_STATIC(metal264enc_debug);
#define GST_CAT_DEFAULT metal264enc_debug
static GstVideoEncoderClass *parent_class;
#define SELF(o) (reinterpret_cast<Metal264Enc *>(o))
#define CODEC(o) (reinterpret_cast<Metal264EncClass *>(G_OBJECT_GET_CLASS(o))->codec)

enum { PROP_0, PROP_BITRATE, PROP_KEYFRAME_INTERVAL, PROP_AQ };
static const guint DEFAULT_BITRATE_KBPS = 4500, MIN_BITRATE_KBPS = 50, MAX_BITRATE_KBPS = 200000;
static const gfloat DEFAULT_AQ = 0.3f;
static GstStaticPadTemplate sink_template = GST_STATIC_PAD_TEMPLATE("sink", GST_PAD_SINK, GST_PAD_ALWAYS,
    GST_STATIC_CAPS("video/x-raw, format=NV12, width=[32,4096,2], height=[32,2304,2], framerate=[1/1,240/1]"));
static void close_encoder(Metal264Enc *self) {
    m264_destroy(self->encoder); self->encoder = nullptr;
    if (self->input) gst_video_codec_state_unref(self->input);
    self->input = nullptr;
}
static gboolean stop(GstVideoEncoder *base) { close_encoder(SELF(base)); return TRUE; }
static gboolean open_element(GstVideoEncoder *base) { // NULL to READY: a pipeline that is made early compiles early
    char error[256] = ""; if (!m264_prepare(CODEC(base), error, sizeof error)) return TRUE;
    GST_ELEMENT_ERROR(base, LIBRARY, INIT, ("metal264 cannot start"), ("%s", error)); return FALSE;
}
static gboolean set_format(GstVideoEncoder *base, GstVideoCodecState *state) {
    Metal264Enc *self = SELF(base); close_encoder(self);
    m264_config config; m264_default_config(&config); config.codec = CODEC(self); config.width = GST_VIDEO_INFO_WIDTH(&state->info); config.height = GST_VIDEO_INFO_HEIGHT(&state->info);
    config.fps = MAX(1, (GST_VIDEO_INFO_FPS_N(&state->info) + GST_VIDEO_INFO_FPS_D(&state->info) / 2) / GST_VIDEO_INFO_FPS_D(&state->info));
    GST_OBJECT_LOCK(self); config.bitrate_kbps = int(self->bitrate); config.keyframe_interval = int(self->keyframe_interval); config.aq_strength = self->aq; GST_OBJECT_UNLOCK(self);
    if (config.codec == M264_H264) { // Constrained Baseline unless downstream takes nothing but High
        GstCaps *allowed = gst_pad_get_allowed_caps(GST_VIDEO_ENCODER_SRC_PAD(base)), *baseline = gst_caps_from_string("video/x-h264, profile=constrained-baseline");
        config.high_profile = allowed && !gst_caps_is_empty(allowed) && !gst_caps_can_intersect(allowed, baseline); if (allowed) gst_caps_unref(allowed); gst_caps_unref(baseline);
    }
    g_atomic_int_set(&self->new_bitrate, 0); char error[256] = ""; self->encoder = m264_create(&config, error, sizeof error);
    if (!self->encoder) { GST_ELEMENT_ERROR(self, LIBRARY, INIT, ("metal264: %s", error), (nullptr)); return FALSE; }
    self->input = gst_video_codec_state_ref(state);
    GstCaps *out = config.codec == M264_HEVC ? gst_caps_from_string("video/x-h265, stream-format=byte-stream, alignment=au, profile=main") : config.codec == M264_VP8 ? gst_caps_from_string("video/x-vp8, profile=(string)0") :
        gst_caps_new_simple("video/x-h264", "stream-format", G_TYPE_STRING, "byte-stream", "alignment", G_TYPE_STRING, "au", "profile", G_TYPE_STRING, config.high_profile ? "high" : "constrained-baseline", nullptr);
    gst_video_codec_state_unref(gst_video_encoder_set_output_state(base, out, state));
    gst_video_encoder_set_latency(base, 0, 0); return gst_video_encoder_negotiate(base);
}
static GstFlowReturn handle_frame(GstVideoEncoder *base, GstVideoCodecFrame *frame) {
    Metal264Enc *self = SELF(base); GstVideoFrame in; m264_packet packet;
    if (!self->encoder || !gst_video_frame_map(&in, &self->input->info, frame->input_buffer, GST_MAP_READ)) { gst_video_codec_frame_unref(frame); return GST_FLOW_NOT_NEGOTIATED; }
    if (int kbps = g_atomic_int_exchange(&self->new_bitrate, 0)) m264_set_bitrate(self->encoder, kbps);
    int failed = m264_encode_nv12(self->encoder, static_cast<const uint8_t *>(GST_VIDEO_FRAME_PLANE_DATA(&in, 0)), size_t(GST_VIDEO_FRAME_PLANE_STRIDE(&in, 0)),
        static_cast<const uint8_t *>(GST_VIDEO_FRAME_PLANE_DATA(&in, 1)), size_t(GST_VIDEO_FRAME_PLANE_STRIDE(&in, 1)), GST_VIDEO_CODEC_FRAME_IS_FORCE_KEYFRAME(frame), &packet);
    gst_video_frame_unmap(&in);
    if (failed) { gst_video_codec_frame_unref(frame); GST_ELEMENT_ERROR(self, STREAM, ENCODE, ("metal264: the GPU did not finish a frame"), (nullptr)); return GST_FLOW_ERROR; }
    if (packet.keyframe) GST_VIDEO_CODEC_FRAME_SET_SYNC_POINT(frame); else GST_VIDEO_CODEC_FRAME_UNSET_SYNC_POINT(frame);
    frame->output_buffer = gst_buffer_new_memdup(packet.data, packet.size); frame->dts = frame->pts; return gst_video_encoder_finish_frame(base, frame);
}
static void set_property(GObject *o, guint id, const GValue *value, GParamSpec *spec) {
    Metal264Enc *self = SELF(o); GST_OBJECT_LOCK(self);
    if (id == PROP_BITRATE) { self->bitrate = g_value_get_uint(value); g_atomic_int_set(&self->new_bitrate, gint(self->bitrate)); }
    else if (id == PROP_KEYFRAME_INTERVAL) self->keyframe_interval = g_value_get_uint(value);
    else if (id == PROP_AQ) self->aq = g_value_get_float(value);
    else G_OBJECT_WARN_INVALID_PROPERTY_ID(o, id, spec);
    GST_OBJECT_UNLOCK(self);
}
static void get_property(GObject *o, guint id, GValue *value, GParamSpec *spec) {
    Metal264Enc *self = SELF(o); GST_OBJECT_LOCK(self);
    if (id == PROP_BITRATE) g_value_set_uint(value, self->bitrate); else if (id == PROP_KEYFRAME_INTERVAL) g_value_set_uint(value, self->keyframe_interval);
    else if (id == PROP_AQ) g_value_set_float(value, self->aq); else G_OBJECT_WARN_INVALID_PROPERTY_ID(o, id, spec);
    GST_OBJECT_UNLOCK(self);
}
static void class_init(gpointer klass, gpointer data) {
    const Kind *kind = static_cast<const Kind *>(data); static_cast<Metal264EncClass *>(klass)->codec = kind->codec; parent_class = static_cast<GstVideoEncoderClass *>(g_type_class_peek_parent(klass));
    GObjectClass *object = G_OBJECT_CLASS(klass); GstElementClass *element = GST_ELEMENT_CLASS(klass); GstVideoEncoderClass *encoder = GST_VIDEO_ENCODER_CLASS(klass);
    object->set_property = set_property; object->get_property = get_property; encoder->open = open_element; encoder->set_format = set_format; encoder->handle_frame = handle_frame; encoder->stop = stop;
    GParamFlags live = GParamFlags(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS | GST_PARAM_MUTABLE_PLAYING), ready = GParamFlags(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS);
    g_object_class_install_property(object, PROP_BITRATE, g_param_spec_uint("bitrate", "Bitrate", "Target bitrate in kbit/s", MIN_BITRATE_KBPS, MAX_BITRATE_KBPS, DEFAULT_BITRATE_KBPS, live));
    g_object_class_install_property(object, PROP_KEYFRAME_INTERVAL, g_param_spec_uint("max-keyframe-interval", "Keyframe interval", "Frames between keyframes, 0 = only when asked", 0, G_MAXINT, 0, ready));
    g_object_class_install_property(object, PROP_AQ, g_param_spec_float("aq-strength", "Adaptive quantization", "0 = off, higher favours flat areas", 0, 3, DEFAULT_AQ, ready));
    gst_element_class_add_static_pad_template(element, &sink_template); GstCaps *caps = gst_caps_from_string(kind->caps); gst_element_class_add_pad_template(element, gst_pad_template_new("src", GST_PAD_SRC, GST_PAD_ALWAYS, caps)); gst_caps_unref(caps);
    gst_element_class_set_static_metadata(element, kind->title, "Codec/Encoder/Video", "Encodes on Apple GPU shader cores, without the media engine", "metal264 contributors");
}
static void instance_init(GTypeInstance *instance, gpointer) { Metal264Enc *self = SELF(instance); self->encoder = nullptr; self->input = nullptr; self->bitrate = DEFAULT_BITRATE_KBPS; self->keyframe_interval = 0; self->aq = DEFAULT_AQ; self->new_bitrate = 0; }
static gboolean plugin_init(GstPlugin *plugin) {
    GST_DEBUG_CATEGORY_INIT(metal264enc_debug, "metal264enc", 0, "metal264 encoders"); gboolean ok = TRUE;
    for (const Kind &kind : KINDS) {
        GTypeInfo info = {}; info.class_size = sizeof(Metal264EncClass); info.class_init = class_init; info.class_data = &kind; info.instance_size = sizeof(Metal264Enc); info.instance_init = instance_init;
        ok = ok && gst_element_register(plugin, kind.name, GST_RANK_NONE, g_type_register_static(GST_TYPE_VIDEO_ENCODER, kind.type, &info, GTypeFlags(0)));
    }
    return ok;
}
#define PACKAGE "metal264"
GST_PLUGIN_DEFINE(GST_VERSION_MAJOR, GST_VERSION_MINOR, metal264, "H.264, HEVC and VP8 encoders on Apple GPUs", plugin_init, "0.6.0", "MIT/X11", "metal264", "https://github.com/erykkruk/metal264")
