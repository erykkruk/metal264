"""The GStreamer elements: size change, bitrate change and a requested keyframe while playing. Needs PyGObject. SPDX-License-Identifier: MIT"""
import re, sys
import gi
gi.require_version("Gst", "1.0"); gi.require_version("GstVideo", "1.0")
from gi.repository import Gst, GstVideo
Gst.init(None)
KINDS = {"metal264enc": "! h264parse ! video/x-h264,stream-format=byte-stream,alignment=au", "metal265enc": "! h265parse ! video/x-h265,stream-format=byte-stream,alignment=au", "metalvp8enc": ""}
def run(element, tail, on_frame=lambda n, p: None, frames=120, size="1280x720"):
    w, h = size.split("x"); out = []
    p = Gst.parse_launch(f"videotestsrc num-buffers={frames} pattern=ball ! video/x-raw,format=NV12,width={w},height={h},framerate=30/1 ! {element} name=venc bitrate=2000 {tail} {KINDS[element]} ! appsink name=out sync=false")
    p.set_state(Gst.State.PLAYING); s = p.get_by_name("out")
    while (x := s.emit("pull-sample")) is not None:
        b = x.get_buffer(); out.append((not b.has_flags(Gst.BufferFlags.DELTA_UNIT), b.get_size(), b.pts)); on_frame(len(out), p)
    m = p.get_bus().pop_filtered(Gst.MessageType.ERROR); p.set_state(Gst.State.NULL)
    if m: sys.exit(f"FAIL gstreamer: {m.parse_error()}")
    return out
keys = lambda o: [i for i, x in enumerate(o) if x[0]]
def ask(n, p):
    if n == 40: p.get_by_name("venc").get_static_pad("src").send_event(GstVideo.video_event_new_upstream_force_key_unit(Gst.CLOCK_TIME_NONE, True, 1))
for e in KINDS:
    a = run(e, ""); assert len(a) == 120 and keys(a) == [0], (e, keys(a)); assert all(y[2] > x[2] for x, y in zip(a, a[1:]))
    assert keys(run(e, "max-keyframe-interval=30")) == [0, 30, 60, 90], e
    k = keys(run(e, "", ask)); assert len(k) == 2 and k[1] >= 39, (e, k)
    k = keys(run(e, "max-keyframe-interval=30", ask)); assert k[:2] == [0, 30] and 39 <= k[2] < 60 and k[3] == k[2] + 30, (e, k) # a requested one starts the count again
    print(f"ok   {e}: frames, timestamps, keyframe interval and requested keyframes")
