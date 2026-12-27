// How many H.264 streams can Apple's hardware encoder hold? Counts frames that LEAVE the encoder.
//   vtbench <clip.mp4> <seconds> <N1080>x<N720>[:s|:l] ...
// Each stream is paced at 30 fps: RealTime, Baseline, constant bitrate, no reordering.
//   :s  adds PrioritizeEncodingSpeedOverQuality     :l  adds EnableLowLatencyRateControl
// SPDX-License-Identifier: MIT
import AVFoundation
import VideoToolbox
setbuf(stdout, nil)
guard CommandLine.arguments.count > 3 else { print("usage: vtbench clip.mp4 seconds 16x0 5x23 0x30 ..."); exit(2) }
let clip = CommandLine.arguments[1], secs = Double(CommandLine.arguments[2])!
func load(_ w: Int, _ h: Int) -> [CVPixelBuffer] {
    let a = AVURLAsset(url: URL(fileURLWithPath: clip)), r = try! AVAssetReader(asset: a)
    let o = AVAssetReaderTrackOutput(track: a.tracks(withMediaType: .video)[0], outputSettings: [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
        kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h, kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any]])
    o.alwaysCopiesSampleData = true; r.add(o); r.startReading(); var out: [CVPixelBuffer] = []
    while out.count < 90, let s = o.copyNextSampleBuffer() { if let p = CMSampleBufferGetImageBuffer(s) { out.append(p) } }
    return out
}
final class Enc {
    var s: VTCompressionSession! = nil, inn = 0, out = 0, drop = 0, skip = 0, bytes = 0, big = 0, lat = 0.0, busy = 0
    let l = NSLock(), px: Double; var hw = false, speedOK = false
    init(_ w: Int, _ h: Int, _ kb: Int, _ fast: Bool, _ ll: Bool = false) {
        px = Double(w * h) / 1e6
        let spec = (ll ? [kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: true, kVTVideoEncoderSpecification_EnableLowLatencyRateControl: true] : [kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: true]) as CFDictionary
        let e = VTCompressionSessionCreate(allocator: nil, width: Int32(w), height: Int32(h), codecType: kCMVideoCodecType_H264, encoderSpecification: spec, imageBufferAttributes: nil, compressedDataAllocator: nil, outputCallback: nil, refcon: nil, compressionSessionOut: &s)
        guard e == 0 else { print("create failed", e); s = nil; return }
        for (k, v) in [(kVTCompressionPropertyKey_RealTime, true as CFTypeRef), (kVTCompressionPropertyKey_AllowFrameReordering, false as CFTypeRef), (kVTCompressionPropertyKey_ProfileLevel, kVTProfileLevel_H264_Baseline_AutoLevel), (ll ? kVTCompressionPropertyKey_AverageBitRate : kVTCompressionPropertyKey_ConstantBitRate, (kb * 1000) as CFTypeRef), (kVTCompressionPropertyKey_ExpectedFrameRate, 30 as CFTypeRef), (kVTCompressionPropertyKey_MaxKeyFrameInterval, 100000 as CFTypeRef)] { let r = VTSessionSetProperty(s, key: k, value: v); if r != 0 { print("prop", k, r) } }
        if fast { speedOK = VTSessionSetProperty(s, key: kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality, value: kCFBooleanTrue) == 0 }
        VTCompressionSessionPrepareToEncodeFrames(s)
    }
    func push(_ p: CVPixelBuffer, _ n: Int) {
        l.lock(); let full = busy >= 4; if full { skip += 1 } else { busy += 1; inn += 1 }; l.unlock(); if full { return }
        let t = CACurrentMediaTime()
        let r = VTCompressionSessionEncodeFrame(s, imageBuffer: p, presentationTimeStamp: CMTime(value: CMTimeValue(n), timescale: 30), duration: .invalid, frameProperties: nil, infoFlagsOut: nil) { st, fl, sb in
            self.l.lock(); defer { self.l.unlock() }; self.busy -= 1
            guard st == 0, !fl.contains(.frameDropped), let sb = sb, let b = CMSampleBufferGetDataBuffer(sb) else { self.drop += 1; return }
            let z = CMBlockBufferGetDataLength(b); self.out += 1; self.bytes += z; self.big = max(self.big, n > 30 ? z : 0); self.lat += CACurrentMediaTime() - t }
        if r != 0 { l.lock(); busy -= 1; drop += 1; l.unlock() }
    }
    func reset() { l.lock(); inn = 0; out = 0; drop = 0; skip = 0; bytes = 0; big = 0; lat = 0; l.unlock() }
}
let f1080 = load(1920, 1080), f720 = load(1280, 720)
print("frames", f1080.count, f720.count)
for a in CommandLine.arguments.dropFirst(3) {
    let ll = a.hasSuffix(":l"), fast = ll || a.hasSuffix(":s"), c = String(a.split(separator: ":")[0]).split(separator: "x").map { Int($0)! }
    var es: [(Enc, [CVPixelBuffer])] = []; var n1080 = 0
    for k in 0..<(c[0] + c[1]) { let big = k < c[0], e = big ? Enc(1920, 1080, 4500, fast, ll) : Enc(1280, 720, 2500, fast, ll); if e.s == nil { print("opened", es.count, "of", c[0] + c[1]); break }; es.append((e, big ? f1080 : f720)); if big { n1080 += 1 } }
    var stop = false; let g = DispatchGroup(), t0 = CACurrentMediaTime()
    for (i, (e, fr)) in es.enumerated() { g.enter(); Thread.detachNewThread {
        var n = 0; let o = Double(i) / Double(es.count) / 30
        while !stop { let d = t0 + o + Double(n) / 30 - CACurrentMediaTime(); if d > 0 { Thread.sleep(forTimeInterval: d) }; autoreleasepool { e.push(fr[(n + i * 7) % fr.count], n) }; n += 1 }
        g.leave() } }
    Thread.sleep(forTimeInterval: 2); es.forEach { $0.0.reset() }; let m0 = CACurrentMediaTime(); Thread.sleep(forTimeInterval: secs)
    let dt = CACurrentMediaTime() - m0, o = es.map { Double($0.0.out) / dt }, hi = o.prefix(n1080), lo = o.suffix(o.count - n1080)
    let mpx = zip(es, o).map { $0.0.px * $1 }.reduce(0, +), late = es.map { $0.0.lat }.reduce(0, +) / Double(max(1, es.map { $0.0.out }.reduce(0, +))) * 1000
    func av(_ x: ArraySlice<Double>) -> String { x.isEmpty ? "-" : String(format: "%.1f(min %.1f)", x.reduce(0, +) / Double(x.count), x.min()!) }
    print(a, "fps1080", av(hi), "fps720", av(lo), String(format: "out %.0f Mpx/s of %.0f, latency %.0f ms, kbps %.0f", mpx, es.map { $0.0.px * 30 }.reduce(0, +), late, Double(es.map { $0.0.bytes }.reduce(0, +)) * 8 / dt / 1000 / Double(es.count)), "maxframeKB", (es.map { $0.0.big }.max() ?? 0) / 1000, fast ? "speed=\(es.allSatisfy { $0.0.speedOK })" : "")
    stop = true; g.wait(); es.forEach { VTCompressionSessionInvalidate($0.0.s) }; Thread.sleep(forTimeInterval: 0.7)
}
