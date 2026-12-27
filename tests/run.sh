#!/bin/bash
# Every case: ffmpeg must decode without a warning and show exactly the picture the encoder reconstructed.
# VALIDATE=1 also runs the shaders under Metal's validation layers and fails on anything they report.
set -u; cd "$(dirname "$0")/.."; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; fail=0
validation=(); [ "${VALIDATE:-0}" = 1 ] && validation=(env MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1)
check() { # name width height source options...
    local n=$1 w=$2 h=$3 src=$4; shift 4
    ffmpeg -v error -f lavfi -i "$src" -frames:v 24 -pix_fmt nv12 -f rawvideo "$T/$n.in" &&
    ${validation[@]+"${validation[@]}"} build/metal264 "$T/$n.in" "$w" "$h" "$T/$n.h264" "$@" --recon "$T/$n.rec" > "$T/$n.log" 2> "$T/$n.gpu" &&
    ffmpeg -v warning -probesize 100M -i "$T/$n.h264" -fps_mode passthrough -pix_fmt nv12 -f rawvideo "$T/$n.dec" 2> "$T/$n.err" || { echo "FAIL $n (did not run)"; cat "$T/$n.gpu" "$T/$n.err" 2>/dev/null | head -5; return 1; }
    if [ ${#validation[@]} -gt 0 ]; then
        grep -q "GPU Validation Enabled" "$T/$n.gpu" || { echo "FAIL $n (validation did not start)"; return 1; }
        grep -v "Validation Enabled" "$T/$n.gpu" > "$T/$n.bad" && { echo "FAIL $n (Metal validation)"; head -5 "$T/$n.bad"; return 1; }
    fi
    [ -s "$T/$n.err" ] && { echo "FAIL $n (decoder warning)"; head -3 "$T/$n.err"; return 1; }
    cmp -s "$T/$n.rec" "$T/$n.dec" || { echo "FAIL $n (picture differs)"; cmp "$T/$n.rec" "$T/$n.dec"; return 1; }
    echo "ok   $n: $(tail -1 "$T/$n.log")"
}
${validation[@]+"${validation[@]}"} build/api_test 2> "$T/api.gpu" || fail=1
grep -v "Validation Enabled" "$T/api.gpu" | head -5 | grep . && { echo "FAIL api (Metal validation)"; fail=1; }
cut='testsrc2=s=1280x720:r=30:d=0.4[a];mandelbrot=s=1280x720:r=30,trim=duration=0.4,setsar=1[b];[a][b]concat'
check pattern_1080 1920 1080 testsrc2=s=1920x1080:r=30 || fail=1
check pattern_720_lowrate 1280 720 testsrc2=s=1280x720:r=30 --kbps 500 || fail=1
check zoom 1280 720 mandelbrot=s=1280x720:r=30 || fail=1
check noise_best 640 360 "color=gray:s=640x360:r=30,noise=alls=100:allf=t" --qp 18 || fail=1
check noise_worst 640 360 "color=gray:s=640x360:r=30,noise=alls=100:allf=t" --qp 51 || fail=1
check full_swing 320 240 "color=black:s=320x240:r=30,geq=lum='255*mod(floor(X/3)+floor(Y/5)+N,2)':cb='255*mod(N+floor(X/7),2)':cr='255*mod(floor(Y/9),2)'" --qp 18 || fail=1
check scroll 1280 720 "testsrc2=s=1280x1440:r=30,crop=1280:720:0:'mod(n*7,700)'" || fail=1
check scene_cut 1280 720 "$cut" || fail=1
check odd_size 854 482 testsrc2=s=854x482:r=30 --qp 30 || fail=1
check tiny 32 32 testsrc2=s=32x32:r=30 --qp 26 || fail=1
check keyframes 640 360 testsrc2=s=640x360:r=30 --keyint 5 || fail=1
check keyframes_1s 1280 720 mandelbrot=s=1280x720:r=30 --keyint 8 --kbps 2500 || fail=1
check intra_detail 854 482 "mandelbrot=s=854x482:r=30,noise=alls=12:allf=t" --keyint 2 --qp 24 || fail=1
check high_profile 1280 720 testsrc2=s=1280x720:r=30 --high --keyint 6 || fail=1
check no_deblock 1280 720 testsrc2=s=1280x720:r=30 --no-deblock || fail=1
check uhd 3840 2160 testsrc2=s=3840x2160:r=30 --kbps 15000 || fail=1
exit $fail
