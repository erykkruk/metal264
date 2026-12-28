#!/bin/bash
# Every case: ffmpeg must decode without a warning and show exactly the picture the encoder reconstructed.
# VALIDATE=1 also runs the shaders under Metal's validation layers and fails on anything they report.
# tests/run.sh [first last] runs only those cases, so that parts can run side by side.
set -u; cd "$(dirname "$0")/.."; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; fail=0; first=${1:-1}; last=${2:-999}; case_number=0
validation=(); [ "${VALIDATE:-0}" = 1 ] && validation=(env MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1)
# Every source goes through every codec. H.264 and HEVC are read back by ffmpeg, VP8 by ffmpeg and by libvpx.
check() { # name width height source options...
    local n=$1 w=$2 h=$3 src=$4 codec only=; shift 4
    case_number=$((case_number + 1)); [ $case_number -ge "$first" ] && [ $case_number -le "$last" ] || return 0
    [ "${1:-}" = --only ] && { only=$2; shift 2; }
    ffmpeg -v error -f lavfi -i "$src" -frames:v 24 -pix_fmt nv12 -f rawvideo "$T/$n.in" || { echo "FAIL $n (no source)"; return 1; }
    local bad=0; for codec in h264 hevc vp8; do [ -n "$only" ] && [ "$only" != "$codec" ] || one "$codec" "$n" "$w" "$h" "$@" || bad=1; done; rm -f "$T/$n".*; return $bad
}
one() { # codec name width height options...
    local codec=$1 n=$2 w=$3 h=$4 flag= readers=hevc; shift 4; local o="$T/$n.$codec"
    case $codec in h264) readers=h264;; hevc) flag=--hevc;; vp8) flag=--vp8; readers="vp8 libvpx";; esac
    ${validation[@]+"${validation[@]}"} build/metal264 "$T/$n.in" "$w" "$h" "$o" $flag "$@" --recon "$o.rec" > "$o.log" 2> "$o.gpu" || { echo "FAIL $codec $n (did not run)"; head -5 "$o.gpu"; return 1; }
    if [ ${#validation[@]} -gt 0 ]; then
        grep -q "GPU Validation Enabled" "$o.gpu" || { echo "FAIL $codec $n (validation did not start)"; return 1; }
        grep -v "Validation Enabled" "$o.gpu" > "$o.bad" && { echo "FAIL $codec $n (Metal validation)"; head -5 "$o.bad"; return 1; }
    fi
    for r in $readers; do
        ffmpeg -v warning -probesize 100M -c:v "$r" -i "$o" -fps_mode passthrough -pix_fmt nv12 -f rawvideo -y "$o.dec" 2> "$o.err"
        [ -s "$o.err" ] && { echo "FAIL $codec $n ($r complains)"; head -3 "$o.err"; return 1; }
        cmp -s "$o.rec" "$o.dec" || { echo "FAIL $codec $n ($r shows another picture)"; cmp "$o.rec" "$o.dec"; return 1; }
    done
    echo "ok   $codec $n: $(tail -1 "$o.log")"
}
if [ "$first" = 1 ]; then
    ${validation[@]+"${validation[@]}"} build/api_test 2> "$T/api.gpu" || fail=1
    grep -v "Validation Enabled" "$T/api.gpu" | head -5 | grep . && { echo "FAIL api (Metal validation)"; fail=1; }
fi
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
check high_profile 1280 720 testsrc2=s=1280x720:r=30 --only h264 --high --keyint 6 || fail=1
check no_deblock 1280 720 testsrc2=s=1280x720:r=30 --no-deblock || fail=1
check uhd 3840 2160 testsrc2=s=3840x2160:r=30 --only h264 --kbps 15000 || fail=1
check uhd 3840 2160 testsrc2=s=3840x2160:r=30 --only vp8 --kbps 15000 || fail=1
check fast_scroll 1280 720 "testsrc2=s=2560x720:r=30,crop=1280:720:'mod(n*61,1200)':0" || fail=1
check flat 640 360 color=0x335577:s=640x360:r=30 || fail=1
check fade 640 360 "testsrc2=s=640x360:r=30,fade=out:0:24" || fail=1
check no_aq 854 482 "mandelbrot=s=854x482:r=30" --aq 0 --still 0 --kbps 900 || fail=1
exit $fail
