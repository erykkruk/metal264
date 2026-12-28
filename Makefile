CXXFLAGS = -std=c++17 -O2 -Wall -Wextra -fobjc-arc -mmacosx-version-min=13.0
LIBS = -framework Metal -framework Foundation -framework CoreVideo -framework IOSurface
build/metal264: tools/metal264.cpp build/libmetal264.a
	$(CXX) $(CXXFLAGS) $< build/libmetal264.a $(LIBS) -o $@
OBJECTS = $(addprefix build/,metal264.o cavlc.o deblock.o intra.o cabac.o hevc.o hevc_intra.o vp8.o vp8_intra.o vp8_filter.o)
build/libmetal264.a: $(OBJECTS)
	rm -f $@
	ar rcs $@ $^
build/metal264.o: src/metal264.mm $(wildcard src/*.h) include/metal264.h build/h264_kernels.h build/hevc_kernels.h build/vp8_kernels.h
	$(CXX) $(CXXFLAGS) -Ibuild -c $< -o $@
build/%.o: src/%.cpp $(wildcard src/*.h)
	mkdir -p build
	$(CXX) $(CXXFLAGS) -O3 -c $< -o $@
# The kernels ship inside the library and compile at run time, so no .metallib has to be found. A string literal has
# a length limit, hence one per file.
KERNELS = (echo 'static const char $(1)[] = R"METAL('; echo '\#include <metal_stdlib>'; echo 'using namespace metal;'; for f in $(2); do echo ')METAL" R"METAL('; grep -v '^\#pragma' $$f; done; echo ')METAL";') > $@
build/h264_kernels.h: src/shared.h src/common.metal src/search.metal src/h264.metal
	mkdir -p build
	$(call KERNELS,H264_KERNELS,$^)
build/hevc_kernels.h: src/shared.h src/hevc_common.h src/common.metal src/search.metal src/hevc.metal
	mkdir -p build
	$(call KERNELS,HEVC_KERNELS,$^)
build/vp8_kernels.h: src/shared.h src/vp8_common.h src/common.metal src/search.metal src/vp8.metal
	mkdir -p build
	$(call KERNELS,VP8_KERNELS,$^)
build/quality: tools/quality.c
	mkdir -p build
	$(CC) -O3 $< -o $@
build/vtbench: tools/vtbench.swift
	mkdir -p build
	swiftc -O -swift-version 5 $< -o $@
build/api_test: tests/api.mm build/libmetal264.a
	$(CXX) $(CXXFLAGS) $< build/libmetal264.a $(LIBS) -o $@
tools: build/quality build/vtbench
build/libgstmetal264.dylib: plugins/gstreamer/gstmetal264.cpp build/libmetal264.a
	$(CXX) $(CXXFLAGS) -dynamiclib $< build/libmetal264.a $$(pkg-config --cflags --libs gstreamer-video-1.0) $(LIBS) -o $@
gstreamer: build/libgstmetal264.dylib
# The hash is that of tests/portable.cpp on every architecture.
PORTABLE = 1b528ea973458e05
build/portable: tests/portable.cpp src/vp8.cpp src/vp8_intra.cpp src/vp8_filter.cpp $(wildcard src/*.h)
	mkdir -p build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -ffp-contract=off $(filter %.cpp,$^) -o $@
portable: build/portable
	@test "$$(build/portable)" = $(PORTABLE) && echo "ok   portable"
test: build/metal264 build/api_test portable
	tests/run.sh
validate: build/metal264 build/api_test
	VALIDATE=1 tests/run.sh
clean:
	rm -rf build
.PHONY: tools gstreamer portable test validate clean
