CXXFLAGS = -std=c++17 -O2 -Wall -Wextra -fobjc-arc -mmacosx-version-min=13.0
LIBS = -framework Metal -framework Foundation -framework CoreVideo -framework IOSurface
build/metal264: tools/metal264.cpp build/libmetal264.a
	$(CXX) $(CXXFLAGS) $< build/libmetal264.a $(LIBS) -o $@
build/libmetal264.a: build/metal264.o build/cavlc.o build/deblock.o build/intra.o
	ar rcs $@ $^
build/metal264.o: src/metal264.mm src/cavlc.h src/deblock.h src/intra.h src/shared.h include/metal264.h build/kernels_source.h
	$(CXX) $(CXXFLAGS) -Ibuild -c $< -o $@
build/cavlc.o: src/cavlc.cpp src/cavlc.h src/shared.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
build/deblock.o: src/deblock.cpp src/deblock.h src/shared.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
build/intra.o: src/intra.cpp src/intra.h src/shared.h
	$(CXX) $(CXXFLAGS) -O3 -c $< -o $@
# The kernels ship inside the library and compile at run time, so no .metallib has to be found.
build/kernels_source.h: src/shared.h src/kernels.metal
	mkdir -p build
	(echo 'static const char KERNELS_SOURCE[] = R"METAL('; echo '#include <metal_stdlib>'; echo 'using namespace metal;'; grep -v '^#pragma' src/shared.h; echo ')METAL" R"METAL('; cat src/kernels.metal; echo ')METAL";') > $@
build/quality: tools/quality.c
	mkdir -p build
	$(CC) -O3 $< -o $@
build/vtbench: tools/vtbench.swift
	mkdir -p build
	swiftc -O -swift-version 5 $< -o $@
build/api_test: tests/api.mm build/libmetal264.a
	$(CXX) $(CXXFLAGS) $< build/libmetal264.a $(LIBS) -o $@
tools: build/quality build/vtbench
build/libgstmetal264.dylib: plugins/gstreamer/gstmetal264enc.cpp build/libmetal264.a
	$(CXX) $(CXXFLAGS) -dynamiclib $< build/libmetal264.a $$(pkg-config --cflags --libs gstreamer-video-1.0) $(LIBS) -o $@
gstreamer: build/libgstmetal264.dylib
test: build/metal264 build/api_test
	tests/run.sh
validate: build/metal264 build/api_test
	VALIDATE=1 tests/run.sh
clean:
	rm -rf build
.PHONY: tools gstreamer test validate clean
