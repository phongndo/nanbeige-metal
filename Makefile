CXX := xcrun clang++
CXXFLAGS := -std=c++20 -O3 -mcpu=native -Wall -Wno-unused-function -Wno-logical-op-parentheses -isystem third_party/metal-cpp -Isrc
LDFLAGS := -framework Foundation -framework Metal -framework QuartzCore
METALFLAGS := -std=metal4.0 -O3 -Wall -Wno-unused-function -Wno-unused-variable -Wno-unused-const-variable -Isrc/shaders
SHADERS := qmm attn misc
HDRS := $(wildcard src/*.hpp src/shaders/*.h)

all: build/nanbeige
build/%.air: src/shaders/%.metal $(wildcard src/shaders/*.h)
	@mkdir -p build
	xcrun metal $(METALFLAGS) -c $< -o $@
build/nanbeige.metallib: $(SHADERS:%=build/%.air)
	xcrun metallib $^ -o $@
build/%.o: src/%.cpp $(HDRS) build/nanbeige.metallib
	$(CXX) $(CXXFLAGS) -c $< -o $@
build/nanbeige: build/main.o build/engine.o build/tokenizer.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)
build/selftest: tests/selftest.cpp build/engine.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)
build/tokcli: tests/tokcli.cpp build/tokenizer.o
	$(CXX) $(CXXFLAGS) $^ -o $@
clean:
	rm -rf build
.PHONY: all clean
.SECONDARY:
