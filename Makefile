CXX := clang++
CXXFLAGS := -std=c++20 -O3 -Wall -Wno-unused-function -Wno-logical-op-parentheses -isystem third_party/metal-cpp -Isrc
LDFLAGS := -framework Foundation -framework Metal -framework QuartzCore
PREFIX ?= /usr/local
SHADERS := $(addprefix src/shaders/,common.h types.h qmm.metal attn.metal misc.metal)

all: build/nanbeige
# One self-contained source file, embedded in the binary and compiled by macOS at startup.
build/shaders.metal: $(SHADERS)
	@mkdir -p build
	cat $^ | grep -vE '^#(include "|pragma once)' > $@
build/%.o: src/%.cpp $(wildcard src/*.hpp) src/shaders/types.h build/shaders.metal
	$(CXX) $(CXXFLAGS) -c $< -o $@
build/nanbeige: build/main.o build/server.o build/chat.o build/engine.o build/tokenizer.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)
build/selftest: tests/selftest.cpp build/engine.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)
build/tokcli: tests/tokcli.cpp build/chat.o build/tokenizer.o
	$(CXX) $(CXXFLAGS) $^ -o $@
install: build/nanbeige
	install -d $(DESTDIR)$(PREFIX)/bin
	install -m755 build/nanbeige $(DESTDIR)$(PREFIX)/bin/
lint:
	uv run ruff check
	uv run ruff format --check
	uv run ty check
clean:
	rm -rf build
.PHONY: all install lint clean
.SECONDARY:
