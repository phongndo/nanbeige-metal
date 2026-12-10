CXX := xcrun clang++
CXXFLAGS := -std=c++20 -O3 -mcpu=native -Wall -Wno-unused-function -Wno-logical-op-parentheses -Isrc

build/%.o: src/%.cpp $(wildcard src/*.hpp)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c $< -o $@
build/tokcli: tests/tokcli.cpp build/tokenizer.o
	$(CXX) $(CXXFLAGS) $^ -o $@
clean:
	rm -rf build
.PHONY: clean
.SECONDARY:
