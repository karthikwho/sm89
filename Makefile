# SM89 — Phase 1 build (CPU-only). CUDA arrives in Phase 3 (`make cuda`).
CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++20 -Wall -Wextra -Iinclude
BUILD     := build

SRCS := src/gguf.cpp src/dequant.cpp
OBJS := $(SRCS:src/%.cpp=$(BUILD)/%.o)

all: $(BUILD)/sm89-inspect

$(BUILD)/sm89-inspect: $(BUILD)/main.o $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^

$(BUILD)/main.o: src/main.cpp include/sm89/gguf.hpp include/sm89/dequant.hpp
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/%.o: src/%.cpp include/sm89/gguf.hpp include/sm89/dequant.hpp
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/sm89-test: tests/test_gguf.cpp $(OBJS) include/sm89/gguf.hpp include/sm89/dequant.hpp
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $< $(OBJS)

test: $(BUILD)/sm89-test
	./$(BUILD)/sm89-test

clean:
	rm -rf $(BUILD)

.PHONY: all test clean
