# SM89 — Phase 1 build (CPU-only). CUDA arrives in Phase 3 (`make cuda`).
CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++20 -Wall -Wextra -pthread -march=x86-64-v3 -Iinclude
BUILD     := build

LIB_SRCS := $(filter-out src/main.cpp,$(wildcard src/*.cpp))
OBJS := $(LIB_SRCS:src/%.cpp=$(BUILD)/%.o)

all: $(BUILD)/sm89-inspect

$(BUILD)/sm89-inspect: $(BUILD)/main.o $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^

$(BUILD)/main.o: src/main.cpp $(wildcard include/sm89/*.hpp)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/%.o: src/%.cpp $(wildcard include/sm89/*.hpp)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

TEST_SRCS := $(wildcard tests/test_*.cpp)
TEST_BINS := $(TEST_SRCS:tests/%.cpp=$(BUILD)/%)

$(BUILD)/%: tests/%.cpp $(OBJS)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $< $(OBJS)

test: $(TEST_BINS)
	@for t in $(TEST_BINS); do ./$$t || exit 1; done

clean:
	rm -rf $(BUILD)

.PHONY: all test clean
