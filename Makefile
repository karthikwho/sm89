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
	rm -rf $(BUILD) $(GPU_BUILD)

.PHONY: all test clean cuda

# --- Phase 3 GPU build (optional; default CPU build needs no CUDA) ---
GPU_BUILD := build-gpu
NVCC      ?= nvcc
CUDA_ARCH := compute_89
GPU_CXXFLAGS := -O2 -std=c++20 -Wall -Wextra -pthread -march=x86-64-v3 -DUSE_CUDA -Iinclude
GPU_OBJS := $(LIB_SRCS:src/%.cpp=$(GPU_BUILD)/%.o)

cuda: $(GPU_BUILD)/sm89-inspect

$(GPU_BUILD)/sm89-inspect: $(GPU_BUILD)/main.o $(GPU_OBJS) $(GPU_BUILD)/gpu.o src/gpu.cu
	$(CXX) $(GPU_CXXFLAGS) -o $@ $(GPU_BUILD)/main.o $(GPU_OBJS) $(GPU_BUILD)/gpu.o -L/opt/cuda/lib64 -lcudart

$(GPU_BUILD)/gpu.o: src/gpu.cu $(wildcard include/sm89/*.hpp)
	@mkdir -p $(GPU_BUILD)
	$(NVCC) -O3 -std=c++20 --generate-code=arch=$(CUDA_ARCH),code=[sm_89] -Iinclude -c $< -o $@

$(GPU_BUILD)/main.o: src/main.cpp $(wildcard include/sm89/*.hpp)
	@mkdir -p $(GPU_BUILD)
	$(CXX) $(GPU_CXXFLAGS) -c $< -o $@

$(GPU_BUILD)/%.o: src/%.cpp $(wildcard include/sm89/*.hpp)
	@mkdir -p $(GPU_BUILD)
	$(CXX) $(GPU_CXXFLAGS) -c $< -o $@

$(GPU_BUILD)/test_model: tests/test_model.cpp $(GPU_OBJS) $(GPU_BUILD)/gpu.o src/gpu.cu
	@mkdir -p $(GPU_BUILD)
	$(CXX) $(GPU_CXXFLAGS) -o $@ $< $(GPU_OBJS) $(GPU_BUILD)/gpu.o -L/opt/cuda/lib64 -lcudart

.PHONY: test-model-gpu
test-model-gpu: $(GPU_BUILD)/test_model
