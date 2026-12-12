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

# Vendored Basalt-Ada/llama.cpp MMQ framework (MIT, see src/mmq/).
MMQ_SRCS := src/mmq/mmq_host.cu src/mmq/quantize.cu src/mmq/quantize_swiglu.cu src/mmq/moe_mmq.cu \
            $(filter-out src/mmq/mmq_host.cu,$(wildcard src/mmq/mmq_*.cu))
MMQ_OBJS := $(MMQ_SRCS:src/mmq/%.cu=$(GPU_BUILD)/mmq_%.o) $(GPU_BUILD)/ggml_shim.o

$(GPU_BUILD)/ggml_shim.o: src/mmq/ggml_shim.cpp $(wildcard src/mmq/basalt/ggml/*.h)
	@mkdir -p $(GPU_BUILD)
	$(NVCC) -O3 -std=c++20 --generate-code=arch=$(CUDA_ARCH),code=[sm_89] -Iinclude -Isrc/mmq -c $< -o $@

cuda: $(GPU_BUILD)/sm89-inspect

$(GPU_BUILD)/sm89-inspect: $(GPU_BUILD)/main.o $(GPU_OBJS) $(GPU_BUILD)/gpu.o $(MMQ_OBJS) src/gpu.cu
	$(CXX) $(GPU_CXXFLAGS) -o $@ $(GPU_BUILD)/main.o $(GPU_OBJS) $(GPU_BUILD)/gpu.o $(MMQ_OBJS) -L/opt/cuda/lib64 -lcudart -lcuda

$(GPU_BUILD)/mmq_%.o: src/mmq/%.cu $(wildcard src/mmq/*.cuh) $(wildcard src/mmq/basalt/*/*.h) $(wildcard src/mmq/basalt/*/*/*.h)
	@mkdir -p $(GPU_BUILD)
	$(NVCC) -O3 -std=c++20 --generate-code=arch=$(CUDA_ARCH),code=[sm_89] -Iinclude -Isrc/mmq -c $< -o $@

$(GPU_BUILD)/gpu.o: src/gpu.cu $(wildcard include/sm89/*.hpp)
	@mkdir -p $(GPU_BUILD)
	$(NVCC) -O3 -std=c++20 --generate-code=arch=$(CUDA_ARCH),code=[sm_89] -Iinclude -Isrc/mmq -c $< -o $@

$(GPU_BUILD)/main.o: src/main.cpp $(wildcard include/sm89/*.hpp)
	@mkdir -p $(GPU_BUILD)
	$(CXX) $(GPU_CXXFLAGS) -c $< -o $@

$(GPU_BUILD)/%.o: src/%.cpp $(wildcard include/sm89/*.hpp)
	@mkdir -p $(GPU_BUILD)
	$(CXX) $(GPU_CXXFLAGS) -c $< -o $@

$(GPU_BUILD)/test_model: tests/test_model.cpp $(GPU_OBJS) $(GPU_BUILD)/gpu.o $(MMQ_OBJS) src/gpu.cu
	@mkdir -p $(GPU_BUILD)
	$(CXX) $(GPU_CXXFLAGS) -o $@ $< $(GPU_OBJS) $(GPU_BUILD)/gpu.o $(MMQ_OBJS) -L/opt/cuda/lib64 -lcudart -lcuda

.PHONY: test-model-gpu
test-model-gpu: $(GPU_BUILD)/test_model

$(GPU_BUILD)/test_gpu_matvec: tests/test_gpu_matvec.cpp $(GPU_OBJS) $(GPU_BUILD)/gpu.o $(MMQ_OBJS) src/gpu.cu
	@mkdir -p $(GPU_BUILD)
	$(CXX) $(GPU_CXXFLAGS) -o $@ $< $(GPU_OBJS) $(GPU_BUILD)/gpu.o $(MMQ_OBJS) -L/opt/cuda/lib64 -lcudart -lcuda

.PHONY: test-gpu-units
test-gpu-units: $(GPU_BUILD)/test_gpu_matvec
	$(GPU_BUILD)/test_gpu_matvec
