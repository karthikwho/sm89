#pragma once

#include <cstdint>

// Phase 3 GPU offload entry points (implemented in src/gpu.cu; stubs in
// kernels.cpp when built without USE_CUDA). Returns false if the GPU path
// is unavailable or the type is unsupported, so callers fall back to CPU.
//
// Weights are uploaded to VRAM once per host pointer (cached) and reused
// across tokens; the activation vector and results are copied per call.
bool sm89_gpu_matvec(uint32_t type, const uint8_t* w, int64_t rows, int64_t cols,
                     const float* x, float* y);

// Batched dense matvec: y_batch[b] = W * x_batch[b], x_batch [B][cols],
// y_batch [B][rows]. Warps are interleaved by row so weight rows fetched
// for one batch element serve the others from L2.
bool sm89_gpu_matvec_batch(uint32_t type, const uint8_t* w, int64_t rows, int64_t cols,
                           const float* x_batch, int64_t n_batch, float* y_batch);

// Grouped expert matvec: computes, for each of n_exp experts,
// y[i] = W_{ids[i]} * x_i where W_e is the rows_per x cols submatrix at
// base + e * expert_stride_bytes. x_stride_elems == 0 means every expert
// shares the same input vector; otherwise expert i reads
// x + i * x_stride_elems. Output layout: y[i * rows_per + r].
// Expert slices go through the LRU VRAM cache; a single kernel launch
// covers all experts. Returns false to fall back to per-expert CPU matvecs.
bool sm89_gpu_experts_matvec(uint32_t type, const uint8_t* base,
                             uint64_t expert_stride_bytes, const int32_t* ids,
                             int64_t n_exp, int64_t rows_per, int64_t cols,
                             const float* x, int64_t x_stride_elems, float* y,
                             bool upload_misses);

// Flattened variant: entry i reads x + (i / group_size) * x_group_stride.
bool sm89_gpu_experts_matvec_flat(uint32_t type, const uint8_t* base,
                                  uint64_t expert_stride_bytes, const int32_t* ids,
                                  int64_t n_exp, int64_t group_size, int64_t rows_per,
                                  int64_t cols, const float* x, int64_t x_group_stride,
                                  float* y, bool upload_misses);

// Pin a weight range in VRAM permanently (never evicted; dense-cache path).
// Used for the blk.40 MTP expert slices so draft steps never touch CPU.
bool sm89_gpu_pin_range(const uint8_t* host, uint64_t bytes, uint32_t type);

// Upload one expert slice into the LRU cache (promotion after CPU compute).
// Returns false if it does not fit / GPU unavailable.
bool sm89_gpu_promote_expert(uint32_t type, const uint8_t* slice, uint64_t bytes);

// Total bytes currently held in the device upload cache (diagnostics).
uint64_t sm89_gpu_resident_bytes();
