#pragma once

#include <cstddef>
#include <cstdint>

namespace sm89 {

// Dequantize `n` elements of GGML type `type` from `src` into `dst` (float).
// Supported: F32, F16, BF16, Q8_0, Q4_K, Q5_K. Throws std::runtime_error on
// an unsupported type or a size that is not a multiple of the block size.
void dequantize_row(const void* src, uint32_t type, int64_t n, float* dst);

// Number of bytes one block of `type` occupies and its element count, via
// block_bytes(): elements per block is returned in *elems_per_block.
uint64_t block_bytes(uint32_t type, uint64_t* elems_per_block);

}  // namespace sm89
