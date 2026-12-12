// SM89 Phase 3: CUDA matvec kernels for the dense Q8_0 projections and the
// Q6_K lm_head. One warp per output row; lanes stride elements with step 32
// so weight/activation loads are coalesced. Weights are cached in VRAM by
// host pointer (uploaded once, reused every token); activations/results are
// copied per call on the default stream.
//
// Initially only Q8_0 (type 8) and Q6_K (type 14) are offloaded — together
// ~2.3 GB resident, well within the 6 GB card. Expert types (IQ4_XS/Q5_K)
// stay on CPU until the grouped-expert kernel + hot cache land.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>

#include "sm89/gpu.hpp"

namespace {

#define GPU_CHECK(expr)                                                     \
    do {                                                                    \
        cudaError_t err_ = (expr);                                          \
        if (err_ != cudaSuccess) {                                          \
            std::fprintf(stderr, "sm89-gpu: %s failed: %s\n", #expr,       \
                         cudaGetErrorString(err_));                         \
            return false;                                                   \
        }                                                                   \
    } while (0)

inline __device__ float f16_to_f32_dev(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t bits = 0;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            uint32_t mant = m;
            int shift = 113;
            while ((mant & 0x400u) == 0) { mant <<= 1; --shift; }
            bits = s | ((uint32_t)shift << 23) | ((mant & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}

__device__ inline float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// y[b*rows+row] = dot(W_row, x_b), Q8_0 packed weights, float activations.
// Warp idx = row*nbatch + b (consecutive warps share a weight row -> L2).
__global__ void matvec_q8_0_kernel(const uint8_t* __restrict__ W,
                                   const float* __restrict__ x,
                                   float* __restrict__ y,
                                   int rows, int cols, int row_bytes, int nbatch) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int row = warp / nbatch;
    const int bb = warp - row * nbatch;
    if (row >= rows) return;
    const float* xi = x + (size_t)bb * cols;
    const uint8_t* wrow = W + (size_t)row * row_bytes;
    float acc = 0.0f;
    const int nb = cols >> 5;
#pragma unroll 4
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + (size_t)b * 34;
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        const int8_t q = __ldcs(((const int8_t*)blk) + 2 + lane);
        acc = fmaf(d * (float)q, __ldg(xi + b * 32 + lane), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[(size_t)bb * rows + row] = acc;
}

// Large-batch Q8_0: one warp per row, weight bytes loaded once per block
// into registers and reused for every batch element (prefill B=64).
template <int NB>
__global__ void matvec_q8_0_loopb_kernel(const uint8_t* __restrict__ W,
                                         const float* __restrict__ x,
                                         float* __restrict__ y,
                                         int rows, int cols, int row_bytes) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp >= rows) return;
    const uint8_t* wrow = W + (size_t)warp * row_bytes;
    float acc[NB];
    #pragma unroll
    for (int bb = 0; bb < NB; ++bb) acc[bb] = 0.0f;
    const int nb = cols >> 5;
#pragma unroll 4
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + (size_t)b * 34;
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        const int8_t q = __ldcs(((const int8_t*)blk) + 2 + lane);
        const float dq = d * (float)q;
        #pragma unroll
        for (int bb = 0; bb < NB; ++bb)
            acc[bb] = fmaf(dq, __ldg(x + (size_t)bb * cols + b * 32 + lane), acc[bb]);
    }
    #pragma unroll
    for (int bb = 0; bb < NB; ++bb) {
        float v = warp_reduce_sum(acc[bb]);
        if (lane == 0) y[(size_t)bb * rows + warp] = v;
    }
}

// Large-batch Q6_K: one warp per row; per 256-block the lane's 8 decoded
// values are computed once and reused across the batch.
template <int NB>
__global__ void matvec_q6_k_loopb_kernel(const uint8_t* __restrict__ W,
                                         const float* __restrict__ x,
                                         float* __restrict__ y,
                                         int rows, int cols, int row_bytes) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp >= rows) return;
    const uint8_t* wrow = W + (size_t)warp * row_bytes;
    float acc[NB];
    #pragma unroll
    for (int bb = 0; bb < NB; ++bb) acc[bb] = 0.0f;
    const int nb = cols >> 8;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + (size_t)b * 210;
        uint16_t dbits;
        if (lane == 0) __builtin_memcpy(&dbits, blk + 208, 2);
        dbits = (uint16_t)__shfl_sync(0xffffffffu, (int)dbits, 0);
        const float d = f16_to_f32_dev(dbits);
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = (const int8_t*)(blk + 192);
        float val[8];
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int p = it * 32 + lane;
            const int chunk = p >> 5, within = p & 31;
            const int a = chunk >> 2, rem = chunk & 3;
            const int s = rem >> 1, hi = rem & 1;
            const int qlc = (ql[a * 64 + hi * 32 + within] >> (4 * s)) & 0xF;
            const int qhc = (qh[a * 32 + within] >> (2 * (chunk & 3))) & 0x3;
            val[it] = (float) ((qlc | (qhc << 4)) - 32) * (float) sc[p >> 4] * d;
        }
        #pragma unroll
        for (int bb = 0; bb < NB; ++bb) {
            const float* xi = x + (size_t)bb * cols + b * 256;
            float v = acc[bb];
            #pragma unroll
            for (int it = 0; it < 8; ++it) v = fmaf(val[it], __ldg(xi + it * 32 + lane), v);
            acc[bb] = v;
        }
    }
    #pragma unroll
    for (int bb = 0; bb < NB; ++bb) {
        float v = warp_reduce_sum(acc[bb]);
        if (lane == 0) y[(size_t)bb * rows + warp] = v;
    }
}

// Block-per-row Q8_0 for small row counts (e.g. 260x8192): 8 warps share a
// row (256-wide stride), reducing sequential latency vs warp-per-row.
__global__ void matvec_q8_0_block_kernel(const uint8_t* __restrict__ W,
                                         const float* __restrict__ x,
                                         float* __restrict__ y,
                                         int rows, int cols, int row_bytes, int nbatch) {
    const int row = blockIdx.x / nbatch;
    const int bb = blockIdx.x - row * nbatch;
    if (row >= rows) return;
    const float* xi = x + (size_t)bb * cols;
    const uint8_t* Wrow = W + (size_t)row * row_bytes;
    float acc = 0.0f;
    for (int e = threadIdx.x; e < cols; e += (int)blockDim.x) {
        const int blk = e >> 5;
        const uint8_t* bp = Wrow + (size_t)blk * 34;
        const float d = __half2float(*reinterpret_cast<const __half*>(bp));
        const int8_t q = __ldcs(((const int8_t*)bp) + 2 + (e & 31));
        acc = fmaf(d * (float)q, __ldg(xi + e), acc);
    }
    __shared__ float red[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    acc = warp_reduce_sum(acc);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? red[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) y[(size_t)bb * rows + row] = v;
    }
}

// y[b*rows+row] = dot(W_row, x_b), Q6_K packed weights, float activations.
__global__ void matvec_q6_k_kernel(const uint8_t* __restrict__ W,
                                   const float* __restrict__ x,
                                   float* __restrict__ y,
                                   int rows, int cols, int row_bytes, int nbatch) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int row = warp / nbatch;
    const int bb = warp - row * nbatch;
    if (row >= rows) return;
    const float* xi = x + (size_t)bb * cols;
    const uint8_t* wrow = W + (size_t)row * row_bytes;
    float acc = 0.0f;
    const int nb = cols >> 8;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + (size_t)b * 210;
        uint16_t dbits;
        if (lane == 0) __builtin_memcpy(&dbits, blk + 208, 2);
        dbits = (uint16_t)__shfl_sync(0xffffffffu, (int)dbits, 0);
        const float d = f16_to_f32_dev(dbits);
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = (const int8_t*)(blk + 192);
        // 256 elements per block = 8 lane-strided iterations of 32.
        for (int it = 0; it < 8; ++it) {
            const int p = it * 32 + lane;
            const int chunk = p >> 5, within = p & 31;
            const int a = chunk >> 2, rem = chunk & 3;
            const int s = rem >> 1, hi = rem & 1;
            const int qlc = (ql[a * 64 + hi * 32 + within] >> (4 * s)) & 0xF;
            const int qhc = (qh[a * 32 + within] >> (2 * (chunk & 3))) & 0x3;
            const float val = (float)((qlc | (qhc << 4)) - 32) * (float)sc[p >> 4] * d;
            acc += val * xi[b * 256 + p];
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[(size_t)bb * rows + row] = acc;
}

// Tall Q6_K matvec (lm_head): lane owns 8 consecutive elems (one 16-elem
// sub-block scale), packed uint64 loads for ql/qh, scale applied once per
// lane-chunk. Different summation order than matvec_q6_k_kernel (env-gated
// SM89_LMHEAD_FAST); nbatch must be 1.
__global__ void matvec_q6_k_fast_kernel(const uint8_t* __restrict__ W,
                                        const float* __restrict__ x,
                                        float* __restrict__ y,
                                        int rows, int cols, int row_bytes) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int row = warp;
    if (row >= rows) return;
    const uint8_t* wrow = W + (size_t) row * row_bytes;
    const int chunk = lane >> 2;          // 32-elem chunk index 0..7
    const int a = chunk >> 2;
    const int hi = chunk & 1;
    const int s = (chunk >> 1) & 1;
    const int within8 = (lane & 3) * 8;
    float acc = 0.0f;
    const int nb = cols >> 8;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + (size_t) b * 210;
        uint16_t dbits;
        __builtin_memcpy(&dbits, blk + 208, 2);
        const float d = f16_to_f32_dev(dbits);
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = (const int8_t*) (blk + 192);
        uint64_t ql64, qh64;
        __builtin_memcpy(&ql64, ql + a * 64 + hi * 32 + within8, 8);
        __builtin_memcpy(&qh64, qh + a * 32 + within8, 8);
        const int sh = 2 * (chunk & 3);
        float sub = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            uint32_t byte = (uint32_t) (ql64 >> (8 * e)) & 0xFFu;
            int qlc = s ? (int) (byte >> 4) : (int) (byte & 0xF);
            const int qhc = (int) (((qh64 >> (8 * e)) & 0xFFu) >> sh) & 0x3;
            const float cv = (float) ((qlc | (qhc << 4)) - 32);
            sub = fmaf(cv, x[b * 256 + lane * 8 + e], sub);
        }
        acc += sub * ((float) sc[lane >> 1] * d);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

// DP4A Q6_K matvec (lm_head): activations pre-quantized to Q8_K by
// quantize_q8k_kernel (qbuf/abuf/bsumbuf); weights unpacked to epi8 packs
// of 4, __dp4a dots, per-sub-block (16 elems) int8 scales. Different
// rounding than the float kernels (env-gated SM89_LMHEAD_DP4A); nbatch=1.
__global__ void matvec_q6k_dp4a_kernel(const uint8_t* __restrict__ W,
                                       const int8_t* __restrict__ qact,
                                       const float* __restrict__ ascales,
                                       const int16_t* __restrict__ bsums,
                                       float* __restrict__ y,
                                       int rows, int cols, int row_bytes) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int row = warp;
    if (row >= rows) return;
    const uint8_t* wrow = W + (size_t) row * row_bytes;
    const int nb = cols >> 8;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + (size_t) b * 210;
        const float d = f16_to_f32_dev(*reinterpret_cast<const uint16_t*>(blk + 208));
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = (const int8_t*) (blk + 192);
        const int8_t* qa = qact + b * 256;
        const float Ad = ascales[b];
        const int16_t* bs = bsums + (size_t) b * 16;
        // Lane owns 8 consecutive elems (packed loads, as in the fast
        // float kernel): two DP4A packs, one sub-block scale.
        const int chunk32 = lane >> 2;
        const int a = chunk32 >> 2;
        const int hi = chunk32 & 1;
        const int s = (chunk32 >> 1) & 1;
        const int within8 = (lane & 3) * 8;
        uint64_t ql64, qh64;
        __builtin_memcpy(&ql64, ql + a * 64 + hi * 32 + within8, 8);
        __builtin_memcpy(&qh64, qh + a * 32 + within8, 8);
        const int sh = 2 * (chunk32 & 3);
        uint32_t wpack_lo = 0, wpack_hi = 0;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            uint32_t byte = (uint32_t) (ql64 >> (8 * e)) & 0xFFu;
            const int qlc = s ? (int) (byte >> 4) : (int) (byte & 0xF);
            const int qhc = (int) (((qh64 >> (8 * e)) & 0xFFu) >> sh) & 0x3;
            const uint32_t qv = (uint32_t) (qlc | (qhc << 4));
            if (e < 4) wpack_lo |= qv << (8 * e);
            else wpack_hi |= qv << (8 * (e - 4));
        }
        uint32_t ap_lo, ap_hi;
        __builtin_memcpy(&ap_lo, qa + lane * 8, 4);
        __builtin_memcpy(&ap_hi, qa + lane * 8 + 4, 4);
        const int32_t seg_dot = __dp4a((int) wpack_lo, (int) ap_lo, 0) +
                                __dp4a((int) wpack_hi, (int) ap_hi, 0);
        const float acc_sc = (float) ((int32_t) sc[lane >> 1] * seg_dot);
        int32_t sum_bsum = 0;
        #pragma unroll
        for (int sub = 0; sub < 16; ++sub) sum_bsum += (int32_t) sc[sub] * (int32_t) bs[sub];
        const float total_sc = warp_reduce_sum(acc_sc);
        if (lane == 0)
            acc += Ad * d * (total_sc - 32.0f * (float) sum_bsum);
    }
    if (lane == 0) y[row] = acc;
}

__device__ const float k_iq_cv[16] = {-127.0f, -104.0f, -83.0f, -65.0f,
                                      -49.0f,  -35.0f,  -22.0f,  -10.0f,
                                      1.0f,    13.0f,   25.0f,   38.0f,
                                      53.0f,   69.0f,   89.0f,   113.0f};

// y[row] = dot(W_row, x), IQ4_XS packed weights, float activations.
__global__ void matvec_iq4_xs_kernel(const uint8_t* __restrict__ W,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     int rows, int cols, int row_bytes) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp >= rows) return;
    __shared__ float cvtab[16];
    if (threadIdx.x < 16) cvtab[threadIdx.x] = k_iq_cv[threadIdx.x];
    __syncthreads();
    const uint8_t* row = W + (size_t)warp * row_bytes;
    float acc = 0.0f;
    const int nb = cols >> 8;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t)b * 136;
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        uint16_t sh;
        __builtin_memcpy(&sh, blk + 2, 2);
        const uint8_t* sl = blk + 4;
        const uint8_t* qs = blk + 8;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int g = it;  // p = it*32+lane: group is uniform per iteration
            const int sc6 = (int)(((sl[g / 2] >> (4 * (g % 2))) & 0xF) | (((sh >> (2 * g)) & 0x3) << 4));
            const float scale = d * (float)(sc6 - 32);
            const uint8_t byte = qs[g * 16 + (lane & 15)];
            const int nib = (lane < 16) ? (byte & 0xF) : (byte >> 4);
            const float cv = cvtab[nib];
            acc = fmaf(scale * cv, __ldg(x + b * 256 + it * 32 + lane), acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[warp] = acc;
}

__device__ inline void scale_min_k4_dev(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// y[b*rows+row] = dot(W_row, x_b), Q4_K (with_qh=false) / Q5_K (with_qh=true).
__global__ void matvec_qk_kernel(const uint8_t* __restrict__ W,
                                 const float* __restrict__ x,
                                 float* __restrict__ y,
                                 int rows, int cols, int row_bytes,
                                 int block_bytes, int with_qh, int nbatch) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int row = warp / nbatch;
    const int bb = warp - row * nbatch;
    if (row >= rows) return;
    const float* xi = x + (size_t)bb * cols;
    const uint8_t* wrow = W + (size_t)row * row_bytes;
    float acc = 0.0f;
    const int nb = cols >> 8;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + (size_t)b * block_bytes;
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        const float min = __half2float(*reinterpret_cast<const __half*>(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + (with_qh ? 48 : 16);
        {
            // Chunked: lane owns 8 consecutive elems [lane*8, +8) of the block.
            const int seg = lane >> 2;
            const int grp = seg >> 1;
            const int half = seg & 1;
            uint8_t sc, m;
            scale_min_k4_dev(seg, scales, sc, m);
            const float scv = d * (float)sc;
            const float mnv = min * (float)m;
            uint64_t packed;
            __builtin_memcpy(&packed, ql + grp * 32 + (lane & 3) * 8, 8);
            uint64_t qh64 = 0;
            if (with_qh) __builtin_memcpy(&qh64, qh + (lane & 3) * 8, 8);
            const float* xseg = xi + b * 256 + lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t byte = (uint32_t) (packed >> (8 * i)) & 0xFFu;
                int qv = half ? (int) (byte >> 4) : (int) (byte & 0xF);
                if (with_qh) {
                    const int bit = (int) ((qh64 >> (8 * i)) >> (2 * grp + half)) & 1;
                    qv += bit ? 16 : 0;
                }
                acc = fmaf(scv * (float) qv - mnv, __ldg(xseg + i), acc);
            }
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[(size_t)bb * rows + row] = acc;
}

// ---- DP4A grouped experts (Q4_K/Q5_K): Q8_K activations quantized on GPU,
// weights unpacked to epi8 in registers, __dp4a integer dots. Numerics match
// the CPU maddubs path (integer-exact segment sums, same float finish). ----

// Per (x-row, 256-block): amax-magnitude scale (signed max element, like the
// CPU quantize_q8k), int8 activations, per-16 bsums, float scales.
__global__ void quantize_q8k_kernel(const float* __restrict__ x, int8_t* __restrict__ qact,
                                    float* __restrict__ scales, int16_t* __restrict__ bsums,
                                    int cols, int nblocks) {
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int grp = blk / nblocks;
    const int sub = blk - grp * nblocks;
    const float* row = x + (size_t) grp * cols + sub * 256;
    __shared__ float xv[256];
    __shared__ int8_t qv[256];
    __shared__ float red[8];
    __shared__ float redv[8];
    const float v = row[tid];
    xv[tid] = v;
    // block max |v| and its signed value: warp reduce, then warp 0 over 8 partials
    float av = fabsf(v);
    float sv = v;
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_down_sync(0xffffffffu, av, off);
        const float ov = __shfl_down_sync(0xffffffffu, sv, off);
        if (o > av) {
            av = o;
            sv = ov;
        }
    }
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) {
        red[warp] = av;
        redv[warp] = sv;
    }
    __syncthreads();
    if (tid == 0) {
        float best = red[0], bestv = redv[0];
        for (int g = 1; g < 8; ++g) {
            if (red[g] > best) {
                best = red[g];
                bestv = redv[g];
            }
        }
        redv[0] = bestv;
    }
    __syncthreads();
    const float mx = redv[0];
    const float iscale = (mx == 0.0f) ? 0.0f : -127.0f / mx;
    int q = 0;
    if (iscale != 0.0f) {
        q = (int) lrintf(xv[tid] * iscale);
        q = max(-127, min(127, q));
    }
    qv[tid] = (int8_t) q;
    if (tid == 0) scales[blk] = iscale == 0.0f ? 0.0f : 1.0f / iscale;
    __syncthreads();
    if (tid < 16) {
        int s = 0;
        for (int i = 0; i < 16; ++i) s += qv[tid * 16 + i];
        bsums[(size_t) blk * 16 + tid] = (int16_t) s;
    }
    // store quantized acts: blk index here is (xrow * nblocks + block)
    qact[(size_t) blk * 256 + tid] = (int8_t) q;
}

template <int KIND>
__global__ void matvec_grouped_dp4a_kernel(const uint8_t* const* __restrict__ ptrs,
                                           const int8_t* __restrict__ qact,
                                           const float* __restrict__ ascales,
                                           const int16_t* __restrict__ bsums,
                                           float* __restrict__ y,
                                           int rows_per, int cols, int rb,
                                           int total_rows, int nblocks_row, int x_group,
                                           const int32_t* __restrict__ x_idx) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp >= total_rows) return;
    const int exp = warp / rows_per;
    const int row = warp - exp * rows_per;
    const int grp = x_idx ? x_idx[exp] : (x_group > 0 ? exp / x_group : 0);
    const uint8_t* Wrow = ptrs[exp] + (size_t) row * rb;
    constexpr int kBlockBytes = (KIND == 13) ? 176 : 144;
    float acc = 0.0f;
    const int nb = cols >> 8;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = Wrow + (size_t) b * kBlockBytes;
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        const float min = __half2float(*reinterpret_cast<const __half*>(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + (KIND == 13 ? 48 : 16);
        const int8_t* qa = qact + (size_t) grp * cols + b * 256;
        const float Ad = ascales[grp * nblocks_row + b];
        const int16_t* bs = bsums + ((size_t) grp * nblocks_row + b) * 16;
        float acc_sc = 0.0f;  // exact-integer-valued float partials
        // 64 chunks of 4 elems; lane strides chunks (2 iterations).
        #pragma unroll
        for (int chunk = lane; chunk < 64; chunk += 32) {
            const int seg = chunk >> 3;
            const int wgrp = seg >> 1;
            const int half = seg & 1;
            const int pos4 = (chunk & 7) * 4;
            uint8_t sc, m;
            scale_min_k4_dev(seg, scales, sc, m);
            uint32_t wpack = 0;
            const uint8_t* qbytes = ql + wgrp * 32 + pos4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t byte = qbytes[i];
                uint32_t nib = half ? (byte >> 4) : (byte & 0xF);
                if constexpr (KIND == 13) {
                    const int bit = (qh[pos4 + i] >> (2 * wgrp + half)) & 1;
                    nib += bit ? 16u : 0u;
                }
                wpack |= nib << (8 * i);
            }
            uint32_t apack;
            __builtin_memcpy(&apack, qa + chunk * 4, 4);
            const int32_t seg_dot = __dp4a((int) wpack, (int) apack, 0);
            acc_sc += (float) ((int32_t) sc * seg_dot);
        }
        float sum_m = 0.0f;
        #pragma unroll
        for (int seg = 0; seg < 8; ++seg) {
            uint8_t sc2, m2;
            scale_min_k4_dev(seg, scales, sc2, m2);
            (void) sc2;
            sum_m += (float) m2 * (float) (bs[seg * 2] + bs[seg * 2 + 1]);
        }
        const float total_sc = warp_reduce_sum(acc_sc);
        if (lane == 0) acc += Ad * (d * total_sc - min * sum_m);
    }
    if (lane == 0) y[(size_t) exp * rows_per + row] = acc;
}

__device__ inline float iq_cv_dev(int nib) {
    switch (nib) {
        case 0: return -127.0f; case 1: return -104.0f;
        case 2: return -83.0f;  case 3: return -65.0f;
        case 4: return -49.0f;  case 5: return -35.0f;
        case 6: return -22.0f;  case 7: return -10.0f;
        case 8: return 1.0f;    case 9: return 13.0f;
        case 10: return 25.0f;  case 11: return 38.0f;
        case 12: return 53.0f;  case 13: return 69.0f;
        case 14: return 89.0f;  default: return 113.0f;
    }
}

// Grouped expert matvec: one warp per (expert, row). KIND: 23=IQ4_XS,
// 13=Q5_K, 12=Q4_K. ptrs[i] is the device pointer of expert i's slice.
template <int KIND>
__global__ void matvec_grouped_kernel(const uint8_t* const* __restrict__ ptrs,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      int rows_per, int cols, int rb,
                                      int total_rows, int x_stride_elems, int x_group,
                                      const int32_t* __restrict__ x_idx) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp >= total_rows) return;
    const int exp = warp / rows_per;
    const int row = warp - exp * rows_per;
    const uint8_t* Wrow = ptrs[exp] + (size_t)row * rb;
    const int xg = x_idx ? x_idx[exp] : exp / x_group;
    const float* xi = x + (x_stride_elems ? (size_t)xg * x_stride_elems : 0);
    float acc = 0.0f;
    const int nb = cols >> 8;
    if constexpr (KIND == 23) {
        __shared__ float cvtab[16];
        if (threadIdx.x < 16) cvtab[threadIdx.x] = k_iq_cv[threadIdx.x];
        __syncthreads();
        // Chunked: lane owns 8 consecutive elems of each 256-block.
        // Software-pipelined: next block's packed load issued while the
        // current block computes (kernels are memory-latency bound).
        const int g = lane >> 2;
        const int within = (lane & 3) * 8;
        const bool hi = within >= 16;
        auto load_block = [&](int b, uint64_t& packed, float& scale) {
            const uint8_t* blk = Wrow + (size_t) b * 136;
            const float d = __half2float(*reinterpret_cast<const __half*>(blk));
            uint16_t sh;
            __builtin_memcpy(&sh, blk + 2, 2);
            const uint8_t* sl = blk + 4;
            const uint8_t* qs = blk + 8;
            const int sc6 = (int)(((sl[g / 2] >> (4 * (g % 2))) & 0xF) |
                                  (((sh >> (2 * g)) & 0x3) << 4));
            scale = d * (float) (sc6 - 32);
            packed = __ldcs((const uint64_t*) (qs + g * 16 + (hi ? within - 16 : within)));
        };
        uint64_t packed = 0;
        float scale = 0.0f;
        if (nb > 0) load_block(0, packed, scale);
        for (int b = 0; b < nb; ++b) {
            uint64_t packed_next = 0;
            float scale_next = 0.0f;
            if (b + 1 < nb) load_block(b + 1, packed_next, scale_next);
            const float* xseg = xi + b * 256 + lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t byte = (uint32_t) (packed >> (8 * i)) & 0xFFu;
                const int nib = hi ? (int) (byte >> 4) : (int) (byte & 0xF);
                acc = fmaf(scale * cvtab[nib], __ldg(xseg + i), acc);
            }
            packed = packed_next;
            scale = scale_next;
        }
    } else {
        constexpr int kBlockBytes = (KIND == 13) ? 176 : 144;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = Wrow + (size_t)b * kBlockBytes;
            const float d = __half2float(*reinterpret_cast<const __half*>(blk));
            const float min = __half2float(*reinterpret_cast<const __half*>(blk + 2));
            const uint8_t* scales = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + (KIND == 13 ? 48 : 16);
            {
                const int seg = lane >> 2;
                const int grp = seg >> 1;
                const int half = seg & 1;
                uint8_t sc, m;
                scale_min_k4_dev(seg, scales, sc, m);
                const float scv = d * (float) sc;
                const float mnv = min * (float) m;
                uint64_t packed = __ldcs((const uint64_t*) (ql + grp * 32 + (lane & 3) * 8));
                uint64_t qh64 = 0;
                if constexpr (KIND == 13)
                    qh64 = __ldcs((const uint64_t*) (qh + (lane & 3) * 8));
                const float* xseg = xi + b * 256 + lane * 8;
                // Sub-accumulate qv*x over the lane's 8 elems; scales are
                // applied once per chunk (scv*sub - mnv*sum(x_chunk)).
                // Warp-summing lane partials yields the segment totals.
                float sub = 0.0f, xsum = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t byte = (uint32_t) (packed >> (8 * i)) & 0xFFu;
                    int qv = half ? (int) (byte >> 4) : (int) (byte & 0xF);
                    if constexpr (KIND == 13) {
                        const int bit = (int) ((qh64 >> (8 * i)) >> (2 * grp + half)) & 1;
                        qv += bit ? 16 : 0;
                    }
                    const float xv = __ldg(xseg + i);
                    sub = fmaf((float) qv, xv, sub);
                    xsum += xv;
                }
                acc += scv * sub - mnv * xsum;
            }
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[warp] = acc;
}

int row_bytes_for(uint32_t type, int64_t cols) {
    switch (type) {
        case 8: return (int)(34 * (cols / 32));    // Q8_0
        case 12: return (int)(144 * (cols / 256)); // Q4_K
        case 13: return (int)(176 * (cols / 256)); // Q5_K
        case 14: return (int)(210 * (cols / 256)); // Q6_K
        case 23: return (int)(136 * (cols / 256)); // IQ4_XS
        default: return 0;
    }
}

struct GpuState {
    struct Entry {
        void* dev = nullptr;
        size_t bytes = 0;
        uint32_t type = 0;
        uint64_t fp = 0;     // content fingerprint (first/last 64B) — guards ptr+size aliasing after free/realloc
        uint64_t last = 0;   // LRU tick (expert entries only are evictable)
        bool expert = false;
    };
    std::unordered_map<const void*, Entry> uploads;  // host ptr -> device entry
    uint64_t resident = 0;
    uint64_t expert_resident = 0;
    size_t expert_cap = 0;   // bytes; 0 = parsed lazily
    uint64_t tick = 0;
    uint64_t expert_hits = 0, expert_misses = 0;
    void* xbuf = nullptr;
    size_t xcap = 0;
    void* ybuf = nullptr;
    size_t ycap = 0;
    void* pbuf = nullptr;   // device array of expert weight pointers
    size_t pcap = 0;
    // GPU-resident KV (Q8_0 blocks), one entry per trunk layer index.
    struct KvLayer {
        void* k = nullptr;
        void* v = nullptr;
        int64_t cap_cells = 0;
    };
    std::vector<KvLayer> kv;
    void* selbuf = nullptr;
    size_t selcap = 0;
    void* cntbuf = nullptr;
    size_t cntcap = 0;
    void* xidxbuf = nullptr;
    size_t xidxcap = 0;
    cudaStream_t stream = nullptr;  // dedicated (blocking) stream for graphed segments
    std::unordered_map<uint64_t, cudaGraphExec_t> graphs;
    std::unordered_map<uint64_t, int> graph_warm;
    void* q81buf = nullptr;  // MMVQ q8_1 quantized activations
    size_t q81cap = 0;
    void* qbuf = nullptr;    // DP4A quantized activations (int8)
    size_t qcap = 0;
    void* abuf = nullptr;    // DP4A activation scales (float)
    size_t acap = 0;
    void* bsumbuf = nullptr;  // DP4A bsums (int16)
    size_t bsumcap = 0;
    bool split_pending = false;
    int64_t split_nsub = 0, split_rows = 0;
    // GPU-resident SSM delta state per layer (SM89_GPU_SSM).
    void* ssm_dev[256] = {};  // [0,128) real state, [128,256) verify scratch
    size_t ssm_elems[256] = {};
    void* auxbuf = nullptr;  // packed delta-step inputs
    size_t auxcap = 0;
    void* ssmp_qkv = nullptr; size_t ssmp_qkvcap = 0;
    void* ssmp_cw = nullptr;  size_t ssmp_cwcap = 0;
    void* ssmp_hist = nullptr; size_t ssmp_histcap = 0;
    void* ssmp_co = nullptr;  size_t ssmp_cocap = 0;
    void* ssmp_qe = nullptr;  size_t ssmp_qecap = 0;
    void* ssmp_ke = nullptr;  size_t ssmp_kecap = 0;
    void* ssmp_vo = nullptr;  size_t ssmp_vocap = 0;
    void* mmq_gu = nullptr;   size_t mmq_gucap = 0;    // gathered gate+up group buffer
    void* mmq_d = nullptr;    size_t mmq_dcap = 0;     // gathered down group buffer
    void* mmq_xq = nullptr;   size_t mmq_xqcap = 0;    // q8_1 activations (sorted)
    void* mmq_xq2 = nullptr;  size_t mmq_xq2cap = 0;   // q8_1 activations (down)
    void* mmq_bnd = nullptr;  size_t mmq_bndcap = 0;   // expert bounds (device)
    void* mmq_ids = nullptr;  size_t mmq_idscap = 0;   // sorted token rows (device)
    void* mmq_iota = nullptr; size_t mmq_iotacap = 0;  // identity dst map (device)
    void* mmq_guout = nullptr; size_t mmq_guoutcap = 0;  // gate+up products
    void* mmq_dout = nullptr;  size_t mmq_doutcap = 0;   // down products
    // Pinned staging ring for MMQ group gathers (2 slots, event-guarded).
    void* mmq_pin[2] = {nullptr, nullptr};
    size_t mmq_pincap[2] = {0, 0};
    cudaEvent_t mmq_pinev[2] = {nullptr, nullptr};
    void* ch_g = nullptr;   size_t ch_gcap = 0;  // expert-chain gate acts
    void* ch_u = nullptr;   size_t ch_ucap = 0;  // expert-chain up acts
    // hc_read chain device buffers.
    void* hc_xn = nullptr;  size_t hc_xncap = 0;
    void* hc_lo = nullptr;  size_t hc_locap = 0;
    void* hc_up = nullptr;  size_t hc_upcap = 0;
    void* hc_out = nullptr; size_t hc_outcap = 0;
    // Pinned host staging for activations/results: pageable cudaMemcpyAsync
    // of a few KB is effectively synchronous staging (~10-20us); pinned
    // copies are true async DMA (~1-2us). Grown on demand.
    void* pxbuf = nullptr;
    size_t pxcap = 0;
    void* pybuf = nullptr;
    size_t pycap = 0;
    bool init = false;
    bool ok = false;
};

size_t expert_cap_bytes() {
    static size_t cap = [] {
        const char* e = std::getenv("SM89_GPU_EXPERT_MB");
        uint64_t mb = e ? (uint64_t)std::strtoull(e, nullptr, 10) : 2304;
        return (size_t)(mb * 1024ull * 1024ull);
    }();
    return cap;
}

// Evict the least-recently-used expert entry. Returns false if none left.
bool evict_lru_expert(GpuState& st) {
    auto victim = st.uploads.end();
    for (auto i = st.uploads.begin(); i != st.uploads.end(); ++i) {
        if (!i->second.expert) continue;
        if (victim == st.uploads.end() || i->second.last < victim->second.last)
            victim = i;
    }
    if (victim == st.uploads.end()) return false;
    cudaFree(victim->second.dev);
    st.resident -= victim->second.bytes;
    st.expert_resident -= victim->second.bytes;
    st.uploads.erase(victim);
    return true;
}

GpuState& state() {
    static GpuState st;
    if (!st.init) {
        st.init = true;
        cudaError_t err = cudaSetDevice(0);
        st.ok = (err == cudaSuccess);
        if (!st.ok) {
            std::fprintf(stderr, "sm89-gpu: cudaSetDevice failed: %s\n", cudaGetErrorString(err));
        } else if (cudaStreamCreate(&st.stream) != cudaSuccess) {
            std::fprintf(stderr, "sm89-gpu: stream create failed; graphs disabled\n");
            st.stream = nullptr;
        }
    }
    return st;
}

// A captured graph embeds raw buffer pointers; reallocating any
// staging buffer could free memory a graph still references. Destroy
// all graphs (warmup restarts) whenever a buffer grows.
static void invalidate_graphs(GpuState& st) {
    if (st.graphs.empty()) return;
    for (auto& kv : st.graphs) cudaGraphExecDestroy(kv.second);
    st.graphs.clear();
    st.graph_warm.clear();
}

bool ensure_buffer(void** buf, size_t* cap, size_t need) {
    if (*cap >= need) return true;
    void* nb = nullptr;
    if (cudaMalloc(&nb, need) != cudaSuccess) return false;
    invalidate_graphs(state());
    if (*buf) cudaFree(*buf);
    *buf = nb;
    *cap = need;
    return true;
}

bool ensure_pinned(void** buf, size_t* cap, size_t need) {
    if (*cap >= need) return true;
    void* nb = nullptr;
    if (cudaHostAlloc(&nb, need, cudaHostAllocDefault) != cudaSuccess) return false;
    invalidate_graphs(state());
    if (*buf) cudaFreeHost(*buf);
    *buf = nb;
    *cap = need;
    return true;
}

uint64_t content_fingerprint(const uint8_t* p, size_t bytes) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const uint8_t* q, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            h ^= q[i];
            h *= 1099511628211ull;
        }
    };
    const size_t head = bytes < 64 ? bytes : 64;
    mix(p, head);
    if (bytes > 64) mix(p + bytes - 64, 64);
    return h ^ (uint64_t) bytes;
}

bool upload(const void* host, size_t bytes, uint32_t type, bool expert, void** dev_out) {
    GpuState& st = state();
    const uint64_t fp = content_fingerprint((const uint8_t*)host, bytes);
    auto it = st.uploads.find(host);
    if (it != st.uploads.end()) {
        // Host buffers can be freed and reallocated at the same address
        // (tests/benchmarks); a (type, bytes, fingerprint) mismatch means
        // stale data from a previous occupant of this address.
        if (it->second.bytes == bytes && it->second.type == type && it->second.fp == fp) {
            it->second.last = ++st.tick;
            if (it->second.expert) ++st.expert_hits;
            *dev_out = it->second.dev;
            return true;
        }
        cudaFree(it->second.dev);
        st.resident -= it->second.bytes;
        if (it->second.expert) st.expert_resident -= it->second.bytes;
        st.uploads.erase(it);
    }
    if (expert) {
        ++st.expert_misses;
        // Budget experts against total VRAM minus dense-resident uploads
        // and a reserve (KV growth + MMQ workspace): on a 6GB card the
        // flat 2304MiB cap plus ~2.9GB dense left <700MiB, starving MMQ
        // workspace allocations in long-lived server processes.
        size_t cap = expert_cap_bytes();
        static const size_t total_vram = [] {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) return total_b;
            return (size_t) 0;
        }();
        static const size_t reserve_bytes = [] {
            const char* e = std::getenv("SM89_GPU_RESERVE_MB");
            const uint64_t mb = e ? (uint64_t) std::strtoull(e, nullptr, 10) : 1536;
            return (size_t) (mb * 1024ull * 1024ull);
        }();
        if (total_vram > 0) {
            const size_t dense =
                st.resident >= st.expert_resident ? st.resident - st.expert_resident : 0;
            const size_t room =
                total_vram > dense + reserve_bytes ? total_vram - dense - reserve_bytes : 0;
            cap = std::min(cap, room);
        }
        // Evict least-recently-used expert entries until the new one fits.
        while (st.expert_resident + bytes > cap) {
            if (!evict_lru_expert(st)) break;
        }
        if (st.expert_resident + bytes > cap) return false;  // too big: CPU fallback
    }
    void* dev = nullptr;
    cudaError_t merr = cudaMalloc(&dev, bytes);
    if (merr != cudaSuccess && expert) {
        // Fragmentation / other allocations: evict and retry once or twice.
        for (int attempt = 0; attempt < 4 && merr != cudaSuccess; ++attempt) {
            if (!evict_lru_expert(st)) break;
            merr = cudaMalloc(&dev, bytes);
        }
    }
    if (merr != cudaSuccess) {
        std::fprintf(stderr, "sm89-gpu: cudaMalloc(%zu) failed: %s\n", bytes,
                     cudaGetErrorString(merr));
        return false;
    }
    GPU_CHECK(cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice));
    GpuState::Entry e;
    e.dev = dev;
    e.bytes = bytes;
    e.type = type;
    e.fp = fp;
    e.last = ++st.tick;
    e.expert = expert;
    st.uploads[host] = e;
    st.resident += bytes;
    if (expert) st.expert_resident += bytes;
    *dev_out = dev;
    return true;
}

}  // namespace

struct ProfEntry {
    uint64_t calls = 0;
    double h2d_ms = 0, kern_ms = 0, d2h_ms = 0, sync_ms = 0, upload_ms = 0;
    uint64_t bytes = 0;
};
ProfEntry g_prof[16];
uint64_t g_prof_rows[16] = {};

void print_profile() {
    GpuState& st = state();
    std::fprintf(stderr,
                 "sm89-gpu experts: hits=%llu misses=%llu resident=%lluMiB expert_resident=%lluMiB\n",
                 (unsigned long long)st.expert_hits, (unsigned long long)st.expert_misses,
                 (unsigned long long)(st.resident >> 20),
                 (unsigned long long)(st.expert_resident >> 20));
    for (int t = 0; t < 16; ++t) {
        if (!g_prof[t].calls) continue;
        std::fprintf(stderr,
                     "sm89-gpu prof type=%d calls=%llu rows=%llu bytes=%llu "
                     "upload=%.1fms h2d=%.1fms kern=%.1fms d2h=%.1fms sync=%.1fms\n",
                     t, (unsigned long long)g_prof[t].calls,
                     (unsigned long long)g_prof_rows[t],
                     (unsigned long long)g_prof[t].bytes, g_prof[t].upload_ms,
                     g_prof[t].h2d_ms, g_prof[t].kern_ms, g_prof[t].d2h_ms,
                     g_prof[t].sync_ms);
    }
}

bool prof_wanted() {
    static const bool v = std::getenv("SM89_GPU_PROFILE") != nullptr;
    return v;
}
void maybe_register_prof() {
    static bool done = false;
    if (prof_wanted() && !done) { done = true; std::atexit(print_profile); }
}

// ---- Multi-column Q8_0 matvec (MMVQ), adapted from Basalt-Ada ----
// Adapted from Basalt-Ada src/kernels/cuda/native_mmvq.cu (MIT,
// Copyright (c) 2026 Jesús Gulfo; itself adapted from llama.cpp
// ggml-cuda, MIT, Copyright (c) 2023-2026 The ggml authors).
// Changes from upstream: PDL calls removed (no-op on sm_89 anyway),
// SmallK=false layout only (cols >= 1024), exact multi-column layout
// (every column bitwise equal to a single-column call).
namespace mmvq_port {

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
struct Q80Block {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4);
static_assert(sizeof(Q80Block) == 34 && alignof(Q80Block) == 2 && offsetof(Q80Block, qs) == 2);

constexpr int WARP = 32;
constexpr int WARPS = 4;
constexpr int Q8K = 32;

__device__ __forceinline__ float warp_sum_xor(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    return x;
}
__device__ __forceinline__ float warp_max_xor(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1)
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset, WARP));
    return x;
}
// q8_1 scale/sum kept finite (Basalt q8_1_finite.hpp, MIT): blocks that
// were finite before are stored bit-for-bit as before.
__device__ __forceinline__ float q81_finite(float v) {
    return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}
__device__ __forceinline__ int8_t q81_quant(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(xi / d);
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}
__device__ __forceinline__ half2 q81_ds(const float d, const float sum) {
    return make_half2(__float2half(q81_finite(d)), __float2half(q81_finite(sum)));
}
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}

__launch_bounds__(256, 1)
__global__ void quantize_q8_1_kernel(const float* __restrict__ x,
                                     Q81Block* __restrict__ y, int n_in) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= n_in) return;  // n_in is a multiple of 32: only whole warps return.
    const float xi = x[i];
    const float amax = warp_max_xor(fabsf(xi));
    const float sum = warp_sum_xor(xi);
    const float d = q81_finite(amax / 127.0f);
    const int8_t q = q81_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q81_ds(d, sum);
}

// Q8_0 weight words and scales, plain or (Stream) cache-streaming.
template<bool Stream> __device__ __forceinline__ int q80_word(const int8_t* qs, int i32) {
    if constexpr (Stream) {
        const auto* x = reinterpret_cast<const unsigned short*>(qs);
        int value = __ldcs(x + 2 * i32);
        value |= __ldcs(x + 2 * i32 + 1) << 16;
        return value;
    } else {
        return load_int_b2(qs, i32);
    }
}
template<bool Stream> __device__ __forceinline__ float q80_scale(const Q80Block* b) {
    if constexpr (Stream) return __half2float(__ldcs(&b->d));
    else return b->d;
}
template<bool Stream> __device__ __forceinline__ float small_q8_dot_s(const Q80Block* __restrict__ w,
                                                                    const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = q80_word<Stream>(w->qs, iqs + i);
        const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
        sumi = __dp4a(v, u, sumi);
    }
    const float d0 = q80_scale<Stream>(w);
    const float d1 = __low2float(x->ds);
    return d0 * d1 * float(sumi);
}

// NCOLS > 1: columns j read x + j * (n_in / 32) and write y + j * n_out,
// each weight block loaded once for all of them; each column's sums are
// the one-column kernel's in the same order (bitwise a one-column call).
template<bool SmallK, bool Stream, int NCOLS>
__device__ __forceinline__ void small_q80_body(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                               float* __restrict__ y, int n_in, int n_out, int bx) {
    static_assert(NCOLS == 1 || !SmallK, "columns take the one-row layout");
    constexpr int Qi = 8;
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / Qi;
    constexpr int NPRE = 3;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * bx;
    const int blocks_per_row = n_in / 32;
    const int x_stride = n_in / 32;
    const int kbx0 = tid / (Qi / 2);
    const int kqs = 2 * (tid % (Qi / 2));
    float d0[ROWS][NPRE];
    int v0[ROWS][NPRE], v1[ROWS][NPRE];
#pragma unroll
    for (int p = 0; p < NPRE; ++p) {
        const int kbx = kbx0 + p * BLOCKS_PER_ITER;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (kbx < blocks_per_row && row0 + i < n_out) {
                const Q80Block* b = w + std::size_t(row0 + i) * blocks_per_row + kbx;
                v0[i][p] = q80_word<Stream>(b->qs, kqs);
                v1[i][p] = q80_word<Stream>(b->qs, kqs + 1);
                d0[i][p] = q80_scale<Stream>(b);
            }
        }
    }
    float tmp[NCOLS][ROWS] = {};
#pragma unroll
    for (int p = 0; p < NPRE; ++p) {
        const int kbx = kbx0 + p * BLOCKS_PER_ITER;
        if (kbx < blocks_per_row) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xj = x + std::size_t(j) * x_stride + kbx;
                const int* u = reinterpret_cast<const int*>(xj->qs);
                const float d1 = __low2float(xj->ds);
#pragma unroll
                for (int i = 0; i < ROWS; ++i) {
                    if (row0 + i < n_out) {
                        int sumi = 0;
                        sumi = __dp4a(v0[i][p], u[kqs], sumi);
                        sumi = __dp4a(v1[i][p], u[kqs + 1], sumi);
                        tmp[j][i] += d0[i][p] * d1 * float(sumi);
                    }
                }
            }
        }
    }
    for (int kbx = kbx0 + NPRE * BLOCKS_PER_ITER; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                if constexpr (NCOLS == 1) {
                    tmp[0][i] += small_q8_dot_s<Stream>(w + block, x + kbx, kqs);
                } else {
                    const int a0 = q80_word<Stream>(w[block].qs, kqs), a1 = q80_word<Stream>(w[block].qs, kqs + 1);
                    const float d = q80_scale<Stream>(w + block);
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const Q81Block* xj = x + std::size_t(j) * x_stride + kbx;
                        const int* u = reinterpret_cast<const int*>(xj->qs);
                        int sumi = 0;
                        sumi = __dp4a(a0, u[kqs], sumi);
                        sumi = __dp4a(a1, u[kqs + 1], sumi);
                        tmp[j][i] += d * __low2float(xj->ds) * float(sumi);
                    }
                }
            }
        }
    }
    __shared__ float partial[WARPS - 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < WARPS - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum_xor(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

template<bool SmallK, bool Stream = false, int NCOLS = 1>
__launch_bounds__(WARPS * WARP, NCOLS > 1 ? 8 : 1)
__global__ void small_q80_kernel(const Q80Block* __restrict__ w,
                                 const Q81Block* __restrict__ x,
                                 float* __restrict__ y, int n_in, int n_out) {
    small_q80_body<SmallK, Stream, NCOLS>(w, x, y, n_in, n_out, int(blockIdx.x));
}

// ---- Q6_K / IQ4_XS multi-column traits + generic multi-body ----
// Same adaptation source/license as the Q8_0 section above (Basalt
// native_mmvq.cu MIT, llama.cpp ggml lineage). Exact layout only
// (NW=WARPS, ROWS=1): every column bitwise equal to a single-column
// call on the same q8_1 bytes.

struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
struct IQ4XSBlock {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
static_assert(sizeof(Q6KBlock) == 210 && alignof(Q6KBlock) == 2 &&
              offsetof(Q6KBlock, qh) == 128 && offsetof(Q6KBlock, scales) == 192 &&
              offsetof(Q6KBlock, d) == 208);
static_assert(sizeof(IQ4XSBlock) == 136 && alignof(IQ4XSBlock) == 2 &&
              offsetof(IQ4XSBlock, scales_h) == 2 && offsetof(IQ4XSBlock, scales_l) == 4 &&
              offsetof(IQ4XSBlock, qs) == 8);

__device__ __align__(4) int8_t iq4nl_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ int2 iq4_table_lookup(int q4) {
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = 0x32103210 | ((q4 & 0x88888888) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

__device__ __forceinline__ float q6_q8_dot_sc(int vl, int vh, const int* __restrict__ u,
                                              const int (&sc)[2], float d,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (__dp4a(vi, u[i], 0) * sc[i]);
    }
    return d * sumf;
}
__device__ __forceinline__ float q6_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                                const int8_t* __restrict__ scales,
                                                float d, const float* __restrict__ d8) {
    const int sc[2] = {scales[0], scales[4]};
    return q6_q8_dot_sc(vl, vh, u, sc, d, d8);
}

struct Q6KTraits {
    using Block = Q6KBlock;
    static constexpr int DIV = 256, T = 32, KBY = 8, BPI = WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return tid % 32; }
    struct W { int vl, vh; float d; const int8_t* scales; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        r.vl = load_int_b2(w->ql, iqs);
        r.vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
        r.scales = w->scales + scale_offset;
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[2];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + 2 * i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + 2 * i].ds);
        }
        return q6_q8_dot_impl(r.vl, r.vh, u, r.scales, r.d, d8);
    }
};
struct IQ4XSTraits {
    using Block = IQ4XSBlock;
    static constexpr int DIV = 256, T = 8, KBY = 8, BPI = 4 * WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return 4 * (tid % 8); }
    struct W { int2 v[4]; int ls; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(reinterpret_cast<const int*>(w->qs)[iqs + j]);
        r.ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) | (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(w->d);
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
            const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
            sumi = __dp4a(r.v[j].x, u0, sumi);
            sumi = __dp4a(r.v[j].y, u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(x[iqs / 4].ds);
        return d * sumi;
    }
};

// Generic exact multi-body: traits load() runs once per (row, block),
// apply() per column. NW warps per block, ROWS rows per block.
template<typename F, int NCOLS, int NW, int ROWS>
__device__ __forceinline__ void mmvq_multi_body(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                                float* __restrict__ y, int n_in, int n_out, int bx) {
    constexpr int BPI = F::BPI * NW / WARPS;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * bx;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    float tmp[NCOLS][ROWS] = {};
    for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * F::KBY;
        const int kqs = F::kqs(tid);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename F::W wv = F::load(w + block, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j)
                    tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[NW - 1 > 0 ? NW - 1 : 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum_xor(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

template<typename F, int NCOLS, int NW, int ROWS>
__launch_bounds__(NW * WARP, (ROWS <= 2 ? 4 : 1))
__global__ void mmvq_multi_kernel(const typename F::Block* __restrict__ w,
                                  const Q81Block* __restrict__ x,
                                  float* __restrict__ y, int n_in, int n_out) {
    mmvq_multi_body<F, NCOLS, NW, ROWS>(w, x, y, n_in, n_out, int(blockIdx.x));
}

}  // namespace mmvq_port

// Host launcher for the generic exact multi-body (Q6_K/IQ4_XS traits).
template<typename F>
static bool launch_mmvq_multi(const void* dev_w, const void* xq, float* y, int cols,
                              int rows, int64_t nbatch) {
    const dim3 threads(32, 4);
    const dim3 blocks((unsigned) rows);
    const auto* w = (const typename F::Block*) dev_w;
    const auto* x = (const mmvq_port::Q81Block*) xq;
    switch (nbatch) {
        case 1: mmvq_port::mmvq_multi_kernel<F, 1, 4, 1><<<blocks, threads>>>(w, x, y, cols, rows); break;
        case 2: mmvq_port::mmvq_multi_kernel<F, 2, 4, 1><<<blocks, threads>>>(w, x, y, cols, rows); break;
        case 3: mmvq_port::mmvq_multi_kernel<F, 3, 4, 1><<<blocks, threads>>>(w, x, y, cols, rows); break;
        case 4: mmvq_port::mmvq_multi_kernel<F, 4, 4, 1><<<blocks, threads>>>(w, x, y, cols, rows); break;
        case 5: mmvq_port::mmvq_multi_kernel<F, 5, 4, 1><<<blocks, threads>>>(w, x, y, cols, rows); break;
        case 6: mmvq_port::mmvq_multi_kernel<F, 6, 4, 1><<<blocks, threads>>>(w, x, y, cols, rows); break;
        case 7: mmvq_port::mmvq_multi_kernel<F, 7, 4, 1><<<blocks, threads>>>(w, x, y, cols, rows); break;
        case 8: mmvq_port::mmvq_multi_kernel<F, 8, 4, 1><<<blocks, threads>>>(w, x, y, cols, rows); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

// ---- CUDA graph segment runner (Basalt GraphRegistry pattern) ----
// Warmup: 2 direct calls grow buffers + upload weights; then capture.
// body() must be sync-free and allocation-free (all ensures/uploads done
// by the wrapper before capture); done() runs after graph sync to copy
// pinned staging out. Any failure falls back to direct execution and
// permanently disables the key.
static bool graphs_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("SM89_GRAPHS");
        return e && e[0] == '1';
    }();
    return on;
}
static uint64_t seg_key_mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}
template<typename BodyFn, typename DoneFn>
static bool run_seg_graph(GpuState& st, uint64_t key, BodyFn&& body, DoneFn&& done) {
    if (!st.stream) return false;
    const cudaStream_t S = st.stream;
    auto it = st.graphs.find(key);
    if (it != st.graphs.end()) {
        if (cudaGraphLaunch(it->second, S) == cudaSuccess &&
            cudaStreamSynchronize(S) == cudaSuccess) {
            done();
            return true;
        }
        cudaGraphExecDestroy(it->second);
        st.graphs.erase(it);
        st.graph_warm[key] = -1000000;
        return false;
    }
    int& warm = st.graph_warm[key];
    if (warm < 2) {
        if (warm >= 0) ++warm;
        return false;
    }
    cudaGraph_t graph = nullptr;
    bool captured = false;
    if (cudaStreamBeginCapture(S, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
        const bool ok = body();
        const cudaError_t e1 = cudaGetLastError();
        const cudaError_t e2 = cudaStreamEndCapture(S, &graph);
        if (ok && e1 == cudaSuccess && e2 == cudaSuccess && graph != nullptr) {
            size_t nodes = 0;
            cudaGraphGetNodes(graph, nullptr, &nodes);
            cudaGraphExec_t exec = nullptr;
            if (nodes > 0 &&
                cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
                cudaGraphDestroy(graph);
                graph = nullptr;
                st.graphs[key] = exec;
                cudaGraphUpload(exec, S);
                if (cudaGraphLaunch(exec, S) == cudaSuccess &&
                    cudaStreamSynchronize(S) == cudaSuccess) {
                    captured = true;
                    if (std::getenv("SM89_GRAPHS_DEBUG"))
                        std::fprintf(stderr, "sm89-graphs: captured key=%llx nodes=%zu\n",
                                     (unsigned long long) key, nodes);
                } else {
                    cudaGraphExecDestroy(exec);
                    st.graphs.erase(key);
                }
            }
        }
        if (graph != nullptr) cudaGraphDestroy(graph);
        if (!captured) {
            (void) cudaGetLastError();
            warm = -1000000;
            if (std::getenv("SM89_GRAPHS_DEBUG"))
                std::fprintf(stderr, "sm89-graphs: capture FAILED key=%llx (direct)\n",
                             (unsigned long long) key);
        }
    }
    if (captured) {
        done();
        return true;
    }
    return false;
}

static bool matvec_gpu_impl(uint32_t type, const uint8_t* w, int64_t rows, int64_t cols,
                            const float* x, float* y, int64_t nbatch) {
    GpuState& st = state();
    if (!st.ok) return false;
    const int rb = row_bytes_for(type, cols);
    if (rb <= 0) return false;
    if (nbatch > 1 && type != 8 && type != 14 && type != 12 && type != 13 &&
        !(type == 23 && nbatch <= 8))
        return false;
    using clk = std::chrono::steady_clock;
    const bool prof = prof_wanted();
    maybe_register_prof();
    ProfEntry& P = g_prof[type & 15];
    const bool expert = (type == 12 || type == 13 || type == 23);
    auto t0 = clk::now();
    void* dev_w = nullptr;
    if (!upload(w, (size_t)rows * rb, type, expert, &dev_w)) return false;
    auto t1 = clk::now();
    if (!ensure_buffer(&st.xbuf, &st.xcap, (size_t)(cols * nbatch) * sizeof(float))) return false;
    if (!ensure_buffer(&st.ybuf, &st.ycap, (size_t)(rows * nbatch) * sizeof(float))) return false;
    const bool use_pin =
        ensure_pinned(&st.pxbuf, &st.pxcap, (size_t)(cols * nbatch) * sizeof(float)) &&
        ensure_pinned(&st.pybuf, &st.pycap, (size_t)(rows * nbatch) * sizeof(float));
    if (use_pin) std::memcpy(st.pxbuf, x, (size_t)(cols * nbatch) * sizeof(float));
    GPU_CHECK(cudaMemcpyAsync(st.xbuf, use_pin ? st.pxbuf : (const void*)x,
                              (size_t)(cols * nbatch) * sizeof(float), cudaMemcpyHostToDevice, 0));
    auto t2 = clk::now();
    const int warps_per_block = 8;
    const int grid = (int)((rows * nbatch + warps_per_block - 1) / warps_per_block);
    bool launched = false;
    if (nbatch >= 16 && (type == 8 || type == 14)) {
        const int grid_row = (int)((rows + warps_per_block - 1) / warps_per_block);
        auto launch_t = [&](auto fn) {
            fn<<<grid_row, warps_per_block * 32>>>((const uint8_t*)dev_w, (const float*)st.xbuf,
                                                   (float*)st.ybuf, (int)rows, (int)cols, rb);
        };
        if (type == 8) {
            switch (nbatch) {
                case 16: launch_t(matvec_q8_0_loopb_kernel<16>); break;
                case 32: launch_t(matvec_q8_0_loopb_kernel<32>); break;
                case 64: launch_t(matvec_q8_0_loopb_kernel<64>); break;
                default: break;
            }
        } else {
            switch (nbatch) {
                case 16: launch_t(matvec_q6_k_loopb_kernel<16>); break;
                case 32: launch_t(matvec_q6_k_loopb_kernel<32>); break;
                case 64: launch_t(matvec_q6_k_loopb_kernel<64>); break;
                default: break;
            }
        }
        launched = (nbatch == 16 || nbatch == 32 || nbatch == 64);
    }
    // MMVQ applicability for types 14/23 (type 8 has its own branch
    // below): verify windows B=2..8, cols>=1024; B=1 only via env.
    const bool mmvq_win = [&] {
        const char* e = std::getenv("SM89_MMVQ");
        if (e && e[0] == '0') return false;
        const char* e1 = std::getenv("SM89_MMVQ_B1");
        return (type == 14 || type == 23) &&
               (nbatch >= 2 || (nbatch == 1 && e1 && e1[0] == '1')) && nbatch <= 8 &&
               cols >= 1024 && cols % 256 == 0;
    }();
    auto mmvq_quantize = [&]() -> bool {
        const size_t qbytes =
            (size_t) nbatch * (size_t) (cols / 32) * sizeof(mmvq_port::Q81Block);
        if (!ensure_buffer(&st.q81buf, &st.q81cap, qbytes)) return false;
        const int n_total = (int) (cols * nbatch);
        mmvq_port::quantize_q8_1_kernel<<<(unsigned) ((n_total + 255) / 256), 256>>>(
            (const float*) st.xbuf, (mmvq_port::Q81Block*) st.q81buf, n_total);
        return cudaGetLastError() == cudaSuccess;
    };
    if (launched) {
        // fall through to copies below
    } else if (type == 8) {
        // MMVQ multi-column (Basalt native_mmvq port): q8_1 activations,
        // weights read once for all columns. Default on for verify
        // windows (2<=B<=8); B=1 stays on float kernels (faster there)
        // unless SM89_MMVQ_B1=1 (row-invariance tests). SM89_MMVQ=0
        // disables entirely. Per-call getenv so tests can toggle.
        bool mmvq_done = false;
        {
            const char* e = std::getenv("SM89_MMVQ");
            const bool mmvq_on = !(e && e[0] == '0');
            const char* e1 = std::getenv("SM89_MMVQ_B1");
            const bool mmvq_b1 = e1 && e1[0] == '1';
            if (mmvq_on && (nbatch >= 2 || (nbatch == 1 && mmvq_b1)) && nbatch <= 8 &&
                cols >= 1024 && cols % 32 == 0) {
                const size_t qbytes =
                    (size_t) nbatch * (size_t) (cols / 32) * sizeof(mmvq_port::Q81Block);
                if (ensure_buffer(&st.q81buf, &st.q81cap, qbytes)) {
                    const int n_total = (int) (cols * nbatch);
                    mmvq_port::quantize_q8_1_kernel<<<(unsigned) ((n_total + 255) / 256), 256>>>(
                        (const float*) st.xbuf, (mmvq_port::Q81Block*) st.q81buf, n_total);
                    const dim3 threads(mmvq_port::WARP, mmvq_port::WARPS);
                    const dim3 blocks((unsigned) rows);
                    const auto* wq = (const mmvq_port::Q80Block*) dev_w;
                    const auto* xq = (const mmvq_port::Q81Block*) st.q81buf;
                    float* yq = (float*) st.ybuf;
                    switch (nbatch) {
                        case 1: mmvq_port::small_q80_kernel<false, false, 1><<<blocks, threads>>>(wq, xq, yq, (int) cols, (int) rows); break;
                        case 2: mmvq_port::small_q80_kernel<false, false, 2><<<blocks, threads>>>(wq, xq, yq, (int) cols, (int) rows); break;
                        case 3: mmvq_port::small_q80_kernel<false, false, 3><<<blocks, threads>>>(wq, xq, yq, (int) cols, (int) rows); break;
                        case 4: mmvq_port::small_q80_kernel<false, false, 4><<<blocks, threads>>>(wq, xq, yq, (int) cols, (int) rows); break;
                        case 5: mmvq_port::small_q80_kernel<false, false, 5><<<blocks, threads>>>(wq, xq, yq, (int) cols, (int) rows); break;
                        case 6: mmvq_port::small_q80_kernel<false, false, 6><<<blocks, threads>>>(wq, xq, yq, (int) cols, (int) rows); break;
                        case 7: mmvq_port::small_q80_kernel<false, false, 7><<<blocks, threads>>>(wq, xq, yq, (int) cols, (int) rows); break;
                        default: mmvq_port::small_q80_kernel<false, false, 8><<<blocks, threads>>>(wq, xq, yq, (int) cols, (int) rows); break;
                    }
                    mmvq_done = cudaGetLastError() == cudaSuccess;
                }
            }
        }
        if (mmvq_done) {
            // fall through to copies below
        } else if (rows < 2048) {
            matvec_q8_0_block_kernel<<<(int)(rows * nbatch), 256>>>(
                (const uint8_t*)dev_w, (const float*)st.xbuf, (float*)st.ybuf,
                (int)rows, (int)cols, rb, (int)nbatch);
        } else {
            matvec_q8_0_kernel<<<grid, warps_per_block * 32>>>(
                (const uint8_t*)dev_w, (const float*)st.xbuf, (float*)st.ybuf,
                (int)rows, (int)cols, rb, (int)nbatch);
        }
    } else if (type == 14) {
        bool mmvq14 = false;
        if (mmvq_win && mmvq_quantize())
            mmvq14 = launch_mmvq_multi<mmvq_port::Q6KTraits>(
                dev_w, st.q81buf, (float*) st.ybuf, (int) cols, (int) rows, nbatch);
        if (!mmvq14) {
        // Env read per call (not cached): lm_head calls are ~ms-scale,
        // and tests toggle it at runtime.
        const bool lmhead_dp4a = [] {
            const char* e = std::getenv("SM89_LMHEAD_DP4A");
            return e && e[0] == '1';
        }();
        bool dp4a_launched = false;
        if (lmhead_dp4a && nbatch == 1 && rows >= 4096 && cols % 256 == 0) {
            const int64_t nblocks = cols / 256;
            if (ensure_buffer(&st.qbuf, &st.qcap, (size_t) cols) &&
                ensure_buffer(&st.abuf, &st.acap, (size_t) nblocks * sizeof(float)) &&
                ensure_buffer(&st.bsumbuf, &st.bsumcap,
                              (size_t) (nblocks * 16) * sizeof(int16_t))) {
                quantize_q8k_kernel<<<(unsigned) nblocks, 256>>>(
                    (const float*) st.xbuf, (int8_t*) st.qbuf, (float*) st.abuf,
                    (int16_t*) st.bsumbuf, (int) cols, (int) nblocks);
                matvec_q6k_dp4a_kernel<<<grid, warps_per_block * 32>>>(
                    (const uint8_t*) dev_w, (const int8_t*) st.qbuf,
                    (const float*) st.abuf, (const int16_t*) st.bsumbuf,
                    (float*) st.ybuf, (int) rows, (int) cols, rb);
                dp4a_launched = cudaGetLastError() == cudaSuccess;
            }
        }
        if (dp4a_launched) {
            // fall through to copies below
        } else {
        static const bool lmhead_fast = [] {
            const char* e = std::getenv("SM89_LMHEAD_FAST");
            return !(e && e[0] == '0');  // default on (Tier-A rechecked)
        }();
        if (lmhead_fast && nbatch == 1 && rows >= 4096) {
            matvec_q6_k_fast_kernel<<<grid, warps_per_block * 32>>>(
                (const uint8_t*)dev_w, (const float*)st.xbuf, (float*)st.ybuf,
                (int)rows, (int)cols, rb);
        } else {
            matvec_q6_k_kernel<<<grid, warps_per_block * 32>>>(
                (const uint8_t*)dev_w, (const float*)st.xbuf, (float*)st.ybuf,
                (int)rows, (int)cols, rb, (int)nbatch);
        }
        }  // else (!dp4a_launched)
        }  // if (!mmvq14)
    } else if (type == 23) {
        bool mmvq23 = false;
        if (mmvq_win && mmvq_quantize())
            mmvq23 = launch_mmvq_multi<mmvq_port::IQ4XSTraits>(
                dev_w, st.q81buf, (float*) st.ybuf, (int) cols, (int) rows, nbatch);
        if (!mmvq23) {
            if (nbatch != 1) return false;
            matvec_iq4_xs_kernel<<<grid, warps_per_block * 32>>>(
                (const uint8_t*)dev_w, (const float*)st.xbuf, (float*)st.ybuf,
                (int)rows, (int)cols, rb);
        }
    } else if (type == 13) {
        matvec_qk_kernel<<<grid, warps_per_block * 32>>>(
            (const uint8_t*)dev_w, (const float*)st.xbuf, (float*)st.ybuf,
            (int)rows, (int)cols, rb, 176, 1, (int)nbatch);
    } else if (type == 12) {
        matvec_qk_kernel<<<grid, warps_per_block * 32>>>(
            (const uint8_t*)dev_w, (const float*)st.xbuf, (float*)st.ybuf,
            (int)rows, (int)cols, rb, 144, 0, (int)nbatch);
    } else {
        return false;
    }
    auto t3 = clk::now();
    GPU_CHECK(cudaMemcpyAsync(use_pin ? st.pybuf : (void*)y, st.ybuf,
                              (size_t)(rows * nbatch) * sizeof(float), cudaMemcpyDeviceToHost, 0));
    auto t4 = clk::now();
    GPU_CHECK(cudaStreamSynchronize(0));
    if (use_pin) std::memcpy(y, st.pybuf, (size_t)(rows * nbatch) * sizeof(float));
    auto t5 = clk::now();
    if (prof) {
        P.calls++;
        P.bytes += (uint64_t)rows * rb * (uint64_t)nbatch;
        P.upload_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        P.h2d_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        P.kern_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
        P.d2h_ms += std::chrono::duration<double, std::milli>(t4 - t3).count();
        P.sync_ms += std::chrono::duration<double, std::milli>(t5 - t4).count();
        g_prof_rows[type & 15] += (uint64_t)rows;
    }
    return true;
}

bool sm89_gpu_matvec(uint32_t type, const uint8_t* w, int64_t rows, int64_t cols,
                     const float* x, float* y) {
    return matvec_gpu_impl(type, w, rows, cols, x, y, 1);
}

bool sm89_gpu_matvec_batch(uint32_t type, const uint8_t* w, int64_t rows, int64_t cols,
                           const float* x_batch, int64_t n_batch, float* y_batch) {
    if (n_batch <= 0) return false;
    if (n_batch == 1) return matvec_gpu_impl(type, w, rows, cols, x_batch, y_batch, 1);
    return matvec_gpu_impl(type, w, rows, cols, x_batch, y_batch, n_batch);
}

// One x upload + K launches + one sync for K dense projections of the same
// activation. Mirrors the nbatch==1 kernel choices in matvec_gpu_impl.
// Body: H2D (pxbuf staged by wrapper) -> launches -> D2H to pybuf.
// No sync/memcpy-out: safe to capture. Wrapper syncs + scatters.
static bool matvec_multi_body(GpuState& st, const std::vector<void*>& devs,
                              const std::vector<int>& rbs, const GpuMvEntry* entries,
                              int64_t n, int64_t cols, int64_t total_rows) {
    const cudaStream_t S = st.stream ? st.stream : 0;
    GPU_CHECK(cudaMemcpyAsync(st.xbuf, st.pxbuf, (size_t) cols * sizeof(float),
                              cudaMemcpyHostToDevice, S));
    const int warps_per_block = 8;
    int64_t off = 0;
    for (int64_t i = 0; i < n; ++i) {
        const GpuMvEntry& e = entries[i];
        const int rb = rbs[(size_t) i];
        float* yoff = (float*) st.ybuf + off;
        const int grid = (int) ((e.rows + warps_per_block - 1) / warps_per_block);
        if (e.type == 8) {
            if (e.rows < 2048) {
                matvec_q8_0_block_kernel<<<(int) e.rows, 256, 0, S>>>(
                    (const uint8_t*) devs[(size_t) i], (const float*) st.xbuf, yoff,
                    (int) e.rows, (int) cols, rb, 1);
            } else {
                matvec_q8_0_kernel<<<grid, warps_per_block * 32, 0, S>>>(
                    (const uint8_t*) devs[(size_t) i], (const float*) st.xbuf, yoff,
                    (int) e.rows, (int) cols, rb, 1);
            }
        } else {
            matvec_q6_k_kernel<<<grid, warps_per_block * 32, 0, S>>>(
                (const uint8_t*) devs[(size_t) i], (const float*) st.xbuf, yoff,
                (int) e.rows, (int) cols, rb, 1);
        }
        off += e.rows;
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    GPU_CHECK(cudaMemcpyAsync(st.pybuf, st.ybuf, (size_t) total_rows * sizeof(float),
                              cudaMemcpyDeviceToHost, S));
    return true;
}

bool sm89_gpu_matvec_multi(const GpuMvEntry* entries, int64_t n, int64_t cols,
                           const float* x) {
    GpuState& st = state();
    if (!st.ok || n <= 0 || n > 64 || cols <= 0 || x == nullptr) return false;
    std::vector<void*> devs((size_t) n);
    std::vector<int> rbs((size_t) n);
    int64_t total_rows = 0;
    for (int64_t i = 0; i < n; ++i) {
        const GpuMvEntry& e = entries[i];
        if ((e.type != 8 && e.type != 14) || e.rows <= 0 || e.w == nullptr || e.y == nullptr)
            return false;
        const int rb = row_bytes_for(e.type, cols);
        if (rb <= 0) return false;
        rbs[(size_t) i] = rb;
        if (!upload(e.w, (size_t) e.rows * rb, e.type, false, &devs[(size_t) i])) return false;
        total_rows += e.rows;
    }
    if (!ensure_buffer(&st.xbuf, &st.xcap, (size_t) cols * sizeof(float)) ||
        !ensure_buffer(&st.ybuf, &st.ycap, (size_t) total_rows * sizeof(float)))
        return false;
    if (!ensure_pinned(&st.pxbuf, &st.pxcap, (size_t) cols * sizeof(float)) ||
        !ensure_pinned(&st.pybuf, &st.pycap, (size_t) total_rows * sizeof(float)))
        return false;
    std::memcpy(st.pxbuf, x, (size_t) cols * sizeof(float));
    const cudaStream_t S = st.stream ? st.stream : 0;
    auto finish = [&]() {
        int64_t off = 0;
        for (int64_t i = 0; i < n; ++i) {
            std::memcpy(entries[i].y, (const float*) st.pybuf + off,
                        (size_t) entries[i].rows * sizeof(float));
            off += entries[i].rows;
        }
    };
    if (graphs_enabled() && st.stream) {
        uint64_t key = seg_key_mix(1469598103934665603ull, 2);
        key = seg_key_mix(key, (uint64_t) n);
        key = seg_key_mix(key, (uint64_t) cols);
        for (int64_t i = 0; i < n; ++i) {
            key = seg_key_mix(key, (uint64_t) devs[(size_t) i]);
            key = seg_key_mix(key, (uint64_t) entries[i].type);
            key = seg_key_mix(key, (uint64_t) entries[i].rows);
        }
        auto body = [&]() { return matvec_multi_body(st, devs, rbs, entries, n, cols, total_rows); };
        if (run_seg_graph(st, key, body, finish)) return true;
    }
    if (!matvec_multi_body(st, devs, rbs, entries, n, cols, total_rows)) return false;
    GPU_CHECK(cudaStreamSynchronize(S));
    finish();
    return true;
}

// ---- GPU gated-delta recurrence (device-resident state) ----
// Block per head (128 threads), thread j owns column j. Per-column
// accumulation order is d-ascending, matching the CPU row-wise
// kernels::gated_delta_step exactly (decay factors arrive host-computed).
// Requires head_dim <= 128 (host falls back to CPU otherwise).
__global__ void delta_step_kernel(float* __restrict__ S, const float* __restrict__ q,
                                  const float* __restrict__ k, const float* __restrict__ v,
                                  const float* __restrict__ beta, const float* __restrict__ g,
                                  float* __restrict__ out, int hd, int sd) {
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    if (j >= hd) return;
    float* Sh = S + (size_t) h * sd * hd;
    const float gh = g[h];
    for (int d = 0; d < sd; ++d) Sh[(size_t) d * hd + j] *= gh;
    float kv = 0.0f;
    for (int d = 0; d < sd; ++d) kv += Sh[(size_t) d * hd + j] * k[(size_t) h * sd + d];
    const float delta = beta[h] * (v[(size_t) h * hd + j] - kv);
    for (int d = 0; d < sd; ++d) Sh[(size_t) d * hd + j] += k[(size_t) h * sd + d] * delta;
    float acc = 0.0f;
    for (int d = 0; d < sd; ++d) acc += Sh[(size_t) d * hd + j] * q[(size_t) h * sd + d];
    out[(size_t) h * hd + j] = acc;
}

static bool ssm_ensure_state(GpuState& st, int layer, size_t elems,
                             const float* host_init) {
    if (st.ssm_dev[layer] != nullptr && st.ssm_elems[layer] == elems) return true;
    if (st.ssm_dev[layer] != nullptr) {
        cudaFree(st.ssm_dev[layer]);
        st.ssm_dev[layer] = nullptr;
        st.ssm_elems[layer] = 0;
    }
    if (cudaMalloc(&st.ssm_dev[layer], elems * sizeof(float)) != cudaSuccess) return false;
    st.ssm_elems[layer] = elems;
    if (host_init != nullptr) {
        GPU_CHECK(cudaMemcpy(st.ssm_dev[layer], host_init, elems * sizeof(float),
                             cudaMemcpyHostToDevice));
    } else {
        GPU_CHECK(cudaMemset(st.ssm_dev[layer], 0, elems * sizeof(float)));
    }
    return true;
}

// Body: H2D pack (pxbuf staged by wrapper) -> kernel -> D2H to pybuf.
static bool delta_step_body(GpuState& st, int layer, size_t nq, size_t nv, size_t nh,
                            size_t total, int64_t heads, int64_t head_dim,
                            int64_t state_dim) {
    const cudaStream_t S = st.stream ? st.stream : 0;
    GPU_CHECK(cudaMemcpyAsync(st.auxbuf, st.pxbuf, total * sizeof(float),
                              cudaMemcpyHostToDevice, S));
    const float* aux = (const float*) st.auxbuf;
    delta_step_kernel<<<(unsigned) heads, 128, 0, S>>>(
        (float*) st.ssm_dev[layer], aux, aux + nq, aux + 2 * nq, aux + 2 * nq + nv,
        aux + 2 * nq + nv + nh, (float*) st.ybuf, (int) head_dim, (int) state_dim);
    if (cudaGetLastError() != cudaSuccess) return false;
    GPU_CHECK(cudaMemcpyAsync(st.pybuf, st.ybuf, nv * sizeof(float),
                              cudaMemcpyDeviceToHost, S));
    return true;
}

bool sm89_gpu_delta_step(int layer, const float* host_state_init, const float* q,
                         const float* k, const float* v, const float* beta,
                         const float* g, float* out, int64_t heads,
                         int64_t head_dim, int64_t state_dim) {
    GpuState& st = state();
    if (!st.ok || layer < 0 || layer >= 256 || heads <= 0 || head_dim <= 0 ||
        head_dim > 128 || state_dim <= 0 || q == nullptr || k == nullptr ||
        v == nullptr || beta == nullptr || g == nullptr || out == nullptr)
        return false;
    const size_t elems = (size_t) heads * (size_t) state_dim * (size_t) head_dim;
    if (!ssm_ensure_state(st, layer, elems, host_state_init)) return false;
    const size_t nq = (size_t) heads * (size_t) state_dim;
    const size_t nv = (size_t) heads * (size_t) head_dim;
    const size_t nh = (size_t) heads;
    const size_t total = 2 * nq + nv + 2 * nh;
    if (!ensure_buffer(&st.auxbuf, &st.auxcap, total * sizeof(float)) ||
        !ensure_buffer(&st.ybuf, &st.ycap, nv * sizeof(float)) ||
        !ensure_pinned(&st.pxbuf, &st.pxcap, total * sizeof(float)) ||
        !ensure_pinned(&st.pybuf, &st.pycap, nv * sizeof(float)))
        return false;
    float* pack = (float*) st.pxbuf;
    std::memcpy(pack, q, nq * sizeof(float));
    std::memcpy(pack + nq, k, nq * sizeof(float));
    std::memcpy(pack + 2 * nq, v, nv * sizeof(float));
    std::memcpy(pack + 2 * nq + nv, beta, nh * sizeof(float));
    std::memcpy(pack + 2 * nq + nv + nh, g, nh * sizeof(float));
    const cudaStream_t S = st.stream ? st.stream : 0;
    auto finish = [&]() { std::memcpy(out, st.pybuf, nv * sizeof(float)); };
    if (graphs_enabled() && st.stream) {
        uint64_t key = seg_key_mix(1469598103934665603ull, 3);
        key = seg_key_mix(key, (uint64_t) (uintptr_t) st.ssm_dev[layer]);
        key = seg_key_mix(key, (uint64_t) heads);
        key = seg_key_mix(key, (uint64_t) head_dim);
        key = seg_key_mix(key, (uint64_t) state_dim);
        auto body = [&]() {
            return delta_step_body(st, layer, nq, nv, nh, total, heads, head_dim, state_dim);
        };
        if (run_seg_graph(st, key, body, finish)) return true;
    }
    if (!delta_step_body(st, layer, nq, nv, nh, total, heads, head_dim, state_dim))
        return false;
    GPU_CHECK(cudaStreamSynchronize(S));
    finish();
    return true;
}

void sm89_gpu_ssm_to_host(int layer, float* host_state, int64_t elems) {
    GpuState& st = state();
    if (!st.ok || layer < 0 || layer >= 256 || st.ssm_dev[layer] == nullptr ||
        elems <= 0 || (size_t) elems != st.ssm_elems[layer])
        return;
    if (cudaMemcpy(host_state, st.ssm_dev[layer], (size_t) elems * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
        std::fprintf(stderr, "sm89-gpu: ssm_to_host failed\n");
}

void sm89_gpu_ssm_from_host(int layer, const float* host_state, int64_t elems) {
    GpuState& st = state();
    if (!st.ok || layer < 0 || layer >= 256 || elems <= 0 || host_state == nullptr) return;
    if (!ssm_ensure_state(st, layer, (size_t) elems, host_state)) return;
    if (cudaMemcpy(st.ssm_dev[layer], host_state, (size_t) elems * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess)
        std::fprintf(stderr, "sm89-gpu: ssm_from_host failed\n");
}

// (Re)seed a device SSM state slot from host (async, stream-ordered
// before subsequent kernels). Used for verify scratch state.
bool sm89_gpu_ssm_seed(int layer, const float* host_state, int64_t elems) {
    GpuState& st = state();
    if (!st.ok || layer < 0 || layer >= 256 || elems <= 0) return false;
    if (!ssm_ensure_state(st, layer, (size_t) elems, nullptr)) return false;
    if (host_state != nullptr) {
        GPU_CHECK(cudaMemcpyAsync(st.ssm_dev[layer], host_state,
                                  (size_t) elems * sizeof(float), cudaMemcpyHostToDevice, 0));
    } else {
        GPU_CHECK(cudaMemsetAsync(st.ssm_dev[layer], 0, (size_t) elems * sizeof(float), 0));
    }
    return true;
}

// Multi-row delta kernel: block per head; the B rows are processed
// sequentially inside the kernel (state carried in device memory), so
// one launch covers a whole verify window for this layer. Per-row
// arithmetic identical to delta_step_kernel (same d-ascending order).
__global__ void delta_batch_kernel(float* __restrict__ S, const float* __restrict__ q,
                                   const float* __restrict__ k, const float* __restrict__ v,
                                   const float* __restrict__ beta, const float* __restrict__ g,
                                   float* __restrict__ out, int hd, int sd, int B) {
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    if (j >= hd) return;
    const int heads = gridDim.x;
    float* Sh = S + (size_t) h * sd * hd;
    for (int b = 0; b < B; ++b) {
        const float* qb = q + ((size_t) b * heads + h) * sd;
        const float* kb = k + ((size_t) b * heads + h) * sd;
        const float* vb = v + ((size_t) b * heads + h) * hd;
        const float gh = g[(size_t) b * heads + h];
        const float bh = beta[(size_t) b * heads + h];
        for (int d = 0; d < sd; ++d) Sh[(size_t) d * hd + j] *= gh;
        float kv = 0.0f;
        for (int d = 0; d < sd; ++d) kv += Sh[(size_t) d * hd + j] * kb[d];
        const float delta = bh * (vb[j] - kv);
        for (int d = 0; d < sd; ++d) Sh[(size_t) d * hd + j] += kb[d] * delta;
        float acc = 0.0f;
        for (int d = 0; d < sd; ++d) acc += Sh[(size_t) d * hd + j] * qb[d];
        out[((size_t) b * heads + h) * hd + j] = acc;
    }
}

// Batched delta over B rows against pre-seeded device state ssm_dev[layer]
// (seed via sm89_gpu_ssm_seed). Inputs packed once, one launch, one sync.
bool sm89_gpu_delta_batch(int layer, const float* q, const float* k, const float* v,
                          const float* beta, const float* g, float* out, int64_t B,
                          int64_t heads, int64_t head_dim, int64_t state_dim) {
    GpuState& st = state();
    if (!st.ok || layer < 0 || layer >= 256 || B <= 0 || heads <= 0 || head_dim <= 0 ||
        head_dim > 128 || state_dim <= 0 || q == nullptr || k == nullptr ||
        v == nullptr || beta == nullptr || g == nullptr || out == nullptr)
        return false;
    const size_t elems = (size_t) heads * (size_t) state_dim * (size_t) head_dim;
    if (st.ssm_dev[layer] == nullptr || st.ssm_elems[layer] != elems) return false;
    const size_t nq = (size_t) B * (size_t) heads * (size_t) state_dim;
    const size_t nv = (size_t) B * (size_t) heads * (size_t) head_dim;
    const size_t nh = (size_t) B * (size_t) heads;
    const size_t total = 2 * nq + nv + 2 * nh;
    if (!ensure_buffer(&st.auxbuf, &st.auxcap, total * sizeof(float)) ||
        !ensure_buffer(&st.ybuf, &st.ycap, nv * sizeof(float)) ||
        !ensure_pinned(&st.pxbuf, &st.pxcap, total * sizeof(float)) ||
        !ensure_pinned(&st.pybuf, &st.pycap, nv * sizeof(float)))
        return false;
    float* pack = (float*) st.pxbuf;
    std::memcpy(pack, q, nq * sizeof(float));
    std::memcpy(pack + nq, k, nq * sizeof(float));
    std::memcpy(pack + 2 * nq, v, nv * sizeof(float));
    std::memcpy(pack + 2 * nq + nv, beta, nh * sizeof(float));
    std::memcpy(pack + 2 * nq + nv + nh, g, nh * sizeof(float));
    GPU_CHECK(cudaMemcpyAsync(st.auxbuf, pack, total * sizeof(float),
                              cudaMemcpyHostToDevice, 0));
    const float* aux = (const float*) st.auxbuf;
    delta_batch_kernel<<<(unsigned) heads, 128>>>(
        (float*) st.ssm_dev[layer], aux, aux + nq, aux + 2 * nq, aux + 2 * nq + nv,
        aux + 2 * nq + nv + nh, (float*) st.ybuf, (int) head_dim, (int) state_dim, (int) B);
    if (cudaGetLastError() != cudaSuccess) return false;
    GPU_CHECK(cudaMemcpyAsync(st.pybuf, st.ybuf, nv * sizeof(float),
                              cudaMemcpyDeviceToHost, 0));
    GPU_CHECK(cudaStreamSynchronize(0));
    std::memcpy(out, st.pybuf, nv * sizeof(float));
    return true;
}

// ---- Fused SSM prep for step_batch (prefill): causal conv1d (4 taps,
// rows sequential per channel, hist carried in registers) + SiLU, then
// per-head L2 normalize of q/k segments (double accumulation, matching
// the CPU l2_norm_rows tolerance) and q/k expand + v copy. Writes
// hist_io only on full success, so callers can fall back to the CPU
// loop with the original hist intact on any failure.
__global__ void ssm_conv_silu_kernel(const float* __restrict__ x, int64_t ld,
                                     const float* __restrict__ w,
                                     float* __restrict__ hist,
                                     float* __restrict__ out, int B, int ch) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float h0 = hist[(size_t) c * 3], h1 = hist[(size_t) c * 3 + 1], h2 = hist[(size_t) c * 3 + 2];
    const float w0 = w[(size_t) c * 4], w1 = w[(size_t) c * 4 + 1];
    const float w2 = w[(size_t) c * 4 + 2], w3 = w[(size_t) c * 4 + 3];
    for (int b = 0; b < B; ++b) {
        const float xv = x[(size_t) b * ld + c];
        float acc = w0 * h0;
        acc += w1 * h1;
        acc += w2 * h2;
        acc += w3 * xv;
        out[(size_t) b * ch + c] = acc / (1.0f + expf(-acc));
        h0 = h1; h1 = h2; h2 = xv;
    }
    hist[(size_t) c * 3] = h0; hist[(size_t) c * 3 + 1] = h1; hist[(size_t) c * 3 + 2] = h2;
}

__global__ void ssm_l2_kernel(float* __restrict__ co, int64_t channels, int64_t qk,
                              int ssm_k, int state, float eps) {
    // One block per (b, segment, row); flat block over B*2*ssm_k.
    const int64_t flat = blockIdx.x;
    const int64_t r = flat % ssm_k;
    const int64_t tmp = flat / ssm_k;
    const int64_t seg = tmp % 2;
    const int64_t b = tmp / 2;
    float* rowp = co + b * channels + seg * qk + r * state;
    __shared__ double red[256];
    double ss = 0.0;
    for (int i = threadIdx.x; i < state; i += blockDim.x) {
        const double v = (double) rowp[i];
        ss += v * v;
    }
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < (unsigned) s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    __shared__ float inv_s;
    if (threadIdx.x == 0) inv_s = (float) (1.0 / sqrt(red[0] + (double) eps));
    __syncthreads();
    const float inv = inv_s;
    for (int i = threadIdx.x; i < state; i += blockDim.x) rowp[i] *= inv;
}

__global__ void ssm_expand_kernel(const float* __restrict__ co, float* __restrict__ qe,
                                  float* __restrict__ ke, float* __restrict__ vo,
                                  int64_t channels, int64_t qk, int64_t ssm_k,
                                  int64_t ssm_v, int64_t state, float qscale,
                                  int64_t total) {
    const int64_t per = ssm_v * state;  // per-row qexp elems
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const int64_t b = (idx % (total / 3)) / per;
        const int64_t rem = idx % per;
        const int64_t h = rem / state;
        const int64_t i = rem % state;
        const int64_t kh = h % ssm_k;
        const float* base = co + b * channels;
        if (idx < per * (total / (3 * per))) {
            qe[idx] = base[kh * state + i] * qscale;
        } else if (idx < 2 * per * (total / (3 * per))) {
            ke[idx - per * (total / (3 * per))] = base[qk + kh * state + i];
        } else {
            vo[idx - 2 * per * (total / (3 * per))] = base[2 * qk + rem];
        }
    }
}

bool sm89_gpu_ssm_prep(const float* qkv, int64_t B, int64_t channels, int64_t qkv_ld,
                       const float* convw, float* hist_io, float* qexp_out,
                       float* kexp_out, float* v_out, int64_t ssm_k, int64_t ssm_v,
                       int64_t state_dim, float eps) {
    GpuState& st = state();
    if (!st.ok || B <= 0 || channels <= 0 || qkv_ld < channels || state_dim <= 0 ||
        state_dim > 256 || ssm_k <= 0 || ssm_v <= 0 || qkv == nullptr ||
        convw == nullptr || hist_io == nullptr || qexp_out == nullptr ||
        kexp_out == nullptr || v_out == nullptr)
        return false;
    const int64_t qk = state_dim * ssm_k;
    const int64_t v_elems = ssm_v * state_dim;
    if (channels != 2 * qk + v_elems) return false;
    const size_t in_elems = (size_t) B * (size_t) qkv_ld;
    const size_t co_elems = (size_t) B * (size_t) channels;
    const size_t qe_elems = (size_t) B * (size_t) v_elems;
    const size_t hist_elems = (size_t) channels * 3;
    if (!ensure_buffer(&st.ssmp_qkv, &st.ssmp_qkvcap, in_elems * sizeof(float)) ||
        !ensure_buffer(&st.ssmp_cw, &st.ssmp_cwcap, (size_t) channels * 4 * sizeof(float)) ||
        !ensure_buffer(&st.ssmp_hist, &st.ssmp_histcap, hist_elems * sizeof(float)) ||
        !ensure_buffer(&st.ssmp_co, &st.ssmp_cocap, co_elems * sizeof(float)) ||
        !ensure_buffer(&st.ssmp_qe, &st.ssmp_qecap, qe_elems * sizeof(float)) ||
        !ensure_buffer(&st.ssmp_ke, &st.ssmp_kecap, qe_elems * sizeof(float)) ||
        !ensure_buffer(&st.ssmp_vo, &st.ssmp_vocap, qe_elems * sizeof(float)) ||
        !ensure_pinned(&st.pxbuf, &st.pxcap, in_elems * sizeof(float)) ||
        !ensure_pinned(&st.pybuf, &st.pycap, (3 * qe_elems + hist_elems) * sizeof(float)))
        return false;
    std::memcpy(st.pxbuf, qkv, in_elems * sizeof(float));
    GPU_CHECK(cudaMemcpyAsync(st.ssmp_qkv, st.pxbuf, in_elems * sizeof(float),
                              cudaMemcpyHostToDevice, 0));
    GPU_CHECK(cudaMemcpyAsync(st.ssmp_cw, convw, (size_t) channels * 4 * sizeof(float),
                              cudaMemcpyHostToDevice, 0));
    GPU_CHECK(cudaMemcpyAsync(st.ssmp_hist, hist_io, hist_elems * sizeof(float),
                              cudaMemcpyHostToDevice, 0));
    const int conv_blocks = (int) ((channels + 255) / 256);
    ssm_conv_silu_kernel<<<conv_blocks, 256>>>(
        (const float*) st.ssmp_qkv, qkv_ld, (const float*) st.ssmp_cw,
        (float*) st.ssmp_hist, (float*) st.ssmp_co, (int) B, (int) channels);
    if (cudaGetLastError() != cudaSuccess) return false;
    int nt = 128;
    while (nt < state_dim && nt < 256) nt *= 2;
    ssm_l2_kernel<<<(unsigned) (B * 2 * ssm_k), nt>>>(
        (float*) st.ssmp_co, channels, qk, (int) ssm_k, (int) state_dim, eps);
    if (cudaGetLastError() != cudaSuccess) return false;
    const int64_t total3 = 3 * (int64_t) qe_elems;
    const int64_t exp_blocks = (total3 + 255) / 256;
    const float qscale = 1.0f / sqrtf((float) state_dim);
    ssm_expand_kernel<<<(unsigned) exp_blocks, 256>>>(
        (const float*) st.ssmp_co, (float*) st.ssmp_qe, (float*) st.ssmp_ke,
        (float*) st.ssmp_vo, channels, qk, ssm_k, ssm_v, state_dim, qscale, total3);
    if (cudaGetLastError() != cudaSuccess) return false;
    GPU_CHECK(cudaMemcpyAsync(st.pybuf, st.ssmp_qe, qe_elems * sizeof(float),
                              cudaMemcpyDeviceToHost, 0));
    GPU_CHECK(cudaMemcpyAsync((float*) st.pybuf + qe_elems, st.ssmp_ke,
                              qe_elems * sizeof(float), cudaMemcpyDeviceToHost, 0));
    GPU_CHECK(cudaMemcpyAsync((float*) st.pybuf + 2 * qe_elems, st.ssmp_vo,
                              qe_elems * sizeof(float), cudaMemcpyDeviceToHost, 0));
    GPU_CHECK(cudaMemcpyAsync((float*) st.pybuf + 3 * qe_elems, st.ssmp_hist,
                              hist_elems * sizeof(float), cudaMemcpyDeviceToHost, 0));
    GPU_CHECK(cudaStreamSynchronize(0));
    std::memcpy(qexp_out, st.pybuf, qe_elems * sizeof(float));
    std::memcpy(kexp_out, (const float*) st.pybuf + qe_elems, qe_elems * sizeof(float));
    std::memcpy(v_out, (const float*) st.pybuf + 2 * qe_elems, qe_elems * sizeof(float));
    std::memcpy(hist_io, (const float*) st.pybuf + 3 * qe_elems, hist_elems * sizeof(float));
    return true;
}

void sm89_gpu_ssm_invalidate(int layer) {
    GpuState& st = state();
    if (!st.ok || layer < 0 || layer >= 256 || st.ssm_dev[layer] == nullptr) return;
    cudaFree(st.ssm_dev[layer]);
    st.ssm_dev[layer] = nullptr;
    st.ssm_elems[layer] = 0;
}

// ---- GPU hc_read chain (from CPU-computed xn; rms_norm stays on CPU
// because the sequential double sum is latency-bound on consumer FP64) ----
__global__ void hc_scale_silu_kernel(float* __restrict__ lo, int n_lo, int hc_lr,
                                     float inv_hc) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_lo;
         i += blockDim.x * gridDim.x) {
        float v = lo[i] * inv_hc;
        if (i < hc_lr) v = v / (1.0f + expf(-v));
        lo[i] = v;
    }
}

__global__ void hc_mix_kernel(const float* __restrict__ xn, const float* __restrict__ up,
                              float* __restrict__ out, int n_embd, int hc, float inv_hc) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_embd;
         i += blockDim.x * gridDim.x) {
        float s = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const float u = up[(size_t) c * n_embd + i];
            const float sig = 1.0f / (1.0f + expf(-u));
            s = __fadd_rn(s, __fmul_rn(xn[(size_t) c * n_embd + i], sig));
        }
        out[i] = __fmul_rn(s, inv_hc);
    }
}

static bool hc_launch_matvec(GpuState& st, uint32_t type, const void* dev_w,
                             const float* xdev, float* ydev, int64_t rows,
                             int64_t cols) {
    const int rb = row_bytes_for(type, cols);
    if (rb <= 0) return false;
    const int warps_per_block = 8;
    const int grid = (int) ((rows + warps_per_block - 1) / warps_per_block);
    const cudaStream_t S = st.stream ? st.stream : 0;
    if (type == 8) {
        if (rows < 2048) {
            matvec_q8_0_block_kernel<<<(int) rows, 256, 0, S>>>(
                (const uint8_t*) dev_w, xdev, ydev, (int) rows, (int) cols, rb, 1);
        } else {
            matvec_q8_0_kernel<<<grid, warps_per_block * 32, 0, S>>>(
                (const uint8_t*) dev_w, xdev, ydev, (int) rows, (int) cols, rb, 1);
        }
    } else if (type == 14) {
        matvec_q6_k_kernel<<<grid, warps_per_block * 32, 0, S>>>(
            (const uint8_t*) dev_w, xdev, ydev, (int) rows, (int) cols, rb, 1);
    } else {
        return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

// hc_read body: launches only (no sync, no host memcpy-out). pxbuf must
// already hold xn (staged by the wrapper). Safe to capture: no allocation,
// no sync, no host-conditional launches after warmup.
static bool hc_read_body(GpuState& st, void* dev_down, void* dev_up, uint32_t down_type,
                         uint32_t up_type, int64_t n_lo, int64_t up_rows, int64_t n_embd,
                         int64_t hc_dim, int64_t hc_lr, int64_t hc, size_t out_elems) {
    const cudaStream_t S = st.stream ? st.stream : 0;
    GPU_CHECK(cudaMemcpyAsync(st.hc_xn, st.pxbuf, (size_t) hc_dim * sizeof(float),
                              cudaMemcpyHostToDevice, S));
    if (!hc_launch_matvec(st, down_type, dev_down, (const float*) st.hc_xn,
                          (float*) st.hc_lo, n_lo, hc_dim))
        return false;
    const float inv_hc = 1.0f / (float) hc;
    hc_scale_silu_kernel<<<(unsigned) ((n_lo + 255) / 256), 256, 0, S>>>(
        (float*) st.hc_lo, (int) n_lo, (int) hc_lr, inv_hc);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (!hc_launch_matvec(st, up_type, dev_up, (const float*) st.hc_lo,
                          (float*) st.hc_up, up_rows, n_lo))
        return false;
    hc_mix_kernel<<<(unsigned) ((n_embd + 255) / 256), 256, 0, S>>>(
        (const float*) st.hc_xn, (const float*) st.hc_up, (float*) st.hc_out,
        (int) n_embd, (int) hc, inv_hc);
    if (cudaGetLastError() != cudaSuccess) return false;
    GPU_CHECK(cudaMemcpyAsync((float*) st.hc_out + n_embd,
                              (const float*) st.hc_lo + hc_lr,
                              (size_t) hc * sizeof(float), cudaMemcpyDeviceToDevice, S));
    GPU_CHECK(cudaMemcpyAsync(st.pybuf, st.hc_out, out_elems * sizeof(float),
                              cudaMemcpyDeviceToHost, S));
    return true;
}

bool sm89_gpu_hc_read(const float* xn_host, uint32_t down_type,
                      const uint8_t* down_w, int64_t n_lo, uint32_t up_type,
                      const uint8_t* up_w, int64_t up_rows, int64_t n_embd,
                      int64_t hc_dim, int64_t hc_lr, float* mixed,
                      float* inject_out) {
    GpuState& st = state();
    if (!st.ok || xn_host == nullptr || down_w == nullptr ||
        up_w == nullptr || mixed == nullptr || n_embd <= 0 || hc_dim <= 0 ||
        hc_dim % n_embd != 0 || n_lo <= 0 || hc_lr < 0 || hc_lr > n_lo ||
        up_rows != hc_dim)
        return false;
    if ((down_type != 8 && down_type != 14) || (up_type != 8 && up_type != 14))
        return false;
    const int64_t hc = hc_dim / n_embd;
    const int rb_down = row_bytes_for(down_type, hc_dim);
    const int rb_up = row_bytes_for(up_type, n_lo);
    if (rb_down <= 0 || rb_up <= 0) return false;
    void* dev_down = nullptr;
    void* dev_up = nullptr;
    if (!upload(down_w, (size_t) n_lo * rb_down, down_type, false, &dev_down)) return false;
    if (!upload(up_w, (size_t) up_rows * rb_up, up_type, false, &dev_up)) return false;
    if (!ensure_buffer(&st.hc_xn, &st.hc_xncap, (size_t) hc_dim * sizeof(float)) ||
        !ensure_buffer(&st.hc_lo, &st.hc_locap, (size_t) n_lo * sizeof(float)) ||
        !ensure_buffer(&st.hc_up, &st.hc_upcap, (size_t) up_rows * sizeof(float)) ||
        !ensure_buffer(&st.hc_out, &st.hc_outcap, (size_t) (n_embd + hc) * sizeof(float)))
        return false;
    const size_t out_elems = (size_t) (n_embd + hc);
    if (!ensure_pinned(&st.pxbuf, &st.pxcap, (size_t) hc_dim * sizeof(float)) ||
        !ensure_pinned(&st.pybuf, &st.pycap, out_elems * sizeof(float)))
        return false;
    // rms_norm stays on CPU (double-exact sequential); stage xn only.
    std::memcpy(st.pxbuf, xn_host, (size_t) hc_dim * sizeof(float));
    const cudaStream_t S = st.stream ? st.stream : 0;
    auto finish = [&]() {
        std::memcpy(mixed, st.pybuf, (size_t) n_embd * sizeof(float));
        if (inject_out != nullptr)
            std::memcpy(inject_out, (const float*) st.pybuf + n_embd,
                        (size_t) hc * sizeof(float));
    };
    if (graphs_enabled() && st.stream) {
        uint64_t key = seg_key_mix(1469598103934665603ull, 1);
        key = seg_key_mix(key, (uint64_t) dev_down);
        key = seg_key_mix(key, (uint64_t) dev_up);
        key = seg_key_mix(key, (uint64_t) n_lo);
        key = seg_key_mix(key, (uint64_t) up_rows);
        key = seg_key_mix(key, (uint64_t) hc_dim);
        key = seg_key_mix(key, (uint64_t) hc_lr);
        key = seg_key_mix(key, inject_out != nullptr ? 1 : 0);
        auto body = [&]() {
            return hc_read_body(st, dev_down, dev_up, down_type, up_type, n_lo, up_rows,
                                n_embd, hc_dim, hc_lr, hc, out_elems);
        };
        if (run_seg_graph(st, key, body, finish)) return true;
        // capture failed / warming up: direct body below (not yet executed
        // or recorded-only during a failed capture).
    }
    if (!hc_read_body(st, dev_down, dev_up, down_type, up_type, n_lo, up_rows, n_embd,
                      hc_dim, hc_lr, hc, out_elems))
        return false;
    GPU_CHECK(cudaStreamSynchronize(S));
    finish();
    return true;
}

__global__ void silu_mul_kernel(float* g, const float* u, int64_t n);

// ---- Shared-expert chain (gate/up + silu + down + gate dot) ----
__global__ void dot_reduce_kernel(const float* __restrict__ a,
                                  const float* __restrict__ b, float* __restrict__ out,
                                  int64_t n) {
    // Single block; float accumulation (CPU reference sums in double —
    // the sigmoid gate is insensitive at this magnitude, verified by
    // end-to-end token identity).
    __shared__ float sh[8];
    float acc = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) acc += a[i] * b[i];
    acc = warp_reduce_sum(acc);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sh[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) s += sh[w];
        *out = s;
    }
}

bool sm89_gpu_shared_chain(uint32_t tg, const uint8_t* wg, int64_t rows_g,
                           uint32_t tu, const uint8_t* wu, int64_t rows_u,
                           uint32_t td, const uint8_t* wd, int64_t N,
                           const float* x, const float* gate_row,
                           float* sdown_out, float* sg_out) {
    GpuState& st = state();
    if (!st.ok || wg == nullptr || wu == nullptr || wd == nullptr || x == nullptr ||
        gate_row == nullptr || sdown_out == nullptr || sg_out == nullptr ||
        rows_g <= 0 || rows_g != rows_u || N <= 0)
        return false;
    if ((tg != 8 && tg != 14) || (tu != 8 && tu != 14) || (td != 8 && td != 14))
        return false;
    const int rb_g = row_bytes_for(tg, N);
    const int rb_u = row_bytes_for(tu, N);
    const int rb_d = row_bytes_for(td, rows_g);
    if (rb_g <= 0 || rb_u <= 0 || rb_d <= 0) return false;
    void* dev_g = nullptr;
    void* dev_u = nullptr;
    void* dev_d = nullptr;
    if (!upload(wg, (size_t) rows_g * rb_g, tg, false, &dev_g) ||
        !upload(wu, (size_t) rows_u * rb_u, tu, false, &dev_u) ||
        !upload(wd, (size_t) N * rb_d, td, false, &dev_d))
        return false;
    if (!ensure_buffer(&st.xbuf, &st.xcap, (size_t) N * sizeof(float)) ||
        !ensure_buffer(&st.auxbuf, &st.auxcap, (size_t) (N + 1) * sizeof(float)) ||
        !ensure_buffer(&st.ybuf, &st.ycap, (size_t) N * sizeof(float)) ||
        !ensure_buffer(&st.ch_g, &st.ch_gcap, (size_t) rows_g * sizeof(float)) ||
        !ensure_buffer(&st.ch_u, &st.ch_ucap, (size_t) rows_u * sizeof(float)) ||
        !ensure_pinned(&st.pxbuf, &st.pxcap, (size_t) N * sizeof(float)) ||
        !ensure_pinned(&st.pybuf, &st.pycap, (size_t) N * sizeof(float)))
        return false;
    std::memcpy(st.pxbuf, x, (size_t) N * sizeof(float));
    GPU_CHECK(cudaMemcpyAsync(st.xbuf, st.pxbuf, (size_t) N * sizeof(float),
                              cudaMemcpyHostToDevice, 0));
    std::memcpy(st.pybuf, gate_row, (size_t) N * sizeof(float));
    GPU_CHECK(cudaMemcpyAsync(st.auxbuf, st.pybuf, (size_t) N * sizeof(float),
                              cudaMemcpyHostToDevice, 0));
    if (!hc_launch_matvec(st, tg, dev_g, (const float*) st.xbuf, (float*) st.ch_g,
                          rows_g, N) ||
        !hc_launch_matvec(st, tu, dev_u, (const float*) st.xbuf, (float*) st.ch_u,
                          rows_u, N))
        return false;
    silu_mul_kernel<<<(unsigned) ((rows_g + 255) / 256), 256>>>(
        (float*) st.ch_g, (const float*) st.ch_u, rows_g);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (!hc_launch_matvec(st, td, dev_d, (const float*) st.ch_g, (float*) st.ybuf, N,
                          rows_g))
        return false;
    dot_reduce_kernel<<<1, 256>>>((const float*) st.xbuf, (const float*) st.auxbuf,
                                  (float*) st.auxbuf + N, N);
    if (cudaGetLastError() != cudaSuccess) return false;
    GPU_CHECK(cudaMemcpyAsync(st.pybuf, st.ybuf, (size_t) N * sizeof(float),
                              cudaMemcpyDeviceToHost, 0));
    GPU_CHECK(cudaMemcpyAsync(sg_out, (const float*) st.auxbuf + N, sizeof(float),
                              cudaMemcpyDeviceToHost, 0));
    GPU_CHECK(cudaStreamSynchronize(0));
    std::memcpy(sdown_out, st.pybuf, (size_t) N * sizeof(float));
    return true;
}

// ---- Fused MoE router (matvec + softmax + top-k) ----
__global__ void router_topk_kernel(const float* __restrict__ logits,
                                   int32_t* __restrict__ ids_out,
                                   float* __restrict__ wts_out, int n, int kk) {
    __shared__ float lg[256];
    __shared__ float probs[256];
    __shared__ char taken[256];
    const int tid = threadIdx.x;
    if (tid < n) {
        lg[tid] = logits[tid];
        taken[tid] = 0;
    }
    __syncthreads();
    if (tid != 0) return;
    float mx = lg[0];
    for (int i = 1; i < n; ++i) mx = fmaxf(mx, lg[i]);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float p = expf(lg[i] - mx);
        probs[i] = p;
        sum += p;
    }
    const float inv_sum = 1.0f / sum;
    for (int i = 0; i < n; ++i) probs[i] *= inv_sum;
    for (int k = 0; k < kk; ++k) {
        float bv = -INFINITY;
        int bi = n;
        for (int i = 0; i < n; ++i) {
            if (taken[i]) continue;
            if (probs[i] > bv) {
                bv = probs[i];
                bi = i;
            }
        }
        ids_out[k] = bi;
        wts_out[k] = bv;
        taken[bi] = 1;
    }
}

bool sm89_gpu_router(uint32_t type, const uint8_t* w, int64_t rows, int64_t cols,
                     const float* x, int64_t kk, int32_t* ids_out, float* wts_out) {
    GpuState& st = state();
    if (!st.ok || w == nullptr || x == nullptr || ids_out == nullptr ||
        wts_out == nullptr || rows <= 0 || rows > 256 || cols <= 0 || kk <= 0 ||
        kk > 64 || kk > rows)
        return false;
    if (type != 8 && type != 14) return false;
    const int rb = row_bytes_for(type, cols);
    if (rb <= 0) return false;
    void* dev_w = nullptr;
    if (!upload(w, (size_t) rows * rb, type, false, &dev_w)) return false;
    if (!ensure_buffer(&st.xbuf, &st.xcap, (size_t) cols * sizeof(float)) ||
        !ensure_buffer(&st.ybuf, &st.ycap, (size_t) rows * sizeof(float)) ||
        !ensure_buffer(&st.auxbuf, &st.auxcap, (size_t) 2 * kk * sizeof(float)) ||
        !ensure_pinned(&st.pxbuf, &st.pxcap, (size_t) cols * sizeof(float)) ||
        !ensure_pinned(&st.pybuf, &st.pycap, (size_t) 2 * kk * sizeof(float)))
        return false;
    std::memcpy(st.pxbuf, x, (size_t) cols * sizeof(float));
    GPU_CHECK(cudaMemcpyAsync(st.xbuf, st.pxbuf, (size_t) cols * sizeof(float),
                              cudaMemcpyHostToDevice, 0));
    if (!hc_launch_matvec(st, type, dev_w, (const float*) st.xbuf, (float*) st.ybuf,
                          rows, cols))
        return false;
    int32_t* dev_ids = (int32_t*) st.auxbuf;
    float* dev_wts = (float*) st.auxbuf + kk;
    router_topk_kernel<<<1, 256>>>((const float*) st.ybuf, dev_ids, dev_wts,
                                   (int) rows, (int) kk);
    if (cudaGetLastError() != cudaSuccess) return false;
    GPU_CHECK(cudaMemcpyAsync(st.pybuf, st.auxbuf, (size_t) 2 * kk * sizeof(float),
                              cudaMemcpyDeviceToHost, 0));
    GPU_CHECK(cudaStreamSynchronize(0));
    std::memcpy(ids_out, st.pybuf, (size_t) kk * sizeof(int32_t));
    std::memcpy(wts_out, (const float*) st.pybuf + kk, (size_t) kk * sizeof(float));
    return true;
}

// ---- Grouped prefill experts via vendored MMQ (Basalt-Ada MIT) ----
// Weights are read zero-copy from cudaHostRegisterMapped expert tensors
// (mmap pages), gathered per 16-expert group into device buffers, and
// multiplied on tensor cores. Activations q8_1-quantized in sorted-entry
// order; fused SwiGLU-quantize feeds the down product.
#include "basalt/prefill/moe_mmq.hpp"

bool sm89_gpu_mmq_experts(uint32_t tg, const uint8_t* bg, uint64_t sg,
                          uint32_t tu, const uint8_t* bu, uint64_t su,
                          uint32_t td, const uint8_t* bd, uint64_t sd,
                          const int32_t* ids, int64_t n_entries,
                          int64_t group_size, int64_t ffn, int64_t N,
                          const float* x, float* y_down) {
    namespace mmq = basalt::prefill::mmq;
    GpuState& st = state();
    // Failure latch: after an MMQ workspace OOM, don't retry (and fail
    // slowly) on every layer/chunk - fall back until the retry window
    // passes (expert evictions may have freed space by then).
    static thread_local std::chrono::steady_clock::time_point mmq_fail_at{};
    static const int64_t mmq_retry_sec = [] {
        const char* e = std::getenv("SM89_MMQ_RETRY_SEC");
        return e ? (int64_t) std::atoll(e) : (int64_t) 120;
    }();
    if (mmq_fail_at != std::chrono::steady_clock::time_point{} &&
        std::chrono::duration<double>(std::chrono::steady_clock::now() - mmq_fail_at).count() <
            (double) mmq_retry_sec)
        return false;
    if (!st.ok || !st.stream || n_entries <= 0 || group_size <= 0 ||
        n_entries % group_size != 0 || ffn <= 0 || N <= 0 || x == nullptr ||
        y_down == nullptr || ids == nullptr)
        return false;
    if (!mmq::supported((int) tg) || !mmq::supported((int) tu) ||
        !mmq::supported((int) td)) {
        if (std::getenv("SM89_MMQ_DEBUG"))
            std::fprintf(stderr, "sm89-mmq: unsupported types tg=%u tu=%u td=%u\n", tg, tu, td);
        return false;
    }
    if (!mmq::fits((int) tg, ffn) || !mmq::fits((int) tu, ffn) ||
        !mmq::fits((int) td, N)) {
        if (std::getenv("SM89_MMQ_DEBUG"))
            std::fprintf(stderr, "sm89-mmq: fits() false tg=%u ffn=%lld td=%u N=%lld\n", tg,
                         (long long) ffn, td, (long long) N);
        return false;
    }
    const int64_t B = n_entries / group_size;
    // Sort entries by expert (stable by entry index).
    std::vector<int32_t> order((size_t) n_entries);
    for (int64_t i = 0; i < n_entries; ++i) order[(size_t) i] = (int32_t) i;
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t c) {
        return ids[a] != ids[c] ? ids[a] < ids[c] : a < c;
    });
    std::vector<int32_t> distinct;
    std::vector<int32_t> bounds;
    bounds.push_back(0);
    std::vector<int32_t> sorted_rows((size_t) n_entries);
    int64_t max_rows = 0;
    for (int64_t i = 0; i < n_entries; ++i) {
        const int32_t e = ids[order[(size_t) i]];
        sorted_rows[(size_t) i] = (int32_t) (order[(size_t) i] / group_size);
        if (distinct.empty() || distinct.back() != e) distinct.push_back(e);
        if (i + 1 == n_entries || ids[order[(size_t) i + 1]] != e) {
            bounds.push_back((int32_t) (i + 1));
            max_rows = std::max(max_rows, (int64_t) bounds.back() - bounds[bounds.size() - 2]);
        }
    }
    const int64_t nd = (int64_t) distinct.size();
    const size_t gate_bytes = mmq::matrix_bytes((int) tg, ffn, N);
    const size_t up_bytes = mmq::matrix_bytes((int) tu, ffn, N);
    const size_t down_bytes = mmq::matrix_bytes((int) td, N, ffn);
    const size_t gu_slot = mmq::gu_slot_bytes((int) tg, (int) tu, ffn, N);
    const size_t d_slot = down_bytes;
    const size_t slack = 64 * 1024;
    // NOTE: cudaHostRegister on file-mmap expert tensors fails (measured),
    // so gather is explicit H2D copies from the mmap slices (pageable
    // async staging) instead of Basalt's zero-copy pinned reads.
    const size_t xq_bytes = mmq::q8_bytes(n_entries, N);
    const size_t xq2_bytes = mmq::q8_bytes(n_entries, ffn);
    static thread_local bool mmq_dbg_ok = false;
    if (!mmq_dbg_ok && std::getenv("SM89_MMQ_DEBUG")) {
        mmq_dbg_ok = true;
        std::fprintf(stderr, "sm89-mmq: dispatch entered entries=%lld B=%lld nd=%lld gu_slot=%zu\n",
                     (long long) n_entries, (long long) B, (long long) nd, gu_slot);
    }
    if (!ensure_buffer(&st.mmq_gu, &st.mmq_gucap, 16 * gu_slot + slack) ||
        !ensure_buffer(&st.mmq_d, &st.mmq_dcap, 16 * d_slot + slack) ||
        !ensure_buffer(&st.mmq_xq, &st.mmq_xqcap, xq_bytes) ||
        !ensure_buffer(&st.mmq_xq2, &st.mmq_xq2cap, xq2_bytes) ||
        !ensure_buffer(&st.mmq_bnd, &st.mmq_bndcap, (size_t) (nd + 1) * sizeof(int32_t)) ||
        !ensure_buffer(&st.mmq_ids, &st.mmq_idscap, (size_t) n_entries * sizeof(int32_t)) ||
        !ensure_buffer(&st.mmq_iota, &st.mmq_iotacap, (size_t) n_entries * sizeof(int32_t)) ||
        !ensure_buffer(&st.mmq_guout, &st.mmq_guoutcap,
                       (size_t) n_entries * 2 * (size_t) ffn * sizeof(float)) ||
        !ensure_buffer(&st.mmq_dout, &st.mmq_doutcap,
                       (size_t) n_entries * (size_t) N * sizeof(float)) ||
        !ensure_pinned(&st.pybuf, &st.pycap, (size_t) n_entries * (size_t) N * sizeof(float)))
        return false;
    const cudaStream_t S = st.stream;
    static thread_local basalt::prefill::mmq::Context* ctx_ptr = nullptr;
    if (ctx_ptr == nullptr) ctx_ptr = new basalt::prefill::mmq::Context();
    basalt::prefill::mmq::Context& ctx = *ctx_ptr;
    static thread_local std::unordered_set<uint64_t> loaded;
    auto load_once = [&](int t, int64_t rows) {
        const uint64_t k = ((uint64_t) (uint32_t) t << 32) | (uint64_t) rows;
        if (loaded.insert(k).second) basalt::prefill::mmq::load(t, rows);
    };
    // Vendored MMQ error paths throw (SM89 adaptation of ck/GGML_ABORT/
    // ggml_cuda_error): catch here and degrade to the caller's fallback
    // instead of dying - a server must never exit on an MMQ failure.
    basalt::prefill::mmq::clear_failed();
    try {
    load_once((int) tg, ffn);
    load_once((int) tu, ffn);
    load_once((int) td, N);
    GPU_CHECK(cudaMemcpyAsync(st.mmq_bnd, bounds.data(),
                              (size_t) (nd + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, S));
    GPU_CHECK(cudaMemcpyAsync(st.mmq_ids, sorted_rows.data(),
                              (size_t) n_entries * sizeof(int32_t), cudaMemcpyHostToDevice, S));
    basalt::prefill::mmq::iota((int32_t*) st.mmq_iota, n_entries, (void*) S);
    if (basalt::prefill::mmq::failed()) {
        mmq_fail_at = std::chrono::steady_clock::now();
        return false;
    }
    basalt::prefill::mmq::quantize(x, (const int32_t*) st.mmq_ids, st.mmq_xq, (int) tg, N, N,
                                   n_entries, (void*) S);
    if (basalt::prefill::mmq::failed() || cudaGetLastError() != cudaSuccess) {
        mmq_fail_at = std::chrono::steady_clock::now();
        return false;
    }
    GPU_CHECK(cudaMemsetAsync((uint8_t*) st.mmq_gu + 16 * gu_slot, 0, slack, S));
    GPU_CHECK(cudaMemsetAsync((uint8_t*) st.mmq_d + 16 * d_slot, 0, slack, S));
    const int strides_ok = 1;
    (void) strides_ok;
    uint8_t* gu_buf = (uint8_t*) st.mmq_gu;
    uint8_t* d_buf = (uint8_t*) st.mmq_d;
    float* gu_out = (float*) st.mmq_guout;
    float* d_out = (float*) st.mmq_dout;
    const int64_t GMAX = 16;
    // Pinned staging ring for group gathers: pageable async copies stage
    // through a driver bounce buffer at a few GB/s; staging the whole
    // group host->pinned (RAM speed) + one bulk async H2D overlaps far
    // better. Two slots rotated; per-slot event guards reuse.
    int mmq_rot = 0;
    auto stage_group = [&](uint8_t* dev_dst, size_t stride, size_t total_bytes,
                           auto&& fill_one) -> bool {
        const int slot = (mmq_rot++) & 1;
        if (st.mmq_pincap[slot] < total_bytes) {
            GPU_CHECK(cudaStreamSynchronize(S));
            void* nb = nullptr;
            if (cudaHostAlloc(&nb, total_bytes, cudaHostAllocDefault) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (st.mmq_pin[slot]) cudaFreeHost(st.mmq_pin[slot]);
            st.mmq_pin[slot] = nb;
            st.mmq_pincap[slot] = total_bytes;
            if (st.mmq_pinev[slot]) {
                cudaEventDestroy(st.mmq_pinev[slot]);
                st.mmq_pinev[slot] = nullptr;
            }
        }
        if (st.mmq_pinev[slot]) cudaEventSynchronize(st.mmq_pinev[slot]);
        uint8_t* pin = (uint8_t*) st.mmq_pin[slot];
        fill_one(pin, stride);
        if (cudaMemcpyAsync(dev_dst, pin, total_bytes, cudaMemcpyHostToDevice, S) !=
            cudaSuccess)
            return false;
        if (st.mmq_pinev[slot] == nullptr)
            cudaEventCreateWithFlags(&st.mmq_pinev[slot], cudaEventDisableTiming);
        cudaEventRecord(st.mmq_pinev[slot], S);
        return true;
    };
    // Pass 1: gather gate+up (+down, unused yet) per group; gate/up products.
    for (int64_t g0 = 0; g0 < nd; g0 += GMAX) {
        const int64_t gn = std::min(GMAX, nd - g0);
        const bool staged = stage_group(
            gu_buf, gu_slot, (size_t) gn * gu_slot, [&](uint8_t* pin, size_t stride) {
                for (int64_t q = 0; q < gn; ++q) {
                    const int32_t e = distinct[(size_t) (g0 + q)];
                    std::memcpy(pin + (size_t) q * stride, bg + (size_t) e * (size_t) sg,
                                gate_bytes);
                    std::memcpy(pin + (size_t) q * stride + gate_bytes,
                                bu + (size_t) e * (size_t) su, up_bytes);
                }
            });
        if (!staged) {
            for (int64_t q = 0; q < gn; ++q) {
                const int32_t e = distinct[(size_t) (g0 + q)];
                GPU_CHECK(cudaMemcpyAsync(gu_buf + (size_t) q * gu_slot,
                                          bg + (size_t) e * (size_t) sg, gate_bytes,
                                          cudaMemcpyHostToDevice, S));
                GPU_CHECK(cudaMemcpyAsync(gu_buf + (size_t) q * gu_slot + gate_bytes,
                                          bu + (size_t) e * (size_t) su, up_bytes,
                                          cudaMemcpyHostToDevice, S));
            }
        }
        if (cudaGetLastError() != cudaSuccess) return false;
        if (bounds[(size_t) (g0 + gn)] <= bounds[(size_t) g0]) continue;
        basalt::prefill::mmq::Product pg;
        pg.w = gu_buf;
        pg.type = (int) tg;
        pg.w_rows = ffn;
        pg.w_cols = N;
        pg.expert_bytes = gu_slot;
        pg.n = (int) gn;
        pg.xq = st.mmq_xq;
        pg.bounds = (const int32_t*) st.mmq_bnd + g0;
        pg.ids = (const int32_t*) st.mmq_iota;
        pg.total_rows = n_entries;
        pg.max_rows = max_rows;
        pg.dst = gu_out;
        pg.ld_dst = 2 * ffn;
        ctx.run(pg, (void*) S);
        basalt::prefill::mmq::Product pu = pg;
        pu.w = gu_buf + gate_bytes;
        pu.type = (int) tu;
        pu.dst = gu_out + ffn;
        ctx.run(pu, (void*) S);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    // Pass 2: fused SwiGLU + q8_1 quantize over all sorted rows.
    basalt::prefill::mmq::swiglu_clamped_quantize(gu_out, nullptr, st.mmq_xq2, (int) td,
                                                  n_entries, ffn, 0.0f, (void*) S, nullptr, true);
    if (cudaGetLastError() != cudaSuccess) return false;
    // Pass 3: re-gather down per group; down products.
    for (int64_t g0 = 0; g0 < nd; g0 += GMAX) {
        const int64_t gn = std::min(GMAX, nd - g0);
        if (bounds[(size_t) (g0 + gn)] <= bounds[(size_t) g0]) continue;
        const bool staged_d = stage_group(
            d_buf, d_slot, (size_t) gn * d_slot, [&](uint8_t* pin, size_t stride) {
                for (int64_t q = 0; q < gn; ++q) {
                    const int32_t e = distinct[(size_t) (g0 + q)];
                    std::memcpy(pin + (size_t) q * stride, bd + (size_t) e * (size_t) sd,
                                down_bytes);
                }
            });
        if (!staged_d) {
            for (int64_t q = 0; q < gn; ++q) {
                const int32_t e = distinct[(size_t) (g0 + q)];
                GPU_CHECK(cudaMemcpyAsync(d_buf + (size_t) q * d_slot,
                                          bd + (size_t) e * (size_t) sd,
                                          down_bytes, cudaMemcpyHostToDevice, S));
            }
        }
        if (cudaGetLastError() != cudaSuccess) return false;
        basalt::prefill::mmq::Product pd;
        pd.w = d_buf;
        pd.type = (int) td;
        pd.w_rows = N;
        pd.w_cols = ffn;
        pd.expert_bytes = d_slot;
        pd.n = (int) gn;
        pd.xq = st.mmq_xq2;
        pd.bounds = (const int32_t*) st.mmq_bnd + g0;
        pd.ids = (const int32_t*) st.mmq_iota;
        pd.total_rows = n_entries;
        pd.max_rows = max_rows;
        pd.dst = d_out;
        pd.ld_dst = N;
        ctx.run(pd, (void*) S);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    GPU_CHECK(cudaMemcpyAsync(st.pybuf, st.mmq_dout,
                              (size_t) n_entries * (size_t) N * sizeof(float),
                              cudaMemcpyDeviceToHost, S));
    GPU_CHECK(cudaStreamSynchronize(S));
    if (basalt::prefill::mmq::failed()) {
        mmq_fail_at = std::chrono::steady_clock::now();
        return false;
    }
    for (int64_t s = 0; s < n_entries; ++s) {
        const int64_t entry = order[(size_t) s];
        std::memcpy(y_down + (size_t) entry * N, (const float*) st.pybuf + (size_t) s * N,
                    (size_t) N * sizeof(float));
    }
    } catch (...) {
        mmq_fail_at = std::chrono::steady_clock::now();
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

// ---- GPU KV cache + attention (step_batch) ----
// KV block formats: Q4_0 (18B/32: f16 scale + 4-bit codes, value =
// scale*(nibble-8)) by default — halves GPU KV bytes vs Q8_0 (34B/32),
// matching Basalt's daily --kv q4_0 class; SM89_GPU_KV_Q4=0 selects Q8_0.
// Both quantize sites and the attention kernel read the same env.
static bool gpu_kv_q4() {
    static const bool yes = [] {
        const char* e = std::getenv("SM89_GPU_KV_Q4");
        return !(e && e[0] == '0');
    }();
    return yes;
}
template<bool Q4>
__device__ inline float kv_dequant_t(const uint8_t* block, int i) {
    if constexpr (Q4) {
        const uint8_t* blk = block + (i >> 5) * 18;
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        const uint8_t byte = blk[2 + ((i & 31) >> 1)];
        const int nib = (i & 1) ? (byte >> 4) : (byte & 0xF);
        return d * (float) (nib - 8);
    } else {
        const uint8_t* blk = block + (i >> 5) * 34;
        return __half2float(*reinterpret_cast<const __half*>(blk)) *
               (float) ((const int8_t*) blk)[2 + (i & 31)];
    }
}

template<bool Q4>
__global__ void attn_kv_kernel(const float* __restrict__ Q, const uint8_t* __restrict__ K,
                               const uint8_t* __restrict__ V, const int32_t* __restrict__ sel,
                               const int32_t* __restrict__ counts, float* __restrict__ out,
                               int NH, int NKV, int HD, int width) {
    extern __shared__ float sh[];
    float* scores = sh;
    float* qsh = sh + width;
    __shared__ float red[8];
    const int tid = threadIdx.x;
    const int b = blockIdx.x / NH;
    const int h = blockIdx.x - b * NH;
    const int kvh = h / (NH / NKV);
    const int cnt = counts[b];
    if (tid < HD) qsh[tid] = Q[((size_t) b * NH + h) * HD + tid];
    __syncthreads();
    const float scale = 1.0f / sqrtf((float) HD);
    const uint8_t* kb_base = K + ((size_t) h * 0);  // placeholder to keep refs simple
    (void) kb_base;
    for (int c = tid; c < cnt; c += (int) blockDim.x) {
        const int cell = sel[(size_t) b * width + c];
        const uint8_t* krow = K + (((size_t) cell * NKV) + kvh) * (HD / 32) * (Q4 ? 18 : 34);
        float d = 0.0f;
        for (int i = 0; i < HD; ++i) d += qsh[i] * kv_dequant_t<Q4>(krow, i);
        scores[c] = d * scale;
    }
    __syncthreads();
    // block max over scores[0..cnt)
    float mx = -1e30f;
    for (int c = tid; c < cnt; c += (int) blockDim.x) mx = fmaxf(mx, scores[c]);
    // warp reduce max
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = lane < 8 ? red[lane] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    mx = red[0];
    float sum = 0.0f;
    for (int c = tid; c < cnt; c += (int) blockDim.x) {
        float e = expf(scores[c] - mx);
        scores[c] = e;
        sum += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = lane < 8 ? red[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float inv_sum = 1.0f / red[0];
    float* orow = out + ((size_t) b * NH + h) * HD;
    for (int i = tid; i < HD; i += (int) blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < cnt; ++c) {
            const int cell = sel[(size_t) b * width + c];
            const uint8_t* vrow = V + (((size_t) cell * NKV) + kvh) * (HD / 32) * (Q4 ? 18 : 34);
            acc += scores[c] * kv_dequant_t<Q4>(vrow, i);
        }
        orow[i] = acc * inv_sum;
    }
}

bool sm89_gpu_kv_upload(int layer, int64_t cell0, const uint8_t* k_q8, const uint8_t* v_q8,
                        int64_t n_rows, int64_t nkv, int64_t hd) {
    GpuState& st = state();
    if (!st.ok || layer < 0 || n_rows <= 0) return false;
    static const int64_t cap_cells = [] {
        const char* e = std::getenv("SM89_GPU_KV_CELLS");
        return e ? (int64_t) std::atoll(e) : (int64_t) 65536;
    }();
    if (cell0 + n_rows > cap_cells) return false;
    if ((int64_t) st.kv.size() <= layer) st.kv.resize((size_t) layer + 1);
    GpuState::KvLayer& L = st.kv[(size_t) layer];
    const int64_t bpc = nkv * (hd / 32) * (gpu_kv_q4() ? 18 : 34);  // bytes per cell
    const int64_t need = cell0 + n_rows;
    if (need > L.cap_cells) {
        int64_t newcap = L.cap_cells ? L.cap_cells * 2 : 1024;
        while (newcap < need) newcap *= 2;
        if (newcap > cap_cells) newcap = cap_cells;
        void* nk = nullptr;
        void* nv = nullptr;
        if (cudaMalloc(&nk, (size_t) (newcap * bpc)) != cudaSuccess) return false;
        if (cudaMalloc(&nv, (size_t) (newcap * bpc)) != cudaSuccess) {
            cudaFree(nk);
            return false;
        }
        if (L.k && L.cap_cells > 0) {
            cudaMemcpy(nk, L.k, (size_t) (L.cap_cells * bpc), cudaMemcpyDeviceToDevice);
            cudaMemcpy(nv, L.v, (size_t) (L.cap_cells * bpc), cudaMemcpyDeviceToDevice);
        }
        if (L.k) cudaFree(L.k);
        if (L.v) cudaFree(L.v);
        L.k = nk;
        L.v = nv;
        L.cap_cells = newcap;
    }
    if (cudaMemcpyAsync((uint8_t*) L.k + (size_t) cell0 * bpc, k_q8, (size_t) (n_rows * bpc),
                        cudaMemcpyHostToDevice, 0) != cudaSuccess)
        return false;
    if (cudaMemcpyAsync((uint8_t*) L.v + (size_t) cell0 * bpc, v_q8, (size_t) (n_rows * bpc),
                        cudaMemcpyHostToDevice, 0) != cudaSuccess)
        return false;
    return true;
}

bool sm89_gpu_attention(int layer, const float* Q, int64_t B, int64_t NH, int64_t NKV, int64_t HD,
                        const int32_t* sel, const int32_t* counts, int64_t width, float* out) {
    GpuState& st = state();
    if (!st.ok || layer < 0 || layer >= (int64_t) st.kv.size()) return false;
    GpuState::KvLayer& L = st.kv[(size_t) layer];
    if (!L.k || !L.v) return false;
    if (!ensure_buffer(&st.xbuf, &st.xcap, (size_t) (B * NH * HD) * sizeof(float))) return false;
    if (!ensure_buffer(&st.ybuf, &st.ycap, (size_t) (B * NH * HD) * sizeof(float))) return false;
    if (!ensure_buffer(&st.selbuf, &st.selcap, (size_t) (B * width) * sizeof(int32_t))) return false;
    if (!ensure_buffer(&st.cntbuf, &st.cntcap, (size_t) B * sizeof(int32_t))) return false;
    const bool use_pin =
        ensure_pinned(&st.pxbuf, &st.pxcap, (size_t) (B * NH * HD) * sizeof(float)) &&
        ensure_pinned(&st.pybuf, &st.pycap, (size_t) (B * NH * HD) * sizeof(float));
    const float* qsrc = Q;
    if (use_pin) {
        std::memcpy(st.pxbuf, Q, (size_t) (B * NH * HD) * sizeof(float));
        qsrc = (const float*) st.pxbuf;
    }
    GPU_CHECK(cudaMemcpyAsync(st.xbuf, qsrc, (size_t) (B * NH * HD) * sizeof(float),
                              cudaMemcpyHostToDevice, 0));
    GPU_CHECK(cudaMemcpyAsync(st.selbuf, sel, (size_t) (B * width) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, 0));
    GPU_CHECK(cudaMemcpyAsync(st.cntbuf, counts, (size_t) B * sizeof(int32_t),
                              cudaMemcpyHostToDevice, 0));
    const int shared_bytes = (int) ((width + HD) * sizeof(float));
    if (gpu_kv_q4()) {
        attn_kv_kernel<true><<<(int) (B * NH), 256, shared_bytes>>>(
            (const float*) st.xbuf, (const uint8_t*) L.k, (const uint8_t*) L.v,
            (const int32_t*) st.selbuf, (const int32_t*) st.cntbuf, (float*) st.ybuf, (int) NH,
            (int) NKV, (int) HD, (int) width);
    } else {
        attn_kv_kernel<false><<<(int) (B * NH), 256, shared_bytes>>>(
            (const float*) st.xbuf, (const uint8_t*) L.k, (const uint8_t*) L.v,
            (const int32_t*) st.selbuf, (const int32_t*) st.cntbuf, (float*) st.ybuf, (int) NH,
            (int) NKV, (int) HD, (int) width);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    GPU_CHECK(cudaMemcpyAsync(use_pin ? st.pybuf : (void*) out, st.ybuf,
                              (size_t) (B * NH * HD) * sizeof(float), cudaMemcpyDeviceToHost, 0));
    GPU_CHECK(cudaStreamSynchronize(0));
    if (use_pin) std::memcpy(out, st.pybuf, (size_t) (B * NH * HD) * sizeof(float));
    return true;
}

bool peek_resident(const void* host, size_t bytes, uint32_t type) {
    GpuState& st = state();
    auto it = st.uploads.find(host);
    return it != st.uploads.end() && it->second.bytes == bytes && it->second.type == type &&
           it->second.fp == content_fingerprint((const uint8_t*)host, bytes);
}

bool sm89_gpu_pin_range(const uint8_t* host, uint64_t bytes, uint32_t type) {
    GpuState& st = state();
    if (!st.ok) return false;
    void* dev = nullptr;
    return upload(host, (size_t)bytes, type, false, &dev);
}

bool sm89_gpu_promote_expert(uint32_t type, const uint8_t* slice, uint64_t bytes) {
    GpuState& st = state();
    if (!st.ok) return false;
    void* dev = nullptr;
    return upload(slice, (size_t)bytes, type, true, &dev);
}

// DP4A grouped path: opt-in (SM89_GPU_DP4A=1). Measured slower than float
// kernels in upload mode (209.9s vs 191.0s warm prefill3600 B=64, upload-bound);
// kept for resident-expert paths where upload churn is absent.
static bool dp4a_wanted() {
    static const bool yes = [] {
        const char* e = std::getenv("SM89_GPU_DP4A");
        return e && e[0] == '1';
    }();
    return yes;
}

static bool experts_matvec_gpu_impl(uint32_t type, const uint8_t* base,
                                    uint64_t expert_stride_bytes, const int32_t* ids,
                                    int64_t n_exp, int64_t rows_per, int64_t cols,
                                    const float* x, int64_t x_stride_elems, float* y,
                                    bool upload_misses, int64_t x_group) {
    GpuState& st = state();
    if (!st.ok) return false;
    const int rb = row_bytes_for(type, cols);
    if (rb <= 0 || n_exp <= 0) return false;
    using clk = std::chrono::steady_clock;
    const bool prof = prof_wanted();
    maybe_register_prof();
    auto t0 = clk::now();
    // Upload (or hit) each expert slice in the LRU expert cache. In
    // hit-only mode (upload_misses=false) bail out before touching anything
    // unless every slice is already resident.
    std::vector<void*> host_ptrs((size_t) n_exp);
    if (n_exp > 16384) return false;
    if (!upload_misses) {
        const size_t slice_bytes = (size_t)rows_per * rb;
        for (int64_t i = 0; i < n_exp; ++i) {
            const uint8_t* slice = base + (size_t)ids[i] * (size_t)expert_stride_bytes;
            if (!peek_resident(slice, slice_bytes, type)) return false;
        }
    }
    for (int64_t i = 0; i < n_exp; ++i) {
        const uint8_t* slice = base + (size_t)ids[i] * (size_t)expert_stride_bytes;
        if (!upload(slice, (size_t)rows_per * rb, type, true, &host_ptrs[i])) return false;
    }
    if (!ensure_buffer(&st.pbuf, &st.pcap, (size_t)n_exp * sizeof(void*))) return false;
    GPU_CHECK(cudaMemcpy(st.pbuf, host_ptrs.data(), (size_t)n_exp * sizeof(void*),
                         cudaMemcpyHostToDevice));
    const int64_t x_elems =
        x_stride_elems ? ((n_exp + x_group - 1) / x_group) * x_stride_elems : cols;
    if (!ensure_buffer(&st.xbuf, &st.xcap, (size_t)x_elems * sizeof(float))) return false;
    if (!ensure_buffer(&st.ybuf, &st.ycap, (size_t)(n_exp * rows_per) * sizeof(float)))
        return false;
    const bool use_pin = ensure_pinned(&st.pxbuf, &st.pxcap, (size_t)x_elems * sizeof(float)) &&
                         ensure_pinned(&st.pybuf, &st.pycap, (size_t)(n_exp * rows_per) * sizeof(float));
    if (use_pin) std::memcpy(st.pxbuf, x, (size_t)x_elems * sizeof(float));
    GPU_CHECK(cudaMemcpyAsync(st.xbuf, use_pin ? st.pxbuf : (const void*)x,
                              (size_t)x_elems * sizeof(float), cudaMemcpyHostToDevice, 0));
    const int warps_per_block = 8;
    const int64_t total_rows = n_exp * rows_per;
    const int grid = (int)((total_rows + warps_per_block - 1) / warps_per_block);
    bool dp4a_done = false;
    const bool dp4a_enabled = dp4a_wanted();
    if (dp4a_enabled && (type == 12 || type == 13) && cols % 256 == 0 &&
        (x_stride_elems == 0 || x_stride_elems == cols)) {
        const int64_t n_groups = x_stride_elems ? (n_exp + x_group - 1) / x_group : 1;
        const int64_t nblocks = cols / 256;
        if (ensure_buffer(&st.qbuf, &st.qcap, (size_t) (n_groups * cols)) &&
            ensure_buffer(&st.abuf, &st.acap, (size_t) (n_groups * nblocks) * sizeof(float)) &&
            ensure_buffer(&st.bsumbuf, &st.bsumcap,
                          (size_t) (n_groups * nblocks * 16) * sizeof(int16_t))) {
            quantize_q8k_kernel<<<(unsigned) (n_groups * nblocks), 256>>>(
                (const float*) st.xbuf, (int8_t*) st.qbuf, (float*) st.abuf,
                (int16_t*) st.bsumbuf, (int) cols, (int) nblocks);
            // x_stride==0: single shared x row -> all experts map to group 0.
            const int64_t eff_group = x_stride_elems ? x_group : n_exp;
            if (type == 13) {
                matvec_grouped_dp4a_kernel<13><<<grid, warps_per_block * 32>>>(
                    (const uint8_t* const*) st.pbuf, (const int8_t*) st.qbuf,
                    (const float*) st.abuf, (const int16_t*) st.bsumbuf, (float*) st.ybuf,
                    (int) rows_per, (int) cols, rb, (int) total_rows, (int) nblocks, (int) eff_group,
                    nullptr);
            } else {
                matvec_grouped_dp4a_kernel<12><<<grid, warps_per_block * 32>>>(
                    (const uint8_t* const*) st.pbuf, (const int8_t*) st.qbuf,
                    (const float*) st.abuf, (const int16_t*) st.bsumbuf, (float*) st.ybuf,
                    (int) rows_per, (int) cols, rb, (int) total_rows, (int) nblocks, (int) eff_group,
                    nullptr);
            }
            dp4a_done = cudaGetLastError() == cudaSuccess;
        }
    }
    if (dp4a_done) {
        // fall through to copies below
    } else if (type == 23) {
        matvec_grouped_kernel<23><<<grid, warps_per_block * 32>>>(
            (const uint8_t* const*)st.pbuf, (const float*)st.xbuf, (float*)st.ybuf,
            (int)rows_per, (int)cols, rb, (int)total_rows, (int)x_stride_elems, (int)x_group, nullptr);
    } else if (type == 13) {
        matvec_grouped_kernel<13><<<grid, warps_per_block * 32>>>(
            (const uint8_t* const*)st.pbuf, (const float*)st.xbuf, (float*)st.ybuf,
            (int)rows_per, (int)cols, rb, (int)total_rows, (int)x_stride_elems, (int)x_group, nullptr);
    } else if (type == 12) {
        matvec_grouped_kernel<12><<<grid, warps_per_block * 32>>>(
            (const uint8_t* const*)st.pbuf, (const float*)st.xbuf, (float*)st.ybuf,
            (int)rows_per, (int)cols, rb, (int)total_rows, (int)x_stride_elems, (int)x_group, nullptr);
    } else {
        return false;
    }
    GPU_CHECK(cudaMemcpyAsync(use_pin ? st.pybuf : (void*)y, st.ybuf,
                              (size_t)(total_rows) * sizeof(float), cudaMemcpyDeviceToHost, 0));
    GPU_CHECK(cudaStreamSynchronize(0));
    if (use_pin) std::memcpy(y, st.pybuf, (size_t)(total_rows) * sizeof(float));
    if (prof) {
        ProfEntry& P = g_prof[type & 15];
        P.calls++;
        P.bytes += (uint64_t)(total_rows * rb);
        P.d2h_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    }
    return true;
}

__global__ void silu_mul_kernel(float* __restrict__ g, const float* __restrict__ u,
                                int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) blockDim.x * gridDim.x) {
        const float gv = g[i];
        g[i] = (gv / (1.0f + expf(-gv))) * u[i];
    }
}

// Fused gate+up+silu+down expert chain: one x upload, one pointer-array
// upload, four launches, one sync. All-or-nothing residency check.
bool sm89_gpu_experts_chain(uint32_t tg, const uint8_t* bg, uint64_t sg,
                            uint32_t tu, const uint8_t* bu, uint64_t su,
                            uint32_t td, const uint8_t* bd, uint64_t sd,
                            const int32_t* ids, int64_t n_exp, int64_t ffn,
                            int64_t N, const float* x, float* y_down,
                            bool upload_misses) {
    GpuState& st = state();
    if (!st.ok || n_exp <= 0 || n_exp > 16384 || ffn <= 0 || N <= 0 || x == nullptr ||
        y_down == nullptr)
        return false;
    const int rb_g = row_bytes_for(tg, N);
    const int rb_u = row_bytes_for(tu, N);
    const int rb_d = row_bytes_for(td, ffn);
    if (rb_g <= 0 || rb_u <= 0 || rb_d <= 0) return false;
    if ((tg != 12 && tg != 13 && tg != 23) || (tu != 12 && tu != 13 && tu != 23) ||
        (td != 12 && td != 13 && td != 23))
        return false;
    const size_t bytes_g = (size_t) ffn * (size_t) rb_g;
    const size_t bytes_u = (size_t) ffn * (size_t) rb_u;
    const size_t bytes_d = (size_t) N * (size_t) rb_d;
    static const bool chain_timing = [] {
        const char* e = std::getenv("SM89_TIMING");
        return e && e[0] == '1';
    }();
    using cclk = std::chrono::steady_clock;
    static thread_local double t_up = 0, t_launch = 0, t_sync = 0;
    static thread_local int64_t t_calls = 0;
    const auto ct0 = chain_timing ? cclk::now() : cclk::time_point{};
    if (!upload_misses) {
        for (int64_t i = 0; i < n_exp; ++i) {
            if (!peek_resident(bg + (size_t) ids[i] * (size_t) sg, bytes_g, tg) ||
                !peek_resident(bu + (size_t) ids[i] * (size_t) su, bytes_u, tu) ||
                !peek_resident(bd + (size_t) ids[i] * (size_t) sd, bytes_d, td))
                return false;
        }
    }
    std::vector<void*> host_ptrs((size_t) 3 * (size_t) n_exp);
    for (int64_t i = 0; i < n_exp; ++i) {
        if (!upload(bg + (size_t) ids[i] * (size_t) sg, bytes_g, tg, true,
                    &host_ptrs[(size_t) i]) ||
            !upload(bu + (size_t) ids[i] * (size_t) su, bytes_u, tu, true,
                    &host_ptrs[(size_t) n_exp + (size_t) i]) ||
            !upload(bd + (size_t) ids[i] * (size_t) sd, bytes_d, td, true,
                    &host_ptrs[(size_t) 2 * (size_t) n_exp + (size_t) i]))
            return false;
    }
    const auto ct1 = chain_timing ? cclk::now() : cclk::time_point{};
    const int64_t gate_elems = n_exp * ffn;
    const int64_t down_elems = n_exp * N;
    if (!ensure_buffer(&st.pbuf, &st.pcap, (size_t) 3 * (size_t) n_exp * sizeof(void*)) ||
        !ensure_buffer(&st.xbuf, &st.xcap, (size_t) N * sizeof(float)) ||
        !ensure_buffer(&st.ybuf, &st.ycap, (size_t) down_elems * sizeof(float)) ||
        !ensure_buffer(&st.ch_g, &st.ch_gcap, (size_t) gate_elems * sizeof(float)) ||
        !ensure_buffer(&st.ch_u, &st.ch_ucap, (size_t) gate_elems * sizeof(float)))
        return false;
    const size_t pin_py = std::max((size_t) down_elems * sizeof(float),
                                   (size_t) 3 * (size_t) n_exp * sizeof(void*));
    if (!ensure_pinned(&st.pxbuf, &st.pxcap, (size_t) N * sizeof(float)) ||
        !ensure_pinned(&st.pybuf, &st.pycap, pin_py))
        return false;
    std::memcpy(st.pxbuf, x, (size_t) N * sizeof(float));
    GPU_CHECK(cudaMemcpyAsync(st.xbuf, st.pxbuf, (size_t) N * sizeof(float),
                              cudaMemcpyHostToDevice, 0));
    std::memcpy(st.pybuf, host_ptrs.data(),
                (size_t) 3 * (size_t) n_exp * sizeof(void*));
    GPU_CHECK(cudaMemcpyAsync(st.pbuf, st.pybuf,
                              (size_t) 3 * (size_t) n_exp * sizeof(void*),
                              cudaMemcpyHostToDevice, 0));
    auto launch_grouped = [&](uint32_t type, int64_t ptr_off, const float* xd,
                              float* yd, int64_t rows_per, int64_t cols,
                              int64_t total_rows) -> bool {
        const int rb = row_bytes_for(type, cols);
        if (rb <= 0) return false;
        const int grid = (int) ((total_rows + 7) / 8);
        const uint8_t* const* ptrs =
            (const uint8_t* const*) st.pbuf + (size_t) ptr_off;
        if (type == 23) {
            matvec_grouped_kernel<23><<<grid, 256>>>(ptrs, xd, yd, (int) rows_per,
                                                     (int) cols, rb, (int) total_rows, 0, 1,
                                                     nullptr);
        } else if (type == 13) {
            matvec_grouped_kernel<13><<<grid, 256>>>(ptrs, xd, yd, (int) rows_per,
                                                     (int) cols, rb, (int) total_rows, 0, 1,
                                                     nullptr);
        } else {
            matvec_grouped_kernel<12><<<grid, 256>>>(ptrs, xd, yd, (int) rows_per,
                                                     (int) cols, rb, (int) total_rows, 0, 1,
                                                     nullptr);
        }
        return cudaGetLastError() == cudaSuccess;
    };
    if (!launch_grouped(tg, 0, (const float*) st.xbuf, (float*) st.ch_g, ffn, N,
                        gate_elems) ||
        !launch_grouped(tu, n_exp, (const float*) st.xbuf, (float*) st.ch_u, ffn, N,
                        gate_elems))
        return false;
    silu_mul_kernel<<<(unsigned) ((gate_elems + 255) / 256), 256>>>(
        (float*) st.ch_g, (const float*) st.ch_u, gate_elems);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (!launch_grouped(td, 2 * n_exp, (const float*) st.ch_g, (float*) st.ybuf, N,
                        ffn, down_elems))
        return false;
    const auto ct2 = chain_timing ? cclk::now() : cclk::time_point{};
    GPU_CHECK(cudaMemcpyAsync(st.pybuf, st.ybuf, (size_t) down_elems * sizeof(float),
                              cudaMemcpyDeviceToHost, 0));
    GPU_CHECK(cudaStreamSynchronize(0));
    std::memcpy(y_down, st.pybuf, (size_t) down_elems * sizeof(float));
    if (chain_timing) {
        const auto ct3 = cclk::now();
        t_up += std::chrono::duration<double, std::milli>(ct1 - ct0).count();
        t_launch += std::chrono::duration<double, std::milli>(ct2 - ct1).count();
        t_sync += std::chrono::duration<double, std::milli>(ct3 - ct2).count();
        if (++t_calls % 2560 == 0) {
            std::fprintf(stderr,
                         "sm89-chain calls=%lld upload=%.1fms launch=%.1fms sync=%.1fms\n",
                         (long long) t_calls, t_up, t_launch, t_sync);
            t_up = t_launch = t_sync = 0;
        }
    }
    return true;
}

__global__ void fill_xidx_kernel(int32_t* __restrict__ out, int64_t n, int64_t group) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) blockDim.x * gridDim.x)
        out[i] = (int32_t) (i / group);
}

// Batched expert chain for step_batch: gate/up grouped over entry groups
// (device x_idx), device silu, down grouped; one sync. Adapted from
// sm89_gpu_experts_chain above for B-row batches.
bool sm89_gpu_experts_chain_batch(uint32_t tg, const uint8_t* bg, uint64_t sg,
                                  uint32_t tu, const uint8_t* bu, uint64_t su,
                                  uint32_t td, const uint8_t* bd, uint64_t sd,
                                  const int32_t* ids, int64_t n_entries,
                                  int64_t group_size, int64_t ffn, int64_t N,
                                  const float* x, float* y_down, bool upload_misses) {
    GpuState& st = state();
    if (!st.ok || n_entries <= 0 || n_entries > 16384 || group_size <= 0 ||
        n_entries % group_size != 0 || ffn <= 0 || N <= 0 || x == nullptr ||
        y_down == nullptr)
        return false;
    const int rb_g = row_bytes_for(tg, N);
    const int rb_u = row_bytes_for(tu, N);
    const int rb_d = row_bytes_for(td, ffn);
    if (rb_g <= 0 || rb_u <= 0 || rb_d <= 0) return false;
    if ((tg != 12 && tg != 13 && tg != 23) || (tu != 12 && tu != 13 && tu != 23) ||
        (td != 12 && td != 13 && td != 23))
        return false;
    const size_t bytes_g = (size_t) ffn * (size_t) rb_g;
    const size_t bytes_u = (size_t) ffn * (size_t) rb_u;
    const size_t bytes_d = (size_t) N * (size_t) rb_d;
    if (!upload_misses) {
        for (int64_t i = 0; i < n_entries; ++i) {
            if (!peek_resident(bg + (size_t) ids[i] * (size_t) sg, bytes_g, tg) ||
                !peek_resident(bu + (size_t) ids[i] * (size_t) su, bytes_u, tu) ||
                !peek_resident(bd + (size_t) ids[i] * (size_t) sd, bytes_d, td))
                return false;
        }
    }
    std::vector<void*> host_ptrs((size_t) 3 * (size_t) n_entries);
    for (int64_t i = 0; i < n_entries; ++i) {
        if (!upload(bg + (size_t) ids[i] * (size_t) sg, bytes_g, tg, true,
                    &host_ptrs[(size_t) i]) ||
            !upload(bu + (size_t) ids[i] * (size_t) su, bytes_u, tu, true,
                    &host_ptrs[(size_t) n_entries + (size_t) i]) ||
            !upload(bd + (size_t) ids[i] * (size_t) sd, bytes_d, td, true,
                    &host_ptrs[(size_t) 2 * (size_t) n_entries + (size_t) i]))
            return false;
    }
    const int64_t gate_elems = n_entries * ffn;
    const int64_t down_elems = n_entries * N;
    const int64_t x_elems = (n_entries / group_size) * N;
    if (!ensure_buffer(&st.pbuf, &st.pcap, (size_t) 3 * (size_t) n_entries * sizeof(void*)) ||
        !ensure_buffer(&st.xidxbuf, &st.xidxcap, (size_t) n_entries * sizeof(int32_t)) ||
        !ensure_buffer(&st.xbuf, &st.xcap, (size_t) x_elems * sizeof(float)) ||
        !ensure_buffer(&st.ybuf, &st.ycap, (size_t) down_elems * sizeof(float)) ||
        !ensure_buffer(&st.ch_g, &st.ch_gcap, (size_t) gate_elems * sizeof(float)) ||
        !ensure_buffer(&st.ch_u, &st.ch_ucap, (size_t) gate_elems * sizeof(float)))
        return false;
    const size_t pin_py = std::max((size_t) down_elems * sizeof(float),
                                   (size_t) 3 * (size_t) n_entries * sizeof(void*));
    if (!ensure_pinned(&st.pxbuf, &st.pxcap, (size_t) x_elems * sizeof(float)) ||
        !ensure_pinned(&st.pybuf, &st.pycap, pin_py))
        return false;
    std::memcpy(st.pxbuf, x, (size_t) x_elems * sizeof(float));
    GPU_CHECK(cudaMemcpyAsync(st.xbuf, st.pxbuf, (size_t) x_elems * sizeof(float),
                              cudaMemcpyHostToDevice, 0));
    std::memcpy(st.pybuf, host_ptrs.data(),
                (size_t) 3 * (size_t) n_entries * sizeof(void*));
    GPU_CHECK(cudaMemcpyAsync(st.pbuf, st.pybuf,
                              (size_t) 3 * (size_t) n_entries * sizeof(void*),
                              cudaMemcpyHostToDevice, 0));
    fill_xidx_kernel<<<(unsigned) ((n_entries + 255) / 256), 256>>>(
        (int32_t*) st.xidxbuf, n_entries, group_size);
    if (cudaGetLastError() != cudaSuccess) return false;
    auto launch_grouped_b = [&](uint32_t type, int64_t ptr_off, const float* xd,
                                float* yd, int64_t rows_per, int64_t cols,
                                int64_t total_rows, int64_t x_stride,
                                const int32_t* x_idx) -> bool {
        const int rb = row_bytes_for(type, cols);
        if (rb <= 0) return false;
        const int grid = (int) ((total_rows + 7) / 8);
        const uint8_t* const* ptrs =
            (const uint8_t* const*) st.pbuf + (size_t) ptr_off;
        if (type == 23) {
            matvec_grouped_kernel<23><<<grid, 256>>>(ptrs, xd, yd, (int) rows_per,
                                                     (int) cols, rb, (int) total_rows,
                                                     (int) x_stride, 1, x_idx);
        } else if (type == 13) {
            matvec_grouped_kernel<13><<<grid, 256>>>(ptrs, xd, yd, (int) rows_per,
                                                     (int) cols, rb, (int) total_rows,
                                                     (int) x_stride, 1, x_idx);
        } else {
            matvec_grouped_kernel<12><<<grid, 256>>>(ptrs, xd, yd, (int) rows_per,
                                                     (int) cols, rb, (int) total_rows,
                                                     (int) x_stride, 1, x_idx);
        }
        return cudaGetLastError() == cudaSuccess;
    };
    if (!launch_grouped_b(tg, 0, (const float*) st.xbuf, (float*) st.ch_g, ffn, N,
                          gate_elems, N, (const int32_t*) st.xidxbuf) ||
        !launch_grouped_b(tu, n_entries, (const float*) st.xbuf, (float*) st.ch_u, ffn, N,
                          gate_elems, N, (const int32_t*) st.xidxbuf))
        return false;
    silu_mul_kernel<<<(unsigned) ((gate_elems + 255) / 256), 256>>>(
        (float*) st.ch_g, (const float*) st.ch_u, gate_elems);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (!launch_grouped_b(td, 2 * n_entries, (const float*) st.ch_g, (float*) st.ybuf, N,
                          ffn, down_elems, ffn, nullptr))
        return false;
    GPU_CHECK(cudaMemcpyAsync(st.pybuf, st.ybuf, (size_t) down_elems * sizeof(float),
                              cudaMemcpyDeviceToHost, 0));
    GPU_CHECK(cudaStreamSynchronize(0));
    std::memcpy(y_down, st.pybuf, (size_t) down_elems * sizeof(float));
    return true;
}

bool sm89_gpu_experts_matvec(uint32_t type, const uint8_t* base,
                             uint64_t expert_stride_bytes, const int32_t* ids,
                             int64_t n_exp, int64_t rows_per, int64_t cols,
                             const float* x, int64_t x_stride_elems, float* y,
                             bool upload_misses) {
    return experts_matvec_gpu_impl(type, base, expert_stride_bytes, ids, n_exp, rows_per,
                                   cols, x, x_stride_elems, y, upload_misses, 1);
}

bool sm89_gpu_experts_matvec_flat(uint32_t type, const uint8_t* base,
                                  uint64_t expert_stride_bytes, const int32_t* ids,
                                  int64_t n_exp, int64_t group_size, int64_t rows_per,
                                  int64_t cols, const float* x, int64_t x_group_stride,
                                  float* y, bool upload_misses) {
    if (group_size <= 0) return false;
    return experts_matvec_gpu_impl(type, base, expert_stride_bytes, ids, n_exp, rows_per,
                                   cols, x, x_group_stride, y, upload_misses, group_size);
}

bool sm89_gpu_expert_resident(const uint8_t* slice, uint64_t bytes, uint32_t type) {
    return peek_resident(slice, (size_t) bytes, type);
}

bool sm89_gpu_experts_launch_resident(uint32_t type, const uint8_t* base,
                                      uint64_t expert_stride_bytes, const int32_t* ids,
                                      const int32_t* x_idx, int64_t n_sub, int64_t rows_per,
                                      int64_t cols, const float* x, int64_t x_stride) {
    GpuState& st = state();
    if (!st.ok || st.split_pending || n_sub <= 0) return false;
    const int rb = row_bytes_for(type, cols);
    if (rb <= 0) return false;
    std::vector<void*> host_ptrs((size_t) n_sub);
    for (int64_t i = 0; i < n_sub; ++i) {
        const uint8_t* slice = base + (size_t) ids[i] * (size_t) expert_stride_bytes;
        if (!upload(slice, (size_t) rows_per * rb, type, true, &host_ptrs[i])) return false;
    }
    if (!ensure_buffer(&st.pbuf, &st.pcap, (size_t) n_sub * sizeof(void*))) return false;
    if (!ensure_buffer(&st.xidxbuf, &st.xidxcap, (size_t) n_sub * sizeof(int32_t))) return false;
    GPU_CHECK(cudaMemcpy(st.pbuf, host_ptrs.data(), (size_t) n_sub * sizeof(void*),
                         cudaMemcpyHostToDevice));
    GPU_CHECK(cudaMemcpy(st.xidxbuf, x_idx, (size_t) n_sub * sizeof(int32_t),
                         cudaMemcpyHostToDevice));
    int64_t max_xg = 0;
    for (int64_t i = 0; i < n_sub; ++i) max_xg = std::max(max_xg, (int64_t) x_idx[i]);
    const int64_t x_elems = x_stride ? (max_xg + 1) * x_stride : cols;
    if (!ensure_buffer(&st.xbuf, &st.xcap, (size_t) x_elems * sizeof(float))) return false;
    if (!ensure_buffer(&st.ybuf, &st.ycap, (size_t) (n_sub * rows_per) * sizeof(float)))
        return false;
    const bool use_pin =
        ensure_pinned(&st.pxbuf, &st.pxcap, (size_t) x_elems * sizeof(float)) &&
        ensure_pinned(&st.pybuf, &st.pycap, (size_t) (n_sub * rows_per) * sizeof(float));
    if (use_pin) std::memcpy(st.pxbuf, x, (size_t) x_elems * sizeof(float));
    GPU_CHECK(cudaMemcpyAsync(st.xbuf, use_pin ? st.pxbuf : (const void*) x,
                              (size_t) x_elems * sizeof(float), cudaMemcpyHostToDevice, 0));
    const int warps_per_block = 8;
    const int64_t total_rows = n_sub * rows_per;
    const int grid = (int) ((total_rows + warps_per_block - 1) / warps_per_block);
    bool dp4a_done = false;
    if (dp4a_wanted() && (type == 12 || type == 13) && cols % 256 == 0 &&
        (x_stride == 0 || x_stride == cols)) {
        const int64_t n_groups = x_stride ? (max_xg + 1) : 1;
        const int64_t nblocks = cols / 256;
        if (ensure_buffer(&st.qbuf, &st.qcap, (size_t) (n_groups * cols)) &&
            ensure_buffer(&st.abuf, &st.acap, (size_t) (n_groups * nblocks) * sizeof(float)) &&
            ensure_buffer(&st.bsumbuf, &st.bsumcap,
                          (size_t) (n_groups * nblocks * 16) * sizeof(int16_t))) {
            quantize_q8k_kernel<<<(unsigned) (n_groups * nblocks), 256>>>(
                (const float*) st.xbuf, (int8_t*) st.qbuf, (float*) st.abuf,
                (int16_t*) st.bsumbuf, (int) cols, (int) nblocks);
            if (type == 13) {
                matvec_grouped_dp4a_kernel<13><<<grid, warps_per_block * 32>>>(
                    (const uint8_t* const*) st.pbuf, (const int8_t*) st.qbuf,
                    (const float*) st.abuf, (const int16_t*) st.bsumbuf, (float*) st.ybuf,
                    (int) rows_per, (int) cols, rb, (int) total_rows, (int) nblocks, 1,
                    (const int32_t*) st.xidxbuf);
            } else {
                matvec_grouped_dp4a_kernel<12><<<grid, warps_per_block * 32>>>(
                    (const uint8_t* const*) st.pbuf, (const int8_t*) st.qbuf,
                    (const float*) st.abuf, (const int16_t*) st.bsumbuf, (float*) st.ybuf,
                    (int) rows_per, (int) cols, rb, (int) total_rows, (int) nblocks, 1,
                    (const int32_t*) st.xidxbuf);
            }
            dp4a_done = cudaGetLastError() == cudaSuccess;
        }
    }
    if (!dp4a_done) {
        if (type == 23) {
            matvec_grouped_kernel<23><<<grid, warps_per_block * 32>>>(
                (const uint8_t* const*) st.pbuf, (const float*) st.xbuf, (float*) st.ybuf,
                (int) rows_per, (int) cols, rb, (int) total_rows, (int) x_stride, 1,
                (const int32_t*) st.xidxbuf);
        } else if (type == 13) {
            matvec_grouped_kernel<13><<<grid, warps_per_block * 32>>>(
                (const uint8_t* const*) st.pbuf, (const float*) st.xbuf, (float*) st.ybuf,
                (int) rows_per, (int) cols, rb, (int) total_rows, (int) x_stride, 1,
                (const int32_t*) st.xidxbuf);
        } else if (type == 12) {
            matvec_grouped_kernel<12><<<grid, warps_per_block * 32>>>(
                (const uint8_t* const*) st.pbuf, (const float*) st.xbuf, (float*) st.ybuf,
                (int) rows_per, (int) cols, rb, (int) total_rows, (int) x_stride, 1,
                (const int32_t*) st.xidxbuf);
        } else {
            return false;
        }
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    st.split_pending = true;
    st.split_nsub = n_sub;
    st.split_rows = rows_per;
    return true;
}

void sm89_gpu_experts_split_finish(float* y, const int32_t* entries, int64_t n_sub,
                                   int64_t rows_per) {
    GpuState& st = state();
    if (!st.split_pending) return;
    const int64_t total = st.split_nsub * st.split_rows;
    std::vector<float> tmp;
    float* staging = nullptr;
    if (ensure_pinned(&st.pybuf, &st.pycap, (size_t) total * sizeof(float))) {
        staging = (float*) st.pybuf;
    } else {
        tmp.assign((size_t) total, 0.0f);
        staging = tmp.data();
    }
    cudaMemcpyAsync(staging, st.ybuf, (size_t) total * sizeof(float), cudaMemcpyDeviceToHost, 0);
    cudaStreamSynchronize(0);
    for (int64_t i = 0; i < n_sub; ++i)
        std::memcpy(y + (size_t) entries[i] * rows_per, staging + (size_t) i * rows_per,
                    (size_t) rows_per * sizeof(float));
    st.split_pending = false;
}

uint64_t sm89_gpu_resident_bytes() { return state().resident; }
