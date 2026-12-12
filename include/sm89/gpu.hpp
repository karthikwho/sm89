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

// Multi-projection dense matvec: y_i = W_i * x for all entries, sharing one
// x upload and one host sync (sequential decode issues several projections
// of the same activation per layer; one round-trip each dominated). All
// entries must share `cols`; types restricted to dense Q8_0/Q6_K for now.
// All-or-nothing: returns false (nothing written) on any unsupported entry.
struct GpuMvEntry {
    uint32_t type;
    const uint8_t* w;
    int64_t rows;
    float* y;
};
bool sm89_gpu_matvec_multi(const GpuMvEntry* entries, int64_t n, int64_t cols,
                           const float* x);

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

// Fused MoE router: dense gate projection + softmax + stable top-k in one
// GPU round-trip (was matvec sync + CPU softmax/top-k). Softmax/top-k use
// float expf (CPU reference uses double); selections can differ on exact
// ties. rows (expert_count) must be <= 256. Returns false to fall back.
bool sm89_gpu_router(uint32_t type, const uint8_t* w, int64_t rows, int64_t cols,
                     const float* x, int64_t kk, int32_t* ids_out, float* wts_out);

// Shared-expert chain: gate/up matvecs over x, device silu_mul, down
// matvec, plus the scalar gate dot (gate_row . x) — one sync total.
// Types must be dense Q8_0/Q6_K. Returns false to fall back.
bool sm89_gpu_shared_chain(uint32_t tg, const uint8_t* wg, int64_t rows_g,
                           uint32_t tu, const uint8_t* wu, int64_t rows_u,
                           uint32_t td, const uint8_t* wd, int64_t N,
                           const float* x, const float* gate_row,
                           float* sdown_out, float* sg_out);

// Fused expert chain (gate+up+silu+down, one sync; see kernels.hpp).
bool sm89_gpu_experts_chain(uint32_t tg, const uint8_t* bg, uint64_t sg,
                            uint32_t tu, const uint8_t* bu, uint64_t su,
                            uint32_t td, const uint8_t* bd, uint64_t sd,
                            const int32_t* ids, int64_t n_exp, int64_t ffn,
                            int64_t N, const float* x, float* y_down,
                            bool upload_misses);

// Batched expert chain for step_batch verify/prefill: entries grouped by
// (row,slot); entry i reads x row (i/group_size). Gate/up grouped, device
// silu, down grouped — one sync. y_down layout [entries][N].
bool sm89_gpu_experts_chain_batch(uint32_t tg, const uint8_t* bg, uint64_t sg,
                                  uint32_t tu, const uint8_t* bu, uint64_t su,
                                  uint32_t td, const uint8_t* bd, uint64_t sd,
                                  const int32_t* ids, int64_t n_entries,
                                  int64_t group_size, int64_t ffn, int64_t N,
                                  const float* x, float* y_down, bool upload_misses);

// Grouped prefill experts via vendored MMQ (Basalt-Ada src/prefill/mmq,
// MIT): activations q8_1-quantized in sorted-entry order, distinct expert
// weights gathered host->device per 16-expert group, gate/up/down MMQ
// products with fused SwiGLU quantize between. y_down layout
// [entries][N] in entry order. False on any unsupported type/shape.
bool sm89_gpu_mmq_experts(uint32_t tg, const uint8_t* bg, uint64_t sg,
                          uint32_t tu, const uint8_t* bu, uint64_t su,
                          uint32_t td, const uint8_t* bd, uint64_t sd,
                          const int32_t* ids, int64_t n_entries,
                          int64_t group_size, int64_t ffn, int64_t N,
                          const float* x, float* y_down);

// GPU-resident KV cache (Q8_0 blocks: {f16 scale, int8[32]} per 32-elem
// chunk) for step_batch attention. kv_upload appends n_rows cells starting
// at cell0 for one attention layer; buffers grow to a cell cap (env
// SM89_GPU_KV_CELLS, default 65536) and fail (false) beyond it.
// Layout per buffer: [cell][nkv][hd/32][34] bytes.
bool sm89_gpu_kv_upload(int layer, int64_t cell0, const uint8_t* k_q8,
                        const uint8_t* v_q8, int64_t n_rows, int64_t nkv, int64_t hd);

// Dense attention over resident KV: Q[B][NH][HD] f32 (host), sel[B][width]
// int32 cell indices + counts[B]; writes out[B][NH][HD] f32 (host).
// Gate sigmoid is NOT applied (caller applies it). Returns false to fall
// back to CPU attention.
bool sm89_gpu_attention(int layer, const float* Q, int64_t B, int64_t NH, int64_t NKV,
                        int64_t HD, const int32_t* sel, const int32_t* counts,
                        int64_t width, float* out);

// Flattened variant: entry i reads x + (i / group_size) * x_group_stride.
bool sm89_gpu_experts_matvec_flat(uint32_t type, const uint8_t* base,
                                  uint64_t expert_stride_bytes, const int32_t* ids,
                                  int64_t n_exp, int64_t group_size, int64_t rows_per,
                                  int64_t cols, const float* x, int64_t x_group_stride,
                                  float* y, bool upload_misses);

// Split-expert execution: peek residency of one expert slice.
bool sm89_gpu_expert_resident(const uint8_t* slice, uint64_t bytes, uint32_t type);

// Launch the grouped kernel for a resident subset of entries (async: no
// copy-out/sync yet). x_idx[i] is entry i's x-group index. Only one split
// may be pending at a time. Finish copies results into y at entry offsets.
bool sm89_gpu_experts_launch_resident(uint32_t type, const uint8_t* base,
                                      uint64_t expert_stride_bytes, const int32_t* ids,
                                      const int32_t* x_idx, int64_t n_sub, int64_t rows_per,
                                      int64_t cols, const float* x, int64_t x_stride);
void sm89_gpu_experts_split_finish(float* y, const int32_t* entries, int64_t n_sub,
                                   int64_t rows_per);

// Pin a weight range in VRAM permanently (never evicted; dense-cache path).
// Used for the blk.40 MTP expert slices so draft steps never touch CPU.
bool sm89_gpu_pin_range(const uint8_t* host, uint64_t bytes, uint32_t type);

// Upload one expert slice into the LRU cache (promotion after CPU compute).
// Returns false if it does not fit / GPU unavailable.
bool sm89_gpu_promote_expert(uint32_t type, const uint8_t* slice, uint64_t bytes);

// Total bytes currently held in the device upload cache (diagnostics).
uint64_t sm89_gpu_resident_bytes();

// GPU gated-delta recurrence step with device-resident state per layer.
// Mirrors kernels::gated_delta_step numerics exactly (d-ascending sums;
// `g` is the host-computed exp decay per head). State is uploaded from
// host_state on first use; afterwards the device copy is authoritative
// until sm89_gpu_ssm_to_host. q/k: [heads][state_dim], v/out:
// [heads][head_dim], beta/g: [heads]. Returns false (CPU fallback) when
// unsupported (head_dim > 128, layer >= 128, GPU unavailable).
bool sm89_gpu_delta_step(int layer, const float* host_state_init, const float* q,
                         const float* k, const float* v, const float* beta,
                         const float* g, float* out, int64_t heads,
                         int64_t head_dim, int64_t state_dim);
void sm89_gpu_ssm_to_host(int layer, float* host_state, int64_t elems);
// (Re)seed a device SSM state slot from host (async). Slots >=128 are
// verify scratch (step_batch), never touched by step_token.
bool sm89_gpu_ssm_seed(int layer, const float* host_state, int64_t elems);
// Batched delta over B rows against pre-seeded device state (one launch).
bool sm89_gpu_delta_batch(int layer, const float* q, const float* k, const float* v,
                          const float* beta, const float* g, float* out, int64_t B,
                          int64_t heads, int64_t head_dim, int64_t state_dim);
// Fused SSM prep for step_batch: causal conv1d (kernel 4 taps over rows,
// hist in/out) + SiLU + per-head L2 normalize + q/k expand. qkv rows have
// stride qkv_ld floats; hist_io holds channels*3 floats in/out.
// qexp_out/kexp_out: [B][ssm_v][state]; v_out: [B][ssm_v*state] (convout tail).
bool sm89_gpu_ssm_prep(const float* qkv, int64_t B, int64_t channels, int64_t qkv_ld,
                       const float* convw, float* hist_io, float* qexp_out,
                       float* kexp_out, float* v_out, int64_t ssm_k, int64_t ssm_v,
                       int64_t state, float eps);

// GPU hc_read chain from CPU-computed xn (rms_norm stays on CPU: the
// sequential double sum is latency-bound on consumer FP64): down proj ->
// scale+silu -> up proj -> sigmoid mix with device-resident
// intermediates, one xn upload and one sync per call. Types must be
// dense Q8_0/Q6_K. inject_out (hc floats) written only when non-null.
// Returns false to fall back to the CPU hc_read.
bool sm89_gpu_hc_read(const float* xn, uint32_t down_type,
                      const uint8_t* down_w, int64_t n_lo, uint32_t up_type,
                      const uint8_t* up_w, int64_t up_rows, int64_t n_embd,
                      int64_t hc_dim, int64_t hc_lr, float* mixed,
                      float* inject_out);
void sm89_gpu_ssm_from_host(int layer, const float* host_state, int64_t elems);
void sm89_gpu_ssm_invalidate(int layer);
