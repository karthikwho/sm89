#pragma once

#include <cstdint>
#include <functional>
#include <vector>

namespace sm89::kernels {

// ---- elementwise / norm ----

// out = rms_norm(x) * w   (w may be nullptr for unweighted)
void rms_norm(const float* x, const float* w, float* out, int64_t n, float eps);

// out += x (elementwise)
void add_inplace(float* out, const float* x, int64_t n);

// out = silu(gate) * up, in place on gate
void silu_mul(float* gate, const float* up, int64_t n);

// in-place softmax over n elements
void softmax(float* x, int64_t n);

// ---- linear algebra over (possibly quantized) weights ----

// y[rows] = W * x, where W is stored GGUF-style: dims[0]=cols (contiguous),
// dims[1]=rows; element (r,c) at flat index c + r*cols. `w` points at raw
// tensor bytes of ggml `type` (see dequant.hpp for supported types).
void matvec(const uint8_t* w, uint32_t type, int64_t rows, int64_t cols,
            const float* x, float* y);

// Batched matvec (Phase 4 speculative verification): computes
// y_batch[b] = W * x_batch[b] for b in [0, n_batch), where x_batch is
// [n_batch][cols] and y_batch is [n_batch][rows]. Each weight row is read
// once and dotted against every batch activation (hot in cache), instead
// of re-reading the matrix per token. Per-row arithmetic is identical to
// calling matvec() per batch element.
void matvec_batch(const uint8_t* w, uint32_t type, int64_t rows, int64_t cols,
                  const float* x_batch, int64_t n_batch, float* y_batch);

// Grouped MoE expert matvec (GPU when enabled, otherwise returns false):
// for each i in [0, n_exp): y[i*rows_per + r] = dot(W_{ids[i]} row r, x_i),
// W_e at base + e*expert_stride_bytes. x_stride_elems==0 shares one input
// vector across experts; otherwise expert i reads x + i*x_stride_elems.
bool experts_matvec(uint32_t type, const uint8_t* base, uint64_t expert_stride_bytes,
                    const int32_t* ids, int64_t n_exp, int64_t rows_per, int64_t cols,
                    const float* x, int64_t x_stride_elems, float* y);

// Grouped prefill experts via vendored MMQ tensor-core GEMM
// (SM89_MMQ_PREFILL=1; see src/mmq/). Same entry/output layout as
// experts_chain_batch. Returns false to fall back.
bool experts_mmq(uint32_t tg, const uint8_t* bg, uint64_t sg, uint32_t tu,
                 const uint8_t* bu, uint64_t su, uint32_t td, const uint8_t* bd,
                 uint64_t sd, const int32_t* ids, int64_t n_entries,
                 int64_t group_size, int64_t ffn, int64_t N, const float* x,
                 float* y_down);

// Fused expert chain for sequential decode (SM89_GPU_EXPERTS_CHAIN=1):
// gate+up grouped matvecs over shared x, device silu_mul, down grouped
// matvec over the gated activations, one host sync total. y_down layout
// [n_exp][N]. Returns false (zero writes guaranteed only when the GPU
// path cannot start) to fall back to separate experts_matvec calls.
bool experts_chain(uint32_t tg, const uint8_t* bg, uint64_t sg, uint32_t tu,
                   const uint8_t* bu, uint64_t su, uint32_t td, const uint8_t* bd,
                   uint64_t sd, const int32_t* ids, int64_t n_exp, int64_t ffn,
                   int64_t N, const float* x, float* y_down);

// Batched variant for step_batch: entries [0,n_entries) grouped by
// group_size rows sharing each x row (x_b = x + (i/group_size)*N).
// One GPU sync total. Falls back to experts_matvec_flat when unavailable.
bool experts_chain_batch(uint32_t tg, const uint8_t* bg, uint64_t sg, uint32_t tu,
                         const uint8_t* bu, uint64_t su, uint32_t td, const uint8_t* bd,
                         uint64_t sd, const int32_t* ids, int64_t n_entries,
                         int64_t group_size, int64_t ffn, int64_t N, const float* x,
                         float* y_down);

// Flattened grouped experts for batched steps: entries [0, n_exp) in order,
// entry i uses expert ids[i] and input x + (i / group_size) *
// x_group_stride_elems (x_group_stride==0 shares one input). E.g. gate/up
// for a batch of B positions x kk experts: n_exp=B*kk, group_size=kk,
// x=mixed[B][N], stride=N; down: group_size=1, stride=ffn over gated acts.
bool experts_matvec_flat(uint32_t type, const uint8_t* base, uint64_t expert_stride_bytes,
                         const int32_t* ids, int64_t n_exp, int64_t group_size,
                         int64_t rows_per, int64_t cols, const float* x,
                         int64_t x_group_stride_elems, float* y);

// Run fn(begin, end) over a partition of [0, n) on the persistent thread
// pool (serial when threads==1 or work_elems is below the pool threshold).
// fn must be safe to call concurrently on disjoint ranges.
void parallel_for_chunks(int64_t n, int64_t work_elems,
                         const std::function<void(int64_t, int64_t)>& fn);

// ---- rotary embeddings (MRoPE sections, text path: all sections use pos) ----
struct RopeSpec {
    int64_t dim = 64;
    int32_t sections[4] = {11, 11, 10, 0};
    double freq_base = 1e7;
};

// Apply RoPE in place to q [n_head_q][dim] and k [n_head_kv][dim] at position pos.
void rope_apply(float* q, float* k, int64_t pos, int64_t n_head_q, int64_t n_head_kv,
                const RopeSpec& spec);

// M-RoPE variant: pair i (of dim/2) takes position stream i%3 from pos3
// (t, h, w); angle exponent uses the global pair index (Basalt mrope.hpp).
void rope_apply_mrope(float* q, float* k, const int64_t pos3[3], int64_t n_head_q,
                      int64_t n_head_kv, const RopeSpec& spec);

// ---- gated delta-rule SSM (linear attention) ----
// State layout (owned by kernels.cpp): s is [heads][state_dim][head_dim]
// row-major, i.e. s[(h * state_dim + d) * head_dim + i].
struct DeltaState {
    std::vector<float> s;
};

// One recurrent step for all heads (already convolutional/silu'd q,k,v inputs):
//   decay g_t = exp(log_decay) per head; beta per head in (0,1).
//   kv_mem = S^T k ; delta = beta * (v - kv_mem); S = S*decay + k (x) delta
//   out = S_new^T q   (scaled by 1/sqrt(head_dim) applied by caller via q pre-scale if desired)
// Implementations must match docs/KERNEL_SEMANTICS.md (written alongside).
void gated_delta_step(DeltaState& st, const float* q, const float* k, const float* v,
                      const float* beta, const float* decay, float* out,
                      int64_t heads, int64_t head_dim, int64_t state_dim);

// Causal depthwise conv1d for SSM input projection output:
//   x: [channels][time] is processed token-by-token by the caller via the
//   one-step form: out_ch = sum_{i<kernel} w[ch][i] * hist[ch][i], then hist shifts.
void causal_conv1d_step(const float* x, const float* w, const float* bias,
                        float* hist /* [channels][kernel-1], oldest first */, float* out,
                        int64_t channels, int64_t kernel);

}  // namespace sm89::kernels
