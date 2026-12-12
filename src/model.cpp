// SM89 full forward pass for Qwen4-35B-A3B (GGUF arch "qwen4exp"), CPU,
// single sequence, greedy. Semantics transcribed from the reference graphs:
// llama.cpp src/models/qwen4exp.cpp (build_hc_mix/combine, build_layer_attn,
// build_layer_attn_linear, build_layer_ffn, build_ple, PLE hash in
// llm_graph_input_qwen4exp_ple::set_input) as mirrored by Basalt-Ada
// (src/models/qwen4exp/decode/layer.cpp, kernels/gr.hpp, kernels/qsa.hpp,
// kernels/ngram.hpp, kernels/ple.hpp). See docs/KERNEL_SEMANTICS.md for the
// primitive contracts this file codes against.
//
// Tensor-role map (raw GGUF names; fused tensors are split by row ranges,
// matching Basalt's converter tools/convert/model_sections.py:112-164):
//   attn_qkv_gate.weight [embd, conv_ch+val] rows [0,conv_ch)=qkv, [conv_ch,)=z gate
//   ssm_beta_alpha.weight [embd, 2*v]        rows [0,v)=beta, [v,2v)=alpha
//   hc_*_down_inject.weight [hc_dim, lr+hc]  rows [0,lr)=down, [lr,lr+hc)=inject
//   attn_q.weight [embd, 2*heads*hd]         per head: first hd = q, second hd = gate
// Trunk layers = block_count - nextn_predict_layers (41-1=40 here: 30 SSM +
// 10 full-attention at 3,7,...,39). blk.40 is the MTP draft block and is
// loaded in the index but NOT run by the main forward (Basalt drops it from
// the main pack the same way, tools/convert/model_sections.py:144-145).
//
// Types the frozen dequant.hpp does not cover (IQ4_XS=23 expert gate/up on
// layers 0-7, IQ4_NL=20 embeddings, Q6_K=14 output) are dequantized locally
// below; formulas verified bit-exact against Basalt tools/ggufq.py.

#include "sm89/model.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "sm89/dequant.hpp"
#include "sm89/gpu.hpp"
#include "sm89/kernels.hpp"

namespace sm89 {
namespace {

constexpr uint32_t kTypeIQ4NL = 20;
constexpr uint32_t kTypeIQ4XS = 23;
constexpr uint32_t kTypeQ6K = 14;

float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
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
            bits = s | ((uint32_t) shift << 23) | ((mant & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.f;
    std::memcpy(&f, &bits, 4);
    return f;
}

float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }
void silu_inplace(float* x, int64_t n) {
    kernels::parallel_for_chunks(n, n, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) x[i] = x[i] / (1.0f + std::exp(-x[i]));
    });
}
float softplusf(float x) {  // ggml_softplus_f32 form
    return x > 20.0f ? x : std::log1pf(std::exp(x));
}

// Block geometry for every type this model uses.
void type_geom(uint32_t t, int64_t* elems, uint64_t* bytes) {
    switch (t) {
        case 0: *elems = 1; *bytes = 4; return;      // F32
        case 1: *elems = 1; *bytes = 2; return;      // F16
        case 8: *elems = 32; *bytes = 34; return;    // Q8_0
        case 12: *elems = 256; *bytes = 144; return; // Q4_K
        case 13: *elems = 256; *bytes = 176; return; // Q5_K
        case 14: *elems = 256; *bytes = 210; return; // Q6_K
        case kTypeIQ4NL: *elems = 32; *bytes = 18; return;
        case kTypeIQ4XS: *elems = 256; *bytes = 136; return;
        case 30: *elems = 1; *bytes = 2; return;     // BF16
        default: throw std::runtime_error("model: unsupported tensor type " + std::to_string(t));
    }
}
bool dbg_enabled() {
    static const bool on = std::getenv("SM89_DEBUG") != nullptr;
    return on;
}
float vec_norm(const float* x, int64_t n) {
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) s += (double) x[i] * (double) x[i];
    return (float) std::sqrt(s);
}

bool type_supported_by_kernels(uint32_t t) {
    return t == 0 || t == 1 || t == 8 || t == 12 || t == 13 || t == 14 || t == 23 || t == 30;
}
uint64_t row_bytes(uint32_t t, int64_t cols) {
    int64_t e = 0;
    uint64_t b = 0;
    type_geom(t, &e, &b);
    if (e == 0 || cols % e != 0) throw std::runtime_error("model: row cols not a block multiple");
    return b * (uint64_t) (cols / e);
}

constexpr int IQ4NL_VALUES[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                  1,    13,   25,   38,   53,   69,   89,   113};

// Dequantize one block (32 elems) of IQ4_NL. Split-half nibble order.
void dequant_iq4nl_block(const uint8_t* blk, float* out) {
    uint16_t dbits;
    std::memcpy(&dbits, blk, 2);
    const float d = f16_to_f32(dbits);
    const uint8_t* qs = blk + 2;
    for (int j = 0; j < 16; ++j) {
        out[j] = d * (float) IQ4NL_VALUES[qs[j] & 0x0F];
        out[j + 16] = d * (float) IQ4NL_VALUES[qs[j] >> 4];
    }
}

// Dequantize `n` elems (n a multiple of the block size) for the local types.
void dequant_row_local(uint32_t type, const uint8_t* src, int64_t n, float* out) {
    if (type == kTypeIQ4NL) {
        for (int64_t b = 0; b < n / 32; ++b) dequant_iq4nl_block(src + b * 18, out + b * 32);
        return;
    }
    if (type == kTypeQ6K) {
        // Block: ql[128], qh[64], scales int8[16], d fp16. Index math derived
        // from ggufq.py Q6_K reshape order and verified against it.
        for (int64_t b = 0; b < n / 256; ++b) {
            const uint8_t* blk = src + b * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* sc = (const int8_t*) (blk + 192);
            uint16_t dbits;
            std::memcpy(&dbits, blk + 208, 2);
            const float d = f16_to_f32(dbits);
            float* o = out + b * 256;
            for (int p = 0; p < 256; ++p) {
                const int chunk = p / 32, within = p % 32;
                const int a = chunk / 4, rem = chunk % 4;
                const int s = rem / 2, hi = rem % 2;
                const int qlc = (ql[a * 64 + hi * 32 + within] >> (4 * s)) & 0xF;
                const int qhc = (qh[a * 32 + within] >> (2 * (chunk % 4))) & 0x3;
                o[p] = (float) ((qlc | (qhc << 4)) - 32) * d * (float) sc[p / 16];
            }
        }
        return;
    }
    if (type == kTypeIQ4XS) {
        // Block (136B): d fp16, scales_h u16, scales_l[4], qs[128].
        for (int64_t b = 0; b < n / 256; ++b) {
            const uint8_t* blk = src + b * 136;
            uint16_t dbits, sh;
            std::memcpy(&dbits, blk, 2);
            std::memcpy(&sh, blk + 2, 2);
            const float d = f16_to_f32(dbits);
            const uint8_t* sl = blk + 4;
            const uint8_t* qs = blk + 8;
            float* o = out + b * 256;
            for (int p = 0; p < 256; ++p) {
                const int g = p / 32, within = p % 32;
                const int sc6 = ((sl[g / 2] >> (4 * (g % 2))) & 0xF) | (((sh >> (2 * g)) & 0x3) << 4);
                const int j = within % 16;
                const uint8_t byte = qs[g * 16 + j];
                const int nib = within < 16 ? (byte & 0xF) : (byte >> 4);
                o[p] = d * (float) (sc6 - 32) * (float) IQ4NL_VALUES[nib];
            }
        }
        return;
    }
    throw std::runtime_error("model: dequant_row_local on unsupported type");
}

// y[r0..r0+nrows) = W * x for a GGUF matrix whose rows are `cols` wide.
void mv_rows(const uint8_t* base, uint32_t type, int64_t cols, int64_t row0, int64_t nrows,
             const float* x, float* y) {
    const uint8_t* w = base + (size_t) row0 * (size_t) row_bytes(type, cols);
    if (type_supported_by_kernels(type)) {
        kernels::matvec(w, type, nrows, cols, x, y);
        return;
    }
    // Fused dequantize+dot (no full-row scratch materialization).
    int64_t be = 0;
    uint64_t bb = 0;
    type_geom(type, &be, &bb);
    const uint64_t rb = (uint64_t) (cols / be) * bb;
    kernels::parallel_for_chunks(nrows, nrows * cols, [&](int64_t r0, int64_t r1) {
        float buf[256];
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t* row = w + (size_t) r * (size_t) rb;
            float acc = 0.0f;
            for (int64_t c0 = 0; c0 < cols; c0 += be) {
                dequant_row_local(type, row + (size_t) (c0 / be) * (size_t) bb, be, buf);
                for (int64_t i = 0; i < be; ++i) acc += buf[i] * x[c0 + i];
            }
            y[r] = acc;
        }
    });
}

struct TensorRef {
    std::string name;
    const uint8_t* data = nullptr;
    uint32_t type = 0;
    std::vector<uint64_t> dims;  // GGUF order: dims[0] fastest (cols)
    int64_t cols() const { return dims.empty() ? 0 : (int64_t) dims[0]; }
    int64_t rows() const { return dims.size() < 2 ? 0 : (int64_t) dims[1]; }
};

void mv(const TensorRef& t, const float* x, float* y) { mv_rows(t.data, t.type, t.cols(), 0, t.rows(), x, y); }
void mv_slice(const TensorRef& t, int64_t row0, int64_t nrows, const float* x, float* y) {
    mv_rows(t.data, t.type, t.cols(), row0, nrows, x, y);
}

// GPU-resident SSM delta state (env opt-in; CPU state stays authoritative
// for snapshots via sync hooks in save/restore/reset).
static bool adapt_pin_wanted() {
    // Default ON (verified token-identical vs static pinning on 512-token
    // benches); SM89_ADAPT_PIN=0 disables (e.g. Tier-A recipe purity).
    static const bool yes = [] {
        const char* e = std::getenv("SM89_ADAPT_PIN");
        return !(e && e[0] == '0');
    }();
    return yes;
}

struct ModelImpl;
// Defined after ModelImpl (below); promotes hottest (layer,expert) pairs
// into the VRAM expert cache periodically when SM89_ADAPT_PIN=1.
static void maybe_adapt_pin(ModelImpl& st, const ModelConfig& cfg, bool force = false);

// GPU decode attention gate: -1 = off, else min position (env
// SM89_GPU_ATTN_DECODE=1 enables, SM89_GPU_ATTN_DECODE_MINPOS overrides
// the default 4096 threshold).
// GPU KV block format: Q4_0 (18B/32) by default; SM89_GPU_KV_Q4=0
// selects Q8_0 (34B/32). Must agree with gpu.cu's gpu_kv_q4().
static bool gpu_kv_q4_host() {
    static const bool yes = [] {
        const char* e = std::getenv("SM89_GPU_KV_Q4");
        return !(e && e[0] == '0');
    }();
    return yes;
}

static int64_t gpu_attn_decode_minpos() {
    // Default ON at pos>=4096 (streaming A/B at 6163-token context:
    // 7.1 -> 14.8 tok/s sustained decode; short contexts keep CPU
    // float attention, so Tier-A/spec paths are unaffected).
    // SM89_GPU_ATTN_DECODE=0 disables (Tier-A harness forces this).
    static const int64_t v = [] {
        const char* e = std::getenv("SM89_GPU_ATTN_DECODE");
        if (e && e[0] == '0') return (int64_t) -1;
        const char* m = std::getenv("SM89_GPU_ATTN_DECODE_MINPOS");
        return m ? (int64_t) std::atoll(m) : (int64_t) 4096;
    }();
    return v;
}

static bool shexpert_chain_wanted() {
    static const bool yes = [] {
        const char* e = std::getenv("SM89_GPU_SHEXPERT_CHAIN");
        return e && e[0] == '1';
    }();
    return yes;
}

static bool gpu_router_wanted() {
    static const bool yes = [] {
        const char* e = std::getenv("SM89_GPU_ROUTER");
        return e && e[0] == '1';
    }();
    return yes;
}

static bool float_acts_on() {
    static const bool yes = [] {
        const char* e = std::getenv("SM89_FLOAT_ACTS");
        return e && e[0] == '1';
    }();
    return yes;
}

// GPU delta in step_batch. Multi-row batched form: opt-in for verify
// windows (neutral there), but default for prefill batches B>=16 where
// 64 sequential CPU delta calls per layer dominate. Kill switch:
// SM89_GPU_DELTA_BATCH=0 disables all batched forms.
static bool delta_batch_optin() {
    static const bool yes = [] {
        const char* e = std::getenv("SM89_GPU_DELTA_BATCH");
        return e && e[0] == '1';
    }();
    return yes;
}
static bool delta_batch_off() {
    static const bool yes = [] {
        const char* e = std::getenv("SM89_GPU_DELTA_BATCH");
        return e && e[0] == '0';
    }();
    return yes;
}
// Single-row GPU delta verify (opt-in): measured slower, kept for A/B.
static bool delta_verify_wanted() {
    static const bool yes = [] {
        const char* e = std::getenv("SM89_GPU_DELTA_VERIFY");
        return e && e[0] == '1';
    }();
    return yes;
}
// Fused GPU SSM prep (conv+SiLU+L2+expand) for prefill batches.
// Opt-in while measured; SM89_SSM_PREP=1 enables.
static bool ssm_prep_wanted() {
    static const bool yes = [] {
        const char* e = std::getenv("SM89_SSM_PREP");
        return e && e[0] == '1';
    }();
    return yes;
}
static bool gpu_hc_wanted() {
    // Default ON (token-identical vs CPU hc_read on spec148/512 benches);
    // SM89_GPU_HC=0 disables.
    static const bool yes = [] {
        const char* e = std::getenv("SM89_GPU_HC");
        return !(e && e[0] == '0');
    }();
    return yes;
}

static bool gpu_ssm_wanted() {
    // Default ON (bit-exact vs CPU gated_delta_step, unit-verified);
    // SM89_GPU_SSM=0 disables.
    static const bool yes = [] {
        const char* e = std::getenv("SM89_GPU_SSM");
        return !(e && e[0] == '0');
    }();
    return yes;
}

struct MvOut {
    const TensorRef* t;
    float* y;
};
// Batch several dense projections of the same x under one GPU upload+sync.
// GPU-offload policy: types 8/14, rows*cols >= 2^16 per entry (lower than
// kernels::matvec's 2^20 single-call threshold so the SSM beta/alpha
// projection (64x2048) joins the qkv projection in one round-trip);
// falls back to per-tensor mv() on any mismatch/failure.
bool mv_multi(const float* x, const MvOut* outs, int64_t n) {
    bool ok = n > 0 && n <= 16;
    const int64_t cols = ok ? outs[0].t->cols() : 0;
    GpuMvEntry entries[16];
    for (int64_t i = 0; ok && i < n; ++i) {
        const TensorRef& t = *outs[i].t;
        if (t.cols() != cols || t.rows() <= 0 || t.rows() * cols < (int64_t(1) << 16)) ok = false;
        entries[i] = {t.type, t.data, t.rows(), outs[i].y};
    }
    if (ok && sm89_gpu_matvec_multi(entries, n, cols, x)) return true;
    for (int64_t i = 0; i < n; ++i) mv(*outs[i].t, x, outs[i].y);
    return false;
}

struct LayerW {
    // HC (both halves)
    const float* hc_attn_norm = nullptr;
    const float* hc_ffn_norm = nullptr;
    TensorRef hc_attn_down_inject, hc_ffn_down_inject, hc_attn_up, hc_ffn_up;
    // MoE
    TensorRef ffn_gate_inp, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
    TensorRef ffn_gate_exps, ffn_up_exps, ffn_down_exps;
    const float* ffn_gate_inp_shexp = nullptr;
    // SSM (recurrent layers only)
    TensorRef attn_qkv_gate, ssm_beta_alpha, ssm_out;
    const float *ssm_conv = nullptr, *ssm_a = nullptr, *ssm_dt = nullptr, *ssm_norm = nullptr;
    // full attention (non-recurrent layers only)
    TensorRef attn_q, attn_k, attn_v, attn_output, idx_q, idx_k;
    const float *attn_q_norm = nullptr, *attn_k_norm = nullptr, *idx_q_norm = nullptr, *idx_k_norm = nullptr;
    // PLE (layer in ple.layers only)
    TensorRef ple_key, ple_value;
    const float *ple_norm_key = nullptr, *ple_norm_query = nullptr, *ple_norm_conv = nullptr;
    std::vector<float> ple_conv_f;  // dequantized [hc_dim][4]
};

struct MtpW {
    LayerW blk;  // blk.<trunk> full block (attention type)
    TensorRef eh_proj, hc_head_down, hc_head_up;
    const float *enorm = nullptr, *hnorm = nullptr, *hc_head_norm = nullptr;
    bool present = false;
};

struct SsmRuntime {
    kernels::DeltaState delta;
    std::vector<float> conv_hist;  // [channels][kernel-1]
};
struct AttnRuntime {
    std::vector<float> kcache, vcache;  // [pos][n_kv][head_dim], appended
    std::vector<float> pooled;          // [block][idx_dim]
    float tail[3][128] = {};
    float dead[128] = {};
    bool dead_set = false;
    // Cells [0, kv_upto) are resident in the GPU KV cache. step_batch
    // uploads any missing prefix before GPU attention (sequential
    // prefill never touches the GPU cache); reset/restore zero it.
    int64_t kv_upto = 0;
};


struct ModelImpl {
    std::vector<std::unique_ptr<GgufFile>> shards;
    std::unordered_map<std::string, TensorRef> tensors;

    double eps = 1e-6;
    uint32_t vocab = 0;

    // SSM geometry (from metadata)
    int64_t ssm_state = 128, ssm_k = 16, ssm_v = 32, ssm_convk = 4;
    int64_t ssm_channels = 8192, ssm_val = 4096;
    // indexer geometry
    int64_t idx_heads = 4, idx_dim = 128, idx_topk = 2048;

    std::vector<LayerW> layers;
    MtpW mtp;
    AttnRuntime mtp_attn;  // draft block KV/indexer state (Phase 4 MTP)
    bool mtp_pinned = false;  // blk.40 expert slices pinned in VRAM (once)
    TensorRef token_embd, ple_table, output, out_hc_down, out_hc_up;
    const float* out_hc_norm = nullptr;

    // PLE
    bool ple_enabled = false;
    int ple_layer = 1;
    int64_t ple_head_dim = 128, ple_eos = 248044;
    uint64_t ple_mult[3] = {0, 0, 0};
    uint64_t ple_vocab[16] = {};
    uint64_t ple_offset[16] = {};
    uint64_t ple_row_bytes = 0;
    std::vector<float> ple_hist;  // [hc_dim][9] channel-major, row-fastest per channel

    std::vector<SsmRuntime> ssm;
    std::vector<AttnRuntime> attn;
    std::vector<uint32_t> seq;  // tokens processed so far (PLE predecessors)
    int64_t pos = 0;
    int64_t route_from_pos = INT64_MAX;  // route-tail-skip active for pos >= this (last prompt token onward)
    // Vision (per-generate): embedding rows + M-RoPE triples per prompt cell.
    const float* vis_rows = nullptr;
    std::vector<VisionRun> vis_runs;
    int64_t vis_run_idx = 0, vis_ordinal = 0;  // next image-pad row cursor
    std::vector<std::array<int64_t, 3>> pos3;  // per prompt cell (t,h,w)
    int64_t mrope_cursor = 0;                  // cursor after prompt cells

    // scratch (sized in load)
    std::vector<float> R, mixed, block_out, xn, lo_buf, up_buf, inject;
    std::vector<float> qkvz, convout, beta, gate_log, o4096, y4096, z4096, qexp, kexp;
    std::vector<float> qfull, kcur, vcur, qidx, attn_gated, att_scores;
    std::vector<float> logits256, probs256, egate, eup, edown, sgate, sup, sdown;
    std::vector<float> egate_all, eup_all, edown_all;  // grouped-expert scratch [used][...]
    std::vector<float> emb, ple_key_raw, ple_val, ple_keyn, ple_query, ple_gated, ple_normd, ple_act;
    std::vector<float> final_mixed, logits_vocab;
    std::vector<float> packed_q, packed_k, packed_iq, packed_one;
    std::vector<int> sel_ids;
    std::vector<float> block_scores;
    // Adaptive expert pinning (SM89_ADAPT_PIN): pick counts + held flags,
    // sized [block_count * expert_count] in load.
    std::vector<float> pin_counts;  // decayed pick counts (adaptive tiers)
    std::vector<char> pin_held;
    int64_t pin_tokens = 0;
};

// Periodically promote the hottest (layer,expert) pairs (by decayed
// pick counts from step_token/step_batch) into the VRAM expert cache.
// Called once per sequential token; force=true runs a prompt-seeded pass
// right after prefill (Basalt tiers.cpp pattern: prior usage decays hard,
// prompt routing dominates). No-op unless SM89_ADAPT_PIN is on.
static void maybe_adapt_pin(ModelImpl& st, const ModelConfig& cfg, bool force) {
    if (!adapt_pin_wanted() || st.pin_counts.empty()) return;
    static const int64_t every = [] {
        const char* e = std::getenv("SM89_ADAPT_PIN_EVERY");
        return e ? std::atoll(e) : (int64_t) 64;
    }();
    static const int64_t budget = [] {
        const char* e = std::getenv("SM89_ADAPT_PIN_N");
        return e ? std::atoll(e) : (int64_t) 1200;
    }();
    if (!force && (every <= 0 || (++st.pin_tokens % every) != 0)) return;
    const float decay = force ? 0.3f : 0.85f;
    for (auto& c : st.pin_counts) c *= decay;
    const int64_t ec = cfg.expert_count;
    const int64_t total = (int64_t) st.pin_counts.size();
    const int64_t want = std::min(budget, total);
    if (want <= 0) return;
    thread_local std::vector<int32_t> idx;
    idx.resize((size_t) total);
    for (int64_t i = 0; i < total; ++i) idx[(size_t) i] = (int32_t) i;
    std::nth_element(idx.begin(), idx.begin() + (size_t) want, idx.end(),
                     [&](int32_t a, int32_t b) {
                         return st.pin_counts[(size_t) a] > st.pin_counts[(size_t) b];
                     });
    std::fill(st.pin_held.begin(), st.pin_held.end(), (char) 0);
    const int64_t N = cfg.hidden;
    for (int64_t i = 0; i < want; ++i) {
        const int64_t p = idx[(size_t) i];
        if (st.pin_counts[(size_t) p] <= 0) break;
        const int64_t lay = p / ec, exp = p % ec;
        st.pin_held[(size_t) p] = 1;
        LayerW& w = st.layers[(size_t) lay];
        auto promote = [&](const TensorRef& t, int64_t cols) {
            const uint64_t stride =
                (uint64_t) t.rows() * (uint64_t) row_bytes(t.type, cols);
            sm89_gpu_promote_expert(t.type, t.data + (size_t) exp * (size_t) stride, stride);
        };
        promote(w.ffn_gate_exps, N);
        promote(w.ffn_up_exps, N);
        promote(w.ffn_down_exps, cfg.expert_ffn);
    }
}


}  // namespace

struct Model::State {
    ModelImpl impl;
};


namespace {

const MetaValue* meta_get(const std::unordered_map<std::string, MetaValue>& m, const std::string& k) {
    auto it = m.find(k);
    return it == m.end() ? nullptr : &it->second;
}
int64_t meta_i64(const std::unordered_map<std::string, MetaValue>& m, const char* k, int64_t def) {
    const MetaValue* v = meta_get(m, k);
    return v != nullptr && v->is_number() ? (int64_t) v->as_double() : def;
}
double meta_f64(const std::unordered_map<std::string, MetaValue>& m, const char* k, double def) {
    const MetaValue* v = meta_get(m, k);
    return v != nullptr && v->is_number() ? v->as_double() : def;
}
bool meta_bool_elem(const MetaValue& e) {
    if (const bool* b = std::get_if<bool>(&e.v)) return *b;
    if (e.is_number()) return e.as_double() != 0.0;
    throw std::runtime_error("model: bad bool metadata element");
}

// ---- HC (gated residual) ----
// Read: per-stream RMSNorm with the full [hc_dim] gamma (stored already
// folded with 1+w by the GGUF converter; llama.cpp qwen4exp.cpp build_hc_mix
// multiplies directly), fused down+inject scaled by 1/hc BEFORE the split,
// silu on the low-rank branch, up projection, sigmoid gate, mean over
// streams. inject_out (scaled by 1/hc here) feeds hc_combine.
void hc_read(ModelImpl& st, const float* R, const float* w_norm, const TensorRef& down_inject,
             const TensorRef& up, int64_t n_embd, int64_t hc_dim, int64_t hc_lr, bool fused_inject,
             float* mixed, float* inject_out) {
    const int64_t hc = hc_dim / n_embd;
    const float eps = (float) st.eps;
    for (int64_t c = 0; c < hc; ++c)
        kernels::rms_norm(R + c * n_embd, w_norm + c * n_embd, st.xn.data() + c * n_embd, n_embd, eps);
    if (gpu_hc_wanted()) {
        const int64_t n_lo0 = fused_inject ? hc_lr + hc : hc_lr;
        if (sm89_gpu_hc_read(st.xn.data(), down_inject.type, down_inject.data, n_lo0,
                             up.type, up.data, up.rows(), n_embd, hc_dim, hc_lr,
                             mixed, inject_out))
            return;
    }
    const int64_t n_lo = fused_inject ? hc_lr + hc : hc_lr;
    mv_slice(down_inject, 0, n_lo, st.xn.data(), st.lo_buf.data());
    const float inv_hc = 1.0f / (float) hc;
    for (int64_t i = 0; i < n_lo; ++i) st.lo_buf[(size_t) i] *= inv_hc;
    silu_inplace(st.lo_buf.data(), hc_lr);
    mv(up, st.lo_buf.data(), st.up_buf.data());
    for (int64_t i = 0; i < n_embd; ++i) {
        float s = 0.0f;
        for (int64_t c = 0; c < hc; ++c) s += st.xn[(size_t) c * n_embd + i] * sigmoidf(st.up_buf[(size_t) c * n_embd + i]);
        mixed[i] = s * inv_hc;
    }
    if (inject_out != nullptr)
        for (int64_t c = 0; c < hc; ++c) inject_out[c] = st.lo_buf[(size_t) hc_lr + c];
}

// Write: R[c] += 2*sigmoid(inject[c]) * block_out for every stream c.
void hc_combine(float* R, const float* block_out, const float* inject, int64_t n_embd, int64_t hc) {
    for (int64_t c = 0; c < hc; ++c) {
        const float w = 2.0f * sigmoidf(inject[c]);
        float* rc = R + c * n_embd;
        for (int64_t i = 0; i < n_embd; ++i) rc[i] += w * block_out[i];
    }
}

// Batched hc_read: identical math to hc_read per row, but the down/up
// projections run as single matvec_batch calls over the batch.
void hc_read_batch(ModelImpl& st, const float* R, const float* w_norm, const TensorRef& down_inject,
                   const TensorRef& up, int64_t n_embd, int64_t hc_dim, int64_t hc_lr,
                   bool fused_inject, int64_t B, float* mixed, float* inject_out) {
    const int64_t hc = hc_dim / n_embd;
    const float eps = (float) st.eps;
    const int64_t n_lo = fused_inject ? hc_lr + hc : hc_lr;
    std::vector<float> xn((size_t) B * hc_dim), lo((size_t) B * n_lo), loin((size_t) B * hc_lr),
        upbuf((size_t) B * hc_dim);
    kernels::parallel_for_chunks(B * hc, B * hc_dim, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t b = r / hc, c = r - b * hc;
            kernels::rms_norm(R + (size_t) b * hc_dim + c * n_embd, w_norm + c * n_embd,
                              xn.data() + (size_t) b * hc_dim + c * n_embd, n_embd, eps);
        }
    });
    kernels::matvec_batch(down_inject.data, down_inject.type, n_lo, down_inject.cols(), xn.data(), B,
                          lo.data());
    const float inv_hc = 1.0f / (float) hc;
    for (int64_t b = 0; b < B; ++b) {
        float* lo_b = lo.data() + (size_t) b * n_lo;
        for (int64_t i = 0; i < n_lo; ++i) lo_b[i] *= inv_hc;
        silu_inplace(lo_b, hc_lr);
        std::memcpy(loin.data() + (size_t) b * hc_lr, lo_b, (size_t) hc_lr * sizeof(float));
    }
    kernels::matvec_batch(up.data, up.type, up.rows(), up.cols(), loin.data(), B, upbuf.data());
    kernels::parallel_for_chunks(B, B * n_embd, [&](int64_t b0, int64_t b1) {
        for (int64_t b = b0; b < b1; ++b) {
            float* mixed_b = mixed + (size_t) b * n_embd;
            const float* xn_b = xn.data() + (size_t) b * hc_dim;
            const float* up_b = upbuf.data() + (size_t) b * hc_dim;
            for (int64_t i = 0; i < n_embd; ++i) {
                float s = 0.0f;
                for (int64_t c = 0; c < hc; ++c) s += xn_b[(size_t) c * n_embd + i] * sigmoidf(up_b[(size_t) c * n_embd + i]);
                mixed_b[i] = s * inv_hc;
            }
            if (inject_out) {
                const float* lo_b = lo.data() + (size_t) b * n_lo;
                for (int64_t c = 0; c < hc; ++c) inject_out[(size_t) b * hc + c] = lo_b[(size_t) hc_lr + c];
            }
        }
    });
}

// Rotate the first `rope_dim` columns of each head row in place (NEOX pairs),
// via a packed copy because kernels::rope_apply has no stride parameter.
void rope_heads(float* heads, int64_t n_head, int64_t head_dim, int64_t pos,
                const kernels::RopeSpec& spec, std::vector<float>& packed) {
    const int64_t dim = spec.dim;
    packed.assign((size_t) n_head * (size_t) dim, 0.0f);
    for (int64_t h = 0; h < n_head; ++h)
        std::memcpy(packed.data() + h * dim, heads + h * head_dim, (size_t) dim * sizeof(float));
    kernels::rope_apply(packed.data(), nullptr, pos, n_head, 0, spec);
    for (int64_t h = 0; h < n_head; ++h)
        std::memcpy(heads + h * head_dim, packed.data() + h * dim, (size_t) dim * sizeof(float));
}

// M-RoPE variant with per-cell (t,h,w) triples.
void rope_heads3(float* heads, int64_t n_head, int64_t head_dim, const int64_t pos3[3],
                 const kernels::RopeSpec& spec, std::vector<float>& packed) {
    const int64_t dim = spec.dim;
    packed.assign((size_t) n_head * (size_t) dim, 0.0f);
    for (int64_t h = 0; h < n_head; ++h)
        std::memcpy(packed.data() + h * dim, heads + h * head_dim, (size_t) dim * sizeof(float));
    kernels::rope_apply_mrope(packed.data(), nullptr, pos3, n_head, 0, spec);
    for (int64_t h = 0; h < n_head; ++h)
        std::memcpy(heads + h * head_dim, packed.data() + h * dim, (size_t) dim * sizeof(float));
}

uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int) ((x >> 23) & 0xFF) - 112;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);       // inf/nan saturate
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;              // flush to zero
        mant |= 0x800000u;
        const int shift = 14 - exp;
        const uint32_t round = (uint32_t) (1u << (shift - 1));
        return (uint16_t) (sign | ((mant + round) >> shift));
    }
    // round to nearest even on mantissa LSB
    uint32_t m = mant;
    const uint32_t rb = m & 0xFFFu;
    m >>= 12;
    if (rb > 0x800u || (rb == 0x800u && (m & 1u))) ++m;
    if (m & 0x400u) {  // mantissa overflow into exponent
        m = 0;
        ++exp;
        if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | m);
}

std::array<int64_t, 3> cell_triple(const ModelImpl& st, int64_t cell) {
    if (cell < (int64_t) st.pos3.size()) return st.pos3[(size_t) cell];
    const int64_t c = st.mrope_cursor + (cell - (int64_t) st.pos3.size());
    return {c, c, c};
}

// If `token` is an image pad with a vision row available, copy it into
// emb_out and advance the run cursor; returns true when consumed.
bool vision_embed_row(ModelImpl& st, const ModelConfig& cfg, uint32_t token, float* emb_out) {
    if (!st.vis_rows || token != cfg.image_id) return false;
    if (st.vis_run_idx >= (int64_t) st.vis_runs.size()) return false;
    const VisionRun& run = st.vis_runs[(size_t) st.vis_run_idx];
    const int64_t idx = run.offset + st.vis_ordinal;
    std::memcpy(emb_out, st.vis_rows + (size_t) idx * cfg.hidden, (size_t) cfg.hidden * sizeof(float));
    if (++st.vis_ordinal >= run.nx * run.ny) {
        st.vis_ordinal = 0;
        ++st.vis_run_idx;
    }
    return true;
}

void l2_norm_rows(float* x, int64_t rows, int64_t cols, float eps) {
    kernels::parallel_for_chunks(rows, rows * cols, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            float* row = x + r * cols;
            double ss = 0.0;
            for (int64_t i = 0; i < cols; ++i) ss += (double) row[i] * (double) row[i];
            const float inv = (float) (1.0 / std::sqrt(ss + (double) eps));
            for (int64_t i = 0; i < cols; ++i) row[i] *= inv;
        }
    });
}

}  // namespace

Model::~Model() { delete state_; }

uint32_t Model::vocab_size() const { return state_ != nullptr ? state_->impl.vocab : 0; }

void Model::load(const std::vector<std::string>& gguf_paths) {
    if (gguf_paths.empty()) throw std::runtime_error("model: no GGUF paths given");
    delete state_;
    state_ = new State();
    ModelImpl& st = state_->impl;

    std::unordered_map<std::string, MetaValue> meta;
    for (const std::string& p : gguf_paths) {
        auto f = std::make_unique<GgufFile>();
        f->open(p);
        const size_t shard_idx = st.shards.size();
        for (const auto& kv : f->metadata())
            if (meta.find(kv.first) == meta.end()) meta[kv.first] = kv.second;
        for (const TensorInfo& t : f->tensors()) {
            if (st.tensors.find(t.name) != st.tensors.end())
                throw std::runtime_error("model: duplicate tensor across shards: " + t.name);
            TensorRef ref;
            ref.name = t.name;
            ref.data = f->tensor_data(t);
            ref.type = t.type;
            ref.dims = t.dims;
            (void) shard_idx;
            st.tensors.emplace(t.name, std::move(ref));
        }
        st.shards.push_back(std::move(f));
    }

    const MetaValue* arch = meta_get(meta, "general.architecture");
    if (arch == nullptr || !arch->is_string() || arch->as_string() != "qwen4exp")
        throw std::runtime_error("model: general.architecture is not qwen4exp");

    const int64_t block_all = meta_i64(meta, "qwen4exp.block_count", 0);
    const int64_t nextn = meta_i64(meta, "qwen4exp.nextn_predict_layers", 0);
    const int64_t trunk = (nextn > 0 && block_all > nextn) ? block_all - nextn : block_all;
    if (trunk <= 0) throw std::runtime_error("model: bad qwen4exp.block_count");

    cfg_.block_count = trunk;
    cfg_.hidden = meta_i64(meta, "qwen4exp.embedding_length", 0);
    cfg_.expert_count = meta_i64(meta, "qwen4exp.expert_count", 0);
    cfg_.expert_used = meta_i64(meta, "qwen4exp.expert_used_count", 0);
    // Basalt route-tail-skip parity (see ModelConfig). Env-driven so the
    // parity harness (tests/parity_vs_basalt) and test_model can use it
    // without CLI plumbing: SM89_ROUTE_TAIL_SKIP=R,
    // SM89_ROUTE_HELD_FILE=<text file, one "<layer> <expert>" pair per line>.
    if (const char* e = std::getenv("SM89_ROUTE_TAIL_SKIP")) {
        cfg_.route_tail_skip = std::atoll(e);
        if (cfg_.route_tail_skip < 0 ||
            (cfg_.expert_used > 0 && cfg_.route_tail_skip >= cfg_.expert_used)) {
            std::fprintf(stderr,
                         "model: SM89_ROUTE_TAIL_SKIP=%lld out of range [1,%lld); disabling\n",
                         (long long) cfg_.route_tail_skip, (long long) cfg_.expert_used);
            cfg_.route_tail_skip = 0;
        }
    }
    if (cfg_.route_tail_skip > 0) {
        cfg_.route_held.assign((size_t) cfg_.block_count * (size_t) cfg_.expert_count, 0);
        if (const char* hf = std::getenv("SM89_ROUTE_HELD_FILE")) {
            if (FILE* f = std::fopen(hf, "r")) {
                long long lay = 0, exp = 0;
                int64_t n_held = 0;
                while (std::fscanf(f, "%lld %lld", &lay, &exp) == 2) {
                    if (lay >= 0 && lay < cfg_.block_count && exp >= 0 && exp < cfg_.expert_count) {
                        cfg_.route_held[(size_t) lay * (size_t) cfg_.expert_count + (size_t) exp] = 1;
                        ++n_held;
                    }
                }
                std::fclose(f);
                std::fprintf(stderr, "model: route-tail-skip R=%lld held=%lld experts from %s\n",
                             (long long) cfg_.route_tail_skip, (long long) n_held, hf);
            } else {
                std::fprintf(stderr, "model: cannot open SM89_ROUTE_HELD_FILE %s (held=none)\n", hf);
            }
        }
    }
    cfg_.expert_ffn = meta_i64(meta, "qwen4exp.expert_feed_forward_length", 0);
    cfg_.shared_expert_ffn = meta_i64(meta, "qwen4exp.expert_shared_feed_forward_length", cfg_.expert_ffn);
    cfg_.head_count = meta_i64(meta, "qwen4exp.attention.head_count", 0);
    cfg_.head_count_kv = meta_i64(meta, "qwen4exp.attention.head_count_kv", 0);
    cfg_.head_dim = meta_i64(meta, "qwen4exp.attention.key_length", 0);
    cfg_.hc_count = meta_i64(meta, "qwen4exp.hyper_connection.count", 0);
    cfg_.hc_low_rank = meta_i64(meta, "qwen4exp.hyper_connection.low_rank", 0);
    cfg_.context_length = meta_i64(meta, "qwen4exp.context_length", 0);
    cfg_.rope_freq_base = meta_f64(meta, "qwen4exp.rope.freq_base", 1e7);
    cfg_.rope_dim = (int32_t) meta_i64(meta, "qwen4exp.rope.dimension_count", 64);
    if (const MetaValue* v = meta_get(meta, "qwen4exp.rope.dimension_sections"); v != nullptr && v->is_array()) {
        const auto& a = v->as_array();
        for (int i = 0; i < 4 && i < (int) a.size(); ++i)
            if (a[(size_t) i].is_number()) cfg_.rope_sections[i] = (int32_t) a[(size_t) i].as_double();
    }
    cfg_.eos_id = (uint32_t) meta_i64(meta, "tokenizer.ggml.eos_token_id", 0);
    cfg_.pad_id = (uint32_t) meta_i64(meta, "tokenizer.ggml.padding_token_id", 0);
    cfg_.image_id = (uint32_t) meta_i64(meta, "qwen4exp.ple.image_token_id", 0);
    if (const MetaValue* v = meta_get(meta, "tokenizer.chat_template"); v != nullptr && v->is_string())
        chat_template_ = v->as_string();
    st.eps = meta_f64(meta, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);

    const int64_t interval = meta_i64(meta, "qwen4exp.full_attention_interval", 4);
    cfg_.recurrent_layers.assign((size_t) trunk, 1);
    cfg_.compress_ratios.assign((size_t) trunk, 0);
    if (const MetaValue* v = meta_get(meta, "qwen4exp.attention.recurrent_layers");
        v != nullptr && v->is_array() && (int64_t) v->as_array().size() >= trunk) {
        for (int64_t l = 0; l < trunk; ++l) cfg_.recurrent_layers[(size_t) l] = meta_bool_elem(v->as_array()[(size_t) l]) ? 1 : 0;
    } else if (interval > 0) {
        for (int64_t l = 0; l < trunk; ++l) cfg_.recurrent_layers[(size_t) l] = ((l + 1) % interval == 0) ? 0 : 1;
    }
    if (const MetaValue* v = meta_get(meta, "qwen4exp.attention.compress_ratios");
        v != nullptr && v->is_array() && (int64_t) v->as_array().size() >= trunk) {
        for (int64_t l = 0; l < trunk; ++l)
            if (v->as_array()[(size_t) l].is_number()) cfg_.compress_ratios[(size_t) l] = (int) v->as_array()[(size_t) l].as_double();
    } else if (interval > 0) {
        for (int64_t l = 0; l < trunk; ++l) cfg_.compress_ratios[(size_t) l] = ((l + 1) % interval == 0) ? 4 : 0;
    }

    st.ssm_state = meta_i64(meta, "qwen4exp.ssm.state_size", 128);
    st.ssm_k = meta_i64(meta, "qwen4exp.ssm.group_count", 16);
    st.ssm_v = meta_i64(meta, "qwen4exp.ssm.time_step_rank", 32);
    st.ssm_convk = meta_i64(meta, "qwen4exp.ssm.conv_kernel", 4);
    st.ssm_val = st.ssm_state * st.ssm_v;
    st.ssm_channels = 2 * st.ssm_state * st.ssm_k + st.ssm_val;
    st.idx_heads = meta_i64(meta, "qwen4exp.attention.indexer.head_count", 4);
    st.idx_dim = meta_i64(meta, "qwen4exp.attention.indexer.key_length", 128);
    st.idx_topk = meta_i64(meta, "qwen4exp.attention.indexer.top_k", 2048);

    const int64_t N = cfg_.hidden, HCD = cfg_.hc_count * N, LR = cfg_.hc_low_rank;
    const int64_t HD = cfg_.head_dim;

    auto need = [&](const std::string& name) -> TensorRef {
        auto it = st.tensors.find(name);
        if (it == st.tensors.end()) throw std::runtime_error("model: missing tensor: " + name);
        return it->second;
    };
    auto check = [&](const TensorRef& t, std::vector<int64_t> want) {
        if (t.dims.size() != want.size())
            throw std::runtime_error("model: tensor " + t.name + " has wrong rank");
        for (size_t i = 0; i < want.size(); ++i)
            if ((int64_t) t.dims[i] != want[i])
                throw std::runtime_error("model: tensor " + t.name + " dims mismatch");
    };
    auto f32s = [&](const TensorRef& t) -> const float* {
        if (t.type != 0) throw std::runtime_error("model: tensor " + t.name + " is not F32");
        return (const float*) t.data;
    };

    st.layers.assign((size_t) trunk, LayerW());
    for (int64_t l = 0; l < trunk; ++l) {
        LayerW& w = st.layers[(size_t) l];
        const std::string p = "blk." + std::to_string(l) + ".";
        auto T = [&](const char* suf, std::vector<int64_t> dims) -> TensorRef {
            TensorRef t = need(p + suf);
            check(t, dims);
            return t;
        };
        w.hc_attn_norm = f32s(T("hc_attn_norm.weight", {HCD}));
        w.hc_ffn_norm = f32s(T("hc_ffn_norm.weight", {HCD}));
        w.hc_attn_down_inject = T("hc_attn_down_inject.weight", {HCD, LR + cfg_.hc_count});
        w.hc_ffn_down_inject = T("hc_ffn_down_inject.weight", {HCD, LR + cfg_.hc_count});
        w.hc_attn_up = T("hc_attn_up.weight", {LR, HCD});
        w.hc_ffn_up = T("hc_ffn_up.weight", {LR, HCD});
        w.ffn_gate_inp = T("ffn_gate_inp.weight", {N, cfg_.expert_count});
        w.ffn_gate_inp_shexp = f32s(T("ffn_gate_inp_shexp.weight", {N}));
        w.ffn_gate_shexp = T("ffn_gate_shexp.weight", {N, cfg_.shared_expert_ffn});
        w.ffn_up_shexp = T("ffn_up_shexp.weight", {N, cfg_.shared_expert_ffn});
        w.ffn_down_shexp = T("ffn_down_shexp.weight", {cfg_.shared_expert_ffn, N});
        w.ffn_gate_exps = T("ffn_gate_exps.weight", {N, cfg_.expert_ffn, cfg_.expert_count});
        w.ffn_up_exps = T("ffn_up_exps.weight", {N, cfg_.expert_ffn, cfg_.expert_count});
        w.ffn_down_exps = T("ffn_down_exps.weight", {cfg_.expert_ffn, N, cfg_.expert_count});
        if (cfg_.recurrent_layers[(size_t) l]) {
            w.attn_qkv_gate = T("attn_qkv_gate.weight", {N, st.ssm_channels + st.ssm_val});
            w.ssm_beta_alpha = T("ssm_beta_alpha.weight", {N, 2 * st.ssm_v});
            w.ssm_out = T("ssm_out.weight", {st.ssm_val, N});
            w.ssm_conv = f32s(T("ssm_conv1d.weight", {st.ssm_convk, st.ssm_channels}));
            w.ssm_a = f32s(T("ssm_a", {st.ssm_v}));
            w.ssm_dt = f32s(T("ssm_dt.bias", {st.ssm_v}));
            w.ssm_norm = f32s(T("ssm_norm.weight", {st.ssm_state}));
        } else {
            w.attn_q = T("attn_q.weight", {N, 2 * cfg_.head_count * HD});
            w.attn_k = T("attn_k.weight", {N, cfg_.head_count_kv * HD});
            w.attn_v = T("attn_v.weight", {N, cfg_.head_count_kv * HD});
            w.attn_output = T("attn_output.weight", {cfg_.head_count * HD, N});
            w.attn_q_norm = f32s(T("attn_q_norm.weight", {HD}));
            w.attn_k_norm = f32s(T("attn_k_norm.weight", {HD}));
            w.idx_q = T("indexer.q_proj.weight", {N, st.idx_heads * st.idx_dim});
            w.idx_k = T("indexer.k_proj.weight", {N, st.idx_dim});
            w.idx_q_norm = f32s(T("indexer.q_norm.weight", {st.idx_dim}));
            w.idx_k_norm = f32s(T("indexer.k_norm.weight", {st.idx_dim}));
        }
    }

    // MTP/NextN draft block (blk.<trunk>, loaded when present; not run yet)
    if (nextn > 0) {
        const std::string p = "blk." + std::to_string(trunk) + ".";
        if (st.tensors.find(p + "nextn.eh_proj.weight") != st.tensors.end()) {
            auto TM = [&](const char* suf, std::vector<int64_t> dims) -> TensorRef {
                TensorRef t = need(p + suf);
                check(t, dims);
                return t;
            };
            LayerW& w = st.mtp.blk;
            w.hc_attn_norm = f32s(TM("hc_attn_norm.weight", {HCD}));
            w.hc_ffn_norm = f32s(TM("hc_ffn_norm.weight", {HCD}));
            w.hc_attn_down_inject = TM("hc_attn_down_inject.weight", {HCD, LR + cfg_.hc_count});
            w.hc_ffn_down_inject = TM("hc_ffn_down_inject.weight", {HCD, LR + cfg_.hc_count});
            w.hc_attn_up = TM("hc_attn_up.weight", {LR, HCD});
            w.hc_ffn_up = TM("hc_ffn_up.weight", {LR, HCD});
            w.ffn_gate_inp = TM("ffn_gate_inp.weight", {N, cfg_.expert_count});
            w.ffn_gate_inp_shexp = f32s(TM("ffn_gate_inp_shexp.weight", {N}));
            w.ffn_gate_shexp = TM("ffn_gate_shexp.weight", {N, cfg_.shared_expert_ffn});
            w.ffn_up_shexp = TM("ffn_up_shexp.weight", {N, cfg_.shared_expert_ffn});
            w.ffn_down_shexp = TM("ffn_down_shexp.weight", {cfg_.shared_expert_ffn, N});
            w.ffn_gate_exps = TM("ffn_gate_exps.weight", {N, cfg_.expert_ffn, cfg_.expert_count});
            w.ffn_up_exps = TM("ffn_up_exps.weight", {N, cfg_.expert_ffn, cfg_.expert_count});
            w.ffn_down_exps = TM("ffn_down_exps.weight", {cfg_.expert_ffn, N, cfg_.expert_count});
            w.attn_q = TM("attn_q.weight", {N, 2 * cfg_.head_count * HD});
            w.attn_k = TM("attn_k.weight", {N, cfg_.head_count_kv * HD});
            w.attn_v = TM("attn_v.weight", {N, cfg_.head_count_kv * HD});
            w.attn_output = TM("attn_output.weight", {cfg_.head_count * HD, N});
            w.attn_q_norm = f32s(TM("attn_q_norm.weight", {HD}));
            w.attn_k_norm = f32s(TM("attn_k_norm.weight", {HD}));
            w.idx_q = TM("indexer.q_proj.weight", {N, st.idx_heads * st.idx_dim});
            w.idx_k = TM("indexer.k_proj.weight", {N, st.idx_dim});
            w.idx_q_norm = f32s(TM("indexer.q_norm.weight", {st.idx_dim}));
            w.idx_k_norm = f32s(TM("indexer.k_norm.weight", {st.idx_dim}));
            st.mtp.eh_proj = TM("nextn.eh_proj.weight", {2 * N, N});
            st.mtp.enorm = f32s(TM("nextn.enorm.weight", {N}));
            st.mtp.hnorm = f32s(TM("nextn.hnorm.weight", {HCD}));
            st.mtp.hc_head_down = TM("nextn.hc_head_down.weight", {HCD, LR});
            st.mtp.hc_head_up = TM("nextn.hc_head_up.weight", {LR, HCD});
            st.mtp.hc_head_norm = f32s(TM("nextn.hc_head_norm.weight", {HCD}));
            st.mtp.present = true;
        }
    }

    // Optional: pin profile-hot trunk experts in VRAM (split execution).
    // SM89_PIN_EXPERTS=N pins the first N (layer,expert) pairs of a Basalt
    // expert profile (SM89_EXPERT_PROFILE path, default the daily profile).
    if (const char* pe = std::getenv("SM89_PIN_EXPERTS")) {
        const int64_t npin = std::atoll(pe);
        if (npin > 0) {
            const char* prof_env = std::getenv("SM89_EXPERT_PROFILE");
            const std::string prof_path =
                prof_env ? prof_env
                         : std::string(std::getenv("HOME") ? std::getenv("HOME") : "") +
                               "/engines/basalt-ada/models/qwen4-coding.prof";
            if (FILE* pf = std::fopen(prof_path.c_str(), "rb")) {
                uint32_t hdr[5] = {};
                int64_t pinned = 0;
                if (std::fread(hdr, 4, 5, pf) == 5) {
                    const int64_t n_ranked = hdr[4];
                    const int64_t want = std::min(npin, n_ranked);
                    for (int64_t i = 0; i < want; ++i) {
                        uint16_t pair[2];
                        if (std::fread(pair, 2, 2, pf) != 2) break;
                        const int64_t lay = pair[0], exp = pair[1];
                        if (lay < 0 || lay >= trunk || exp < 0 || exp >= cfg_.expert_count) continue;
                        LayerW& w = st.layers[(size_t) lay];
                        auto pin_slice = [&](const TensorRef& t, int64_t cols) {
                            const uint64_t stride =
                                (uint64_t) t.rows() * (uint64_t) row_bytes(t.type, cols);
                            sm89_gpu_pin_range(t.data + (size_t) exp * (size_t) stride, stride, t.type);
                        };
                        pin_slice(w.ffn_gate_exps, N);
                        pin_slice(w.ffn_up_exps, N);
                        pin_slice(w.ffn_down_exps, cfg_.expert_ffn);
                        ++pinned;
                    }
                }
                std::fclose(pf);
                std::fprintf(stderr, "model: pinned %lld profile experts (%.2f GiB budget)\n",
                             (long long) pinned, (double) pinned * 1900544.0 / 1073741824.0);
            } else {
                std::fprintf(stderr, "model: SM89_PIN_EXPERTS set but profile %s unreadable\n",
                             prof_path.c_str());
            }
        }
    }

    // globals
    st.token_embd = need("token_embd.weight");
    st.output = need("output.weight");
    if (st.token_embd.dims.size() != 2 || st.output.dims.size() != 2 ||
        st.token_embd.dims[0] != (uint64_t) N || st.output.dims[0] != (uint64_t) N ||
        st.token_embd.dims[1] != st.output.dims[1])
        throw std::runtime_error("model: token_embd.weight/output.weight dims mismatch");
    st.vocab = (uint32_t) st.output.dims[1];
    st.out_hc_norm = f32s(need("output_hc_norm.weight"));
    check(st.tensors["output_hc_norm.weight"], {HCD});
    st.out_hc_down = need("output_hc_down.weight");
    check(st.out_hc_down, {HCD, LR});
    st.out_hc_up = need("output_hc_up.weight");
    check(st.out_hc_up, {LR, HCD});

    // PLE setup
    st.ple_head_dim = meta_i64(meta, "qwen4exp.embedding_length_per_layer_input", 128);
    st.ple_eos = meta_i64(meta, "qwen4exp.ple.eos_token_id", 248044);
    if (const MetaValue* v = meta_get(meta, "qwen4exp.ple.layers"); v != nullptr && v->is_array() && !v->as_array().empty()) {
        st.ple_enabled = true;
        st.ple_layer = (int) v->as_array()[0].as_double();
    }
    if (st.ple_enabled) {
        auto ple_i64arr = [&](const char* k, uint64_t* dst, int n) {
            const MetaValue* v = meta_get(meta, k);
            if (v == nullptr || !v->is_array() || (int) v->as_array().size() != n)
                throw std::runtime_error(std::string("model: missing/bad metadata ") + k);
            for (int i = 0; i < n; ++i) dst[i] = (uint64_t) v->as_array()[(size_t) i].as_double();
        };
        ple_i64arr("qwen4exp.ple.layer_multipliers", st.ple_mult, 3);
        ple_i64arr("qwen4exp.ple.head_vocab_sizes", st.ple_vocab, 16);
        ple_i64arr("qwen4exp.ple.head_offsets", st.ple_offset, 16);
        st.ple_table = need("per_layer_token_embd.weight");
        if (st.ple_table.dims.size() != 2 || (int64_t) st.ple_table.dims[0] != st.ple_head_dim)
            throw std::runtime_error("model: per_layer_token_embd.weight dims mismatch");
        if (st.ple_table.type != kTypeIQ4NL)
            throw std::runtime_error("model: per_layer_token_embd.weight is not IQ4_NL (type unsupported)");
        st.ple_row_bytes = row_bytes(kTypeIQ4NL, st.ple_head_dim);
        LayerW& w = st.layers[(size_t) st.ple_layer];
        const std::string p = "blk." + std::to_string(st.ple_layer) + ".";
        w.ple_key = need(p + "ple_key.weight");
        check(w.ple_key, {N, HCD});
        w.ple_value = need(p + "ple_value.weight");
        check(w.ple_value, {N, N});
        w.ple_norm_key = f32s(need(p + "ple_norm_key.weight"));
        w.ple_norm_query = f32s(need(p + "ple_norm_query.weight"));
        w.ple_norm_conv = f32s(need(p + "ple_norm_conv.weight"));
        check(st.tensors[p + "ple_norm_key.weight"], {HCD});
        check(st.tensors[p + "ple_norm_query.weight"], {HCD});
        check(st.tensors[p + "ple_norm_conv.weight"], {HCD});
        TensorRef conv = need(p + "ple_conv1d.weight");
        check(conv, {4, HCD});
        w.ple_conv_f.assign((size_t) HCD * 4, 0.0f);
        dequantize_row(conv.data, conv.type, (int64_t) HCD * 4, w.ple_conv_f.data());
        st.ple_hist.assign((size_t) HCD * 9, 0.0f);
    }

    // runtime state
    st.ssm.assign((size_t) trunk, SsmRuntime());
    st.attn.assign((size_t) trunk, AttnRuntime());
    for (int64_t l = 0; l < trunk; ++l)
        if (cfg_.recurrent_layers[(size_t) l])
            st.ssm[(size_t) l].conv_hist.assign((size_t) st.ssm_channels * (size_t) (st.ssm_convk - 1), 0.0f);

    // scratch
    st.R.assign((size_t) HCD, 0.0f);
    st.mixed.assign((size_t) N, 0.0f);
    st.block_out.assign((size_t) N, 0.0f);
    st.xn.assign((size_t) HCD, 0.0f);
    st.lo_buf.assign((size_t) LR + (size_t) cfg_.hc_count + 8, 0.0f);
    st.up_buf.assign((size_t) HCD, 0.0f);
    st.inject.assign((size_t) cfg_.hc_count, 0.0f);
    st.qkvz.assign((size_t) st.ssm_channels + st.ssm_val, 0.0f);
    st.convout.assign((size_t) st.ssm_channels, 0.0f);
    st.beta.assign((size_t) st.ssm_v, 0.0f);
    st.gate_log.assign((size_t) st.ssm_v, 0.0f);
    st.o4096.assign((size_t) st.ssm_val, 0.0f);
    st.y4096.assign((size_t) st.ssm_val, 0.0f);
    st.z4096.assign((size_t) st.ssm_val, 0.0f);
    st.qexp.assign((size_t) st.ssm_v * st.ssm_state, 0.0f);
    st.kexp.assign((size_t) st.ssm_v * st.ssm_state, 0.0f);
    st.qfull.assign((size_t) 2 * cfg_.head_count * HD, 0.0f);
    st.kcur.assign((size_t) cfg_.head_count_kv * HD, 0.0f);
    st.vcur.assign((size_t) cfg_.head_count_kv * HD, 0.0f);
    st.qidx.assign((size_t) st.idx_heads * st.idx_dim, 0.0f);
    st.attn_gated.assign((size_t) cfg_.head_count * HD, 0.0f);
    st.logits256.assign((size_t) cfg_.expert_count, 0.0f);
    st.pin_counts.assign((size_t) cfg_.block_count * (size_t) cfg_.expert_count, 0);
    st.pin_held.assign((size_t) cfg_.block_count * (size_t) cfg_.expert_count, 0);
    st.probs256.assign((size_t) cfg_.expert_count, 0.0f);
    st.egate.assign((size_t) cfg_.expert_ffn, 0.0f);
    st.eup.assign((size_t) cfg_.expert_ffn, 0.0f);
    st.edown.assign((size_t) N, 0.0f);
    st.egate_all.assign((size_t) cfg_.expert_used * cfg_.expert_ffn, 0.0f);
    st.eup_all.assign((size_t) cfg_.expert_used * cfg_.expert_ffn, 0.0f);
    st.edown_all.assign((size_t) cfg_.expert_used * N, 0.0f);
    st.sgate.assign((size_t) cfg_.shared_expert_ffn, 0.0f);
    st.sup.assign((size_t) cfg_.shared_expert_ffn, 0.0f);
    st.sdown.assign((size_t) N, 0.0f);
    st.emb.assign((size_t) N, 0.0f);
    st.ple_key_raw.assign((size_t) HCD, 0.0f);
    st.ple_val.assign((size_t) N, 0.0f);
    st.ple_keyn.assign((size_t) HCD, 0.0f);
    st.ple_query.assign((size_t) HCD, 0.0f);
    st.ple_gated.assign((size_t) HCD, 0.0f);
    st.ple_normd.assign((size_t) HCD, 0.0f);
    st.ple_act.assign((size_t) HCD, 0.0f);
    st.final_mixed.assign((size_t) N, 0.0f);
    st.logits_vocab.assign(st.vocab, 0.0f);
    reset();
}

void Model::reset() {
    if (state_ == nullptr) return;
    ModelImpl& st = state_->impl;
    for (size_t li = 0; li < st.ssm.size(); ++li) {
        auto& s = st.ssm[li];
        if (gpu_ssm_wanted()) sm89_gpu_ssm_invalidate((int) li);
        s.delta.s.clear();
        std::fill(s.conv_hist.begin(), s.conv_hist.end(), 0.0f);
    }
    for (auto& a : st.attn) {
        a.kcache.clear();
        a.vcache.clear();
        a.pooled.clear();
        std::memset(a.tail, 0, sizeof(a.tail));
        std::memset(a.dead, 0, sizeof(a.dead));
        a.dead_set = false;
        a.kv_upto = 0;
    }
    std::fill(st.ple_hist.begin(), st.ple_hist.end(), 0.0f);
    st.seq.clear();
    st.pos = 0;
    st.route_from_pos = INT64_MAX;
    st.mtp_attn.kcache.clear();
    st.mtp_attn.vcache.clear();
    st.mtp_attn.pooled.clear();
    st.mtp_attn.kv_upto = 0;
    std::memset(st.mtp_attn.tail, 0, sizeof(st.mtp_attn.tail));
    std::memset(st.mtp_attn.dead, 0, sizeof(st.mtp_attn.dead));
    st.mtp_attn.dead_set = false;
    st.vis_rows = nullptr;
    st.vis_runs.clear();
    st.vis_run_idx = 0;
    st.vis_ordinal = 0;
    st.pos3.clear();
    st.mrope_cursor = 0;
}

namespace {

// Parity diagnostics (env-gated, off by default): SM89_DUMP_ROUTING=<path>
// writes per-layer router records; SM89_DUMP_LOGITS=1 writes first-token
// top-5 logits to the routing file (or stderr). Used by
// tests/parity_vs_basalt to isolate router vs held-set vs numerics.
FILE* routing_dump_fp() {
    static FILE* fp = [] {
        const char* p = std::getenv("SM89_DUMP_ROUTING");
        return p ? std::fopen(p, "w") : nullptr;
    }();
    return fp;
}
bool logits_dump_on() {
    static const bool v = std::getenv("SM89_DUMP_LOGITS") != nullptr;
    return v;
}

// ---- one token through the whole stack; returns the greedy next token ----
uint32_t step_token(ModelImpl& st, const ModelConfig& cfg, uint32_t token) {
    const int64_t N = cfg.hidden, HC = cfg.hc_count, HCD = HC * N, LR = cfg.hc_low_rank;
    const int64_t HD = cfg.head_dim, NH = cfg.head_count, NKV = cfg.head_count_kv;
    const float eps = (float) st.eps;
    const int64_t pos = st.pos;

    kernels::RopeSpec rope;
    rope.dim = cfg.rope_dim;
    for (int i = 0; i < 4; ++i) rope.sections[i] = cfg.rope_sections[i];
    rope.freq_base = cfg.rope_freq_base;

    // SM89_TIMING=1: per-section wall-clock (mixer/router/experts/rest),
    // printed every 64 tokens. Instrumentation only, no numeric effect.
    static const bool timing_on = [] {
        const char* e = std::getenv("SM89_TIMING");
        return e && e[0] == '1';
    }();
    using tclk = std::chrono::steady_clock;
    struct TimingAcc {
        double mixer = 0, router = 0, experts = 0, rest = 0;
        double hcpre = 0, hc = 0, ssm = 0, attn = 0;
        double ssmproj = 0, ssmdelta = 0, ssmnorm = 0;
        int64_t tokens = 0;
    };
    static thread_local TimingAcc TA;
    tclk::time_point t_mark = timing_on ? tclk::now() : tclk::time_point{};
    auto t_add = [&](double& acc) {
        if (timing_on) {
            const auto n = tclk::now();
            acc += std::chrono::duration<double, std::milli>(n - t_mark).count();
            t_mark = n;
        }
    };

    // embed: hc identical copies of the token row (hc_init)
    {
        if (!vision_embed_row(st, cfg, token, st.emb.data())) {
            const uint8_t* row = st.token_embd.data + (size_t) token * (size_t) row_bytes(st.token_embd.type, N);
            if (type_supported_by_kernels(st.token_embd.type))
                dequantize_row(row, st.token_embd.type, N, st.emb.data());
            else
                dequant_row_local(st.token_embd.type, row, N, st.emb.data());
        }
        for (int64_t c = 0; c < HC; ++c) std::memcpy(st.R.data() + c * N, st.emb.data(), (size_t) N * sizeof(float));
    }

    for (int64_t l = 0; l < cfg.block_count; ++l) {
        t_add(TA.rest);
        LayerW& w = st.layers[(size_t) l];

        // ---- PLE (layer 1 only): residual-stack update before this layer's read ----
        if (st.ple_enabled && l == st.ple_layer) {
            // n-gram hash over (prev2, prev1, token) with EOS cut propagating forward
            int64_t ctxv[3];
            ctxv[0] = (int64_t) token;
            bool cut = false;
            for (int s = 1; s < 3; ++s) {
                const int64_t t = (!cut && pos >= s) ? (int64_t) st.seq[(size_t) (pos - s)] : -1;
                cut = cut || t < 0 || t == st.ple_eos;
                ctxv[s] = cut ? st.ple_eos : t;
            }
            for (int n = 2; n <= 3; ++n) {
                uint64_t mixed_h = (uint64_t) ctxv[0] * st.ple_mult[0];
                for (int j = 1; j < n; ++j) mixed_h ^= (uint64_t) ctxv[j] * st.ple_mult[j];
                const int base = (n - 2) * 8;
                for (int g = 0; g < 8; ++g) {
                    const int h = base + g;
                    const uint64_t rowid = mixed_h % st.ple_vocab[h] + st.ple_offset[h];
                    dequant_iq4nl_block(st.ple_table.data + (size_t) rowid * st.ple_row_bytes + 0 * 18,
                                        st.emb.data() + (size_t) h * st.ple_head_dim);
                    // rows are ple_head_dim wide (128 = 4 blocks of 32)
                    for (int64_t b = 1; b < st.ple_head_dim / 32; ++b)
                        dequant_iq4nl_block(st.ple_table.data + (size_t) rowid * st.ple_row_bytes + (size_t) b * 18,
                                            st.emb.data() + (size_t) h * st.ple_head_dim + (size_t) b * 32);
                }
            }
            mv(w.ple_key, st.emb.data(), st.ple_key_raw.data());
            mv(w.ple_value, st.emb.data(), st.ple_val.data());
            for (int64_t c = 0; c < HC; ++c) {
                kernels::rms_norm(st.ple_key_raw.data() + c * N, w.ple_norm_key + c * N,
                                  st.ple_keyn.data() + c * N, N, eps);
                kernels::rms_norm(st.R.data() + c * N, w.ple_norm_query + c * N,
                                  st.ple_query.data() + c * N, N, eps);
            }
            const float inv_sqrt_n = 1.0f / std::sqrt((float) N);
            for (int64_t c = 0; c < HC; ++c) {
                double dot = 0.0;
                for (int64_t i = 0; i < N; ++i)
                    dot += (double) st.ple_keyn[(size_t) c * N + i] * (double) st.ple_query[(size_t) c * N + i];
                const float s = (float) dot * inv_sqrt_n;
                const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
                const float sign = (float) ((s > 0.0f) - (s < 0.0f));
                const float gate = sigmoidf(sign * mag);
                for (int64_t i = 0; i < N; ++i) st.ple_gated[(size_t) c * N + i] = st.ple_val[(size_t) i] * gate;
            }
            for (int64_t c = 0; c < HC; ++c)
                kernels::rms_norm(st.ple_gated.data() + c * N, w.ple_norm_conv + c * N,
                                  st.ple_normd.data() + c * N, N, eps);
            // dilated depthwise conv (kernel 4, dilation 3): taps at -9,-6,-3,0 over normalized
            kernels::parallel_for_chunks(HCD, HCD, [&](int64_t c0, int64_t c1) {
                for (int64_t cidx = c0; cidx < c1; ++cidx) {
                    const float* hist_c = st.ple_hist.data() + cidx * 9;
                    const float* wk = w.ple_conv_f.data() + cidx * 4;
                    const float sum = wk[0] * hist_c[0] + wk[1] * hist_c[3] + wk[2] * hist_c[6] +
                                      wk[3] * st.ple_normd[(size_t) cidx];
                    st.ple_act[(size_t) cidx] = sum / (1.0f + std::exp(-sum));
                }
            });
            kernels::parallel_for_chunks(HCD, HCD, [&](int64_t i0, int64_t i1) {
                for (int64_t i = i0; i < i1; ++i)
                    st.R[(size_t) i] = st.R[(size_t) i] + (st.ple_gated[(size_t) i] + st.ple_act[(size_t) i]);
            });
            // advance history: shift rows, append this token's normalized
            kernels::parallel_for_chunks(HCD, HCD, [&](int64_t c0, int64_t c1) {
                for (int64_t cidx = c0; cidx < c1; ++cidx) {
                    float* hist_c = st.ple_hist.data() + cidx * 9;
                    for (int r = 0; r < 8; ++r) hist_c[r] = hist_c[r + 1];
                    hist_c[8] = st.ple_normd[(size_t) cidx];
                }
            });
        }

        // ---- mixer half ----
        t_add(TA.hcpre);
        hc_read(st, st.R.data(), w.hc_attn_norm, w.hc_attn_down_inject, w.hc_attn_up, N, HCD, LR, true,
                st.mixed.data(), st.inject.data());
        if (dbg_enabled() && pos < 2)
            std::fprintf(stderr, "pos%lld L%lld attn_mix |mixed|=%.3f inj0=%.3f R=%.3f\n", (long long) pos,
                         (long long) l, vec_norm(st.mixed.data(), N), st.inject[0], vec_norm(st.R.data(), HCD));
        t_add(TA.hc);
        if (cfg.recurrent_layers[(size_t) l]) {
            // SSM: fused qkv+gate + beta/alpha projections of `mixed`
            // (one GPU round-trip when both clear the offload threshold).
            std::vector<float> ba((size_t) 2 * st.ssm_v);
            {
                const MvOut outs[2] = {{&w.attn_qkv_gate, st.qkvz.data()},
                                       {&w.ssm_beta_alpha, ba.data()}};
                mv_multi(st.mixed.data(), outs, 2);
            }
            t_add(TA.ssmproj);
            float* qkv = st.qkvz.data();
            float* z = st.qkvz.data() + st.ssm_channels;
            SsmRuntime& sr = st.ssm[(size_t) l];
            kernels::causal_conv1d_step(qkv, w.ssm_conv, nullptr, sr.conv_hist.data(), st.convout.data(),
                                        st.ssm_channels, st.ssm_convk);
            silu_inplace(st.convout.data(), st.ssm_channels);
            const int64_t qk = st.ssm_state * st.ssm_k;  // 2048
            float* q = st.convout.data();
            float* k = st.convout.data() + qk;
            float* v = st.convout.data() + 2 * qk;
            l2_norm_rows(q, st.ssm_k, st.ssm_state, eps);
            l2_norm_rows(k, st.ssm_k, st.ssm_state, eps);
            // ba computed with the qkv projection above.
            for (int64_t h = 0; h < st.ssm_v; ++h) {
                st.beta[(size_t) h] = sigmoidf(ba[h]);
                st.gate_log[(size_t) h] = softplusf(ba[st.ssm_v + h] + w.ssm_dt[h]) * w.ssm_a[h];
            }
            // expand q/k heads modulo (h % h_k), pre-scale q by 1/sqrt(state)
            const float qscale = 1.0f / std::sqrt((float) st.ssm_state);
            for (int64_t h = 0; h < st.ssm_v; ++h) {
                const int64_t kh = h % st.ssm_k;
                for (int64_t i = 0; i < st.ssm_state; ++i) {
                    st.qexp[(size_t) h * st.ssm_state + i] = q[(size_t) kh * st.ssm_state + i] * qscale;
                    st.kexp[(size_t) h * st.ssm_state + i] = k[(size_t) kh * st.ssm_state + i];
                }
            }
            bool gpu_delta = false;
            if (gpu_ssm_wanted()) {
                thread_local std::vector<float> gv;
                gv.assign((size_t) st.ssm_v, 0.0f);
                for (int64_t h = 0; h < st.ssm_v; ++h)
                    gv[(size_t) h] = std::exp(st.gate_log[(size_t) h]);
                gpu_delta = sm89_gpu_delta_step(
                    (int) l, sr.delta.s.empty() ? nullptr : sr.delta.s.data(),
                    st.qexp.data(), st.kexp.data(), v, st.beta.data(), gv.data(),
                    st.o4096.data(), st.ssm_v, st.ssm_state, st.ssm_state);
            }
            if (!gpu_delta)
                kernels::gated_delta_step(sr.delta, st.qexp.data(), st.kexp.data(), v,
                                          st.beta.data(), st.gate_log.data(),
                                          st.o4096.data(), st.ssm_v, st.ssm_state,
                                          st.ssm_state);
            t_add(TA.ssmdelta);
            // gated norm: rms(o)*ssm_norm*sigmoid(z), per v-head
            kernels::parallel_for_chunks(st.ssm_v, st.ssm_v * st.ssm_state,
                                         [&](int64_t h0, int64_t h1) {
                for (int64_t h = h0; h < h1; ++h) {
                    kernels::rms_norm(st.o4096.data() + h * st.ssm_state, w.ssm_norm, st.y4096.data() + h * st.ssm_state,
                                      st.ssm_state, eps);
                    for (int64_t i = 0; i < st.ssm_state; ++i) {
                        const float zv = z[(size_t) h * st.ssm_state + i];
                        st.y4096[(size_t) h * st.ssm_state + i] *= sigmoidf(zv);
                    }
                }
            });
            t_add(TA.ssmnorm);
            mv(w.ssm_out, st.y4096.data(), st.block_out.data());
            t_add(TA.ssm);
        } else {
            t_add(TA.hc);
            // full attention with indexer selection
            AttnRuntime& ar = st.attn[(size_t) l];
            const int64_t block = cfg.compress_ratios[(size_t) l] > 0 ? cfg.compress_ratios[(size_t) l] : 4;
            if (block > 4) throw std::runtime_error("model: compress_ratio > 4 unsupported");
            // indexer raw key (append before any norm; reuses ple_val scratch)
            mv(w.idx_k, st.mixed.data(), st.ple_val.data());
            const float* idx_raw = st.ple_val.data();
            const int64_t slot = pos % block;
            if (pos == 0 && !ar.dead_set) {
                kernels::rms_norm(idx_raw, w.idx_k_norm, ar.dead, st.idx_dim, eps);
                ar.dead_set = true;
            }
            if (slot < block - 1) {
                std::memcpy(ar.tail[(size_t) slot], idx_raw, (size_t) st.idx_dim * sizeof(float));
            } else {
                // complete the block: mean of raw keys, norm, rope at block's first cell
                if (st.idx_dim > 256) throw std::runtime_error("model: idx_dim > 256 unsupported");
                float meanv[256];
                for (int64_t i = 0; i < st.idx_dim; ++i) meanv[i] = idx_raw[i];
                for (int64_t s2 = 0; s2 < block - 1; ++s2)
                    for (int64_t i = 0; i < st.idx_dim; ++i) meanv[i] += ar.tail[(size_t) s2][(size_t) i];
                const float inv_b = 1.0f / (float) block;
                for (int64_t i = 0; i < st.idx_dim; ++i) meanv[i] *= inv_b;
                float pooled_new[256];
                kernels::rms_norm(meanv, w.idx_k_norm, pooled_new, st.idx_dim, eps);
                { auto tr = cell_triple(st, pos - (block - 1)); rope_heads3(pooled_new, 1, st.idx_dim, tr.data(), rope, st.packed_one); }
                ar.pooled.insert(ar.pooled.end(), pooled_new, pooled_new + st.idx_dim);
            }
            // K, V
            {
                const MvOut outs[3] = {{&w.attn_k, st.kcur.data()},
                                       {&w.attn_v, st.vcur.data()},
                                       {&w.attn_q, st.qfull.data()}};
                mv_multi(st.mixed.data(), outs, 3);
            }
            for (int64_t h = 0; h < NKV; ++h)
                kernels::rms_norm(st.kcur.data() + h * HD, w.attn_k_norm, st.kcur.data() + h * HD, HD, eps);
            { auto tr = cell_triple(st, pos); rope_heads3(st.kcur.data(), NKV, HD, tr.data(), rope, st.packed_k); }
            ar.kcache.insert(ar.kcache.end(), st.kcur.begin(), st.kcur.end());
            ar.vcache.insert(ar.vcache.end(), st.vcur.begin(), st.vcur.end());
            // GPU KV upload for long-context decode attention (opt-in).
            {
                const int64_t attn_min = gpu_attn_decode_minpos();
                if (attn_min >= 0 && pos > attn_min) {
                    const bool kv_q4 = gpu_kv_q4_host();
                    const int64_t BKB = kv_q4 ? 18 : 34;
                    auto quantize_into = [&](const float* src, int64_t ncells, uint8_t* dst) {
                        const int64_t nblk = NKV * (HD / 32);
                        for (int64_t idx = 0; idx < ncells * nblk; ++idx) {
                            const float* row = src + (size_t) idx * 32;
                            float amax = 0.0f;
                            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(row[i]));
                            uint8_t* blk = dst + (size_t) idx * BKB;
                            const float scale = kv_q4 ? amax / 7.0f : amax / 127.0f;
                            const uint16_t sbits = f32_to_f16(scale);
                            std::memcpy(blk, &sbits, 2);
                            if (kv_q4) {
                                if (scale > 0.0f) {
                                    const float inv = 1.0f / scale;
                                    for (int j = 0; j < 16; ++j) {
                                        int lo = (int) std::lrint(row[2 * j] * inv) + 8;
                                        int hi = (int) std::lrint(row[2 * j + 1] * inv) + 8;
                                        lo = std::max(0, std::min(15, lo));
                                        hi = std::max(0, std::min(15, hi));
                                        blk[2 + j] = (uint8_t) (lo | (hi << 4));
                                    }
                                } else {
                                    std::memset(blk + 2, 0x88, 16);
                                }
                            } else if (scale > 0.0f) {
                                const float inv = 1.0f / scale;
                                for (int i = 0; i < 32; ++i) {
                                    int v = (int) std::lrint(row[i] * inv);
                                    blk[2 + i] = (uint8_t) (int8_t) std::max(-127, std::min(127, v));
                                }
                            } else {
                                std::memset(blk + 2, 0, 32);
                            }
                        }
                    };
                    thread_local std::vector<uint8_t> kq, vq;
                    if (pos == attn_min + 1) {
                        const int64_t ncells = pos + 1;
                        kq.assign((size_t) ncells * NKV * (HD / 32) * BKB, 0);
                        vq.assign((size_t) ncells * NKV * (HD / 32) * BKB, 0);
                        quantize_into(ar.kcache.data(), ncells, kq.data());
                        quantize_into(ar.vcache.data(), ncells, vq.data());
                        if (sm89_gpu_kv_upload((int) l, 0, kq.data(), vq.data(), ncells, NKV, HD))
                            ar.kv_upto = ncells;
                    } else {
                        kq.assign((size_t) NKV * (HD / 32) * BKB, 0);
                        vq.assign((size_t) NKV * (HD / 32) * BKB, 0);
                        quantize_into(st.kcur.data(), 1, kq.data());
                        quantize_into(st.vcur.data(), 1, vq.data());
                        if (sm89_gpu_kv_upload((int) l, pos, kq.data(), vq.data(), 1, NKV, HD) &&
                            ar.kv_upto == pos)
                            ar.kv_upto = pos + 1;
                    }
                }
            }
            // Q (first half of each head block) + gate (second half)
            // attn_q computed with the K/V projections above.
            for (int64_t h = 0; h < NH; ++h)
                kernels::rms_norm(st.qfull.data() + h * 2 * HD, w.attn_q_norm, st.attn_gated.data() + h * HD, HD, eps);
            // attn_gated temporarily holds the normed q (heads x HD contiguous)
            { auto tr = cell_triple(st, pos); rope_heads3(st.attn_gated.data(), NH, HD, tr.data(), rope, st.packed_q); }
            // indexer query
            mv(w.idx_q, st.mixed.data(), st.qidx.data());
            for (int64_t h = 0; h < st.idx_heads; ++h)
                kernels::rms_norm(st.qidx.data() + h * st.idx_dim, w.idx_q_norm, st.qidx.data() + h * st.idx_dim,
                                  st.idx_dim, eps);
            { auto tr = cell_triple(st, pos); rope_heads3(st.qidx.data(), st.idx_heads, st.idx_dim, tr.data(), rope, st.packed_iq); }
            // selection: per-cell score = its block's score; tail block uses the dead key +1e9
            const int64_t n_kv = pos + 1;
            const int64_t n_bid = n_kv / block;
            st.block_scores.assign((size_t) n_bid + 1, 0.0f);
            auto block_score = [&](const float* key) {
                float s = 0.0f;
                for (int64_t h = 0; h < st.idx_heads; ++h) {
                    float d = 0.0f;
                    const float* qh = st.qidx.data() + h * st.idx_dim;
                    for (int64_t i = 0; i < st.idx_dim; ++i) d += key[i] * qh[i];
                    if (d > 0.0f) s += d;
                }
                return s;
            };
            for (int64_t b = 0; b < n_bid; ++b)
                st.block_scores[(size_t) b] = block_score(ar.pooled.data() + (size_t) b * st.idx_dim);
            if (n_kv % block != 0) st.block_scores[(size_t) n_bid] = block_score(ar.dead) + 1e9f;
            const int64_t width = std::min(n_kv, st.idx_topk + block - 1);
            st.sel_ids.clear();
            if (n_kv <= width) {
                for (int64_t i = 0; i < n_kv; ++i) st.sel_ids.push_back((int) i);
            } else {
                std::vector<int> ids((size_t) n_kv);
                for (int64_t i = 0; i < n_kv; ++i) ids[(size_t) i] = (int) i;
                auto cell_score = [&](int cell) { return st.block_scores[(size_t) std::min<int64_t>(cell / block, n_bid)]; };
                std::nth_element(ids.begin(), ids.begin() + width, ids.end(), [&](int a2, int b2) {
                    const float sa = cell_score(a2), sb = cell_score(b2);
                    if (sa != sb) return sa > sb;
                    return a2 < b2;
                });
                ids.resize((size_t) width);
                std::sort(ids.begin(), ids.end());
                st.sel_ids = std::move(ids);
            }
            // attention (GQA: kv head = q / (NH/NKV)), then the sigmoid gate from q's second half
            const float scale = 1.0f / std::sqrt((float) HD);
            float* attn_out = st.y4096.data();  // NH*HD scratch (4096 = 16*256)
            bool gpu_done = false;
            {
                const int64_t attn_min = gpu_attn_decode_minpos();
                // kv_upto==pos+1 iff every cell is resident in the GPU KV
                // cache; past the device cap uploads fail and the kernel
                // would read unwritten cells - stay on CPU there.
                if (attn_min >= 0 && pos > attn_min && ar.kv_upto == pos + 1) {
                    int32_t cnt = (int32_t) st.sel_ids.size();
                    gpu_done = sm89_gpu_attention((int) l, st.attn_gated.data(), 1, NH, NKV, HD,
                                                  st.sel_ids.data(), &cnt, cnt, attn_out);
                    if (gpu_done) {
                        for (int64_t h = 0; h < NH; ++h) {
                            float* oh = attn_out + h * HD;
                            const float* gate_h = st.qfull.data() + h * 2 * HD + HD;
                            for (int64_t i = 0; i < HD; ++i) oh[i] *= sigmoidf(gate_h[i]);
                        }
                    }
                }
            }
            if (!gpu_done) {
            st.att_scores.assign(st.sel_ids.size(), 0.0f);
            for (int64_t h = 0; h < NH; ++h) {
                const int64_t kvh = h / (NH / NKV);
                const float* qh = st.attn_gated.data() + h * HD;
                for (size_t j = 0; j < st.sel_ids.size(); ++j) {
                    const float* kk = ar.kcache.data() + ((size_t) st.sel_ids[j] * NKV + kvh) * HD;
                    float d = 0.0f;
                    for (int64_t i = 0; i < HD; ++i) d += qh[i] * kk[i];
                    st.att_scores[j] = d * scale;
                }
                kernels::softmax(st.att_scores.data(), (int64_t) st.sel_ids.size());
                float* oh = attn_out + h * HD;
                std::memset(oh, 0, (size_t) HD * sizeof(float));
                for (size_t j = 0; j < st.sel_ids.size(); ++j) {
                    const float wgt = st.att_scores[j];
                    if (wgt == 0.0f) continue;
                    const float* vv = ar.vcache.data() + ((size_t) st.sel_ids[j] * NKV + kvh) * HD;
                    for (int64_t i = 0; i < HD; ++i) oh[i] += wgt * vv[i];
                }
                const float* gate_h = st.qfull.data() + h * 2 * HD + HD;
                for (int64_t i = 0; i < HD; ++i) oh[i] *= sigmoidf(gate_h[i]);
            }
            }  // if (!gpu_done)
            // attn_out lives in y4096[0..NH*HD]; copy to the gated buffer for the output proj
            std::memcpy(st.attn_gated.data(), attn_out, (size_t) NH * HD * sizeof(float));
            mv(w.attn_output, st.attn_gated.data(), st.block_out.data());
        }
        if (dbg_enabled() && pos < 2)
            std::fprintf(stderr, "pos%lld L%lld mixer_out |bo|=%.3f\n", (long long) pos, (long long) l,
                         vec_norm(st.block_out.data(), N));
        t_add(TA.attn);
        hc_combine(st.R.data(), st.block_out.data(), st.inject.data(), N, HC);
        if (dbg_enabled() && pos < 2)
            std::fprintf(stderr, "pos%lld L%lld after_attn_comb |R|=%.3f\n", (long long) pos, (long long) l,
                         vec_norm(st.R.data(), HCD));

        t_add(TA.mixer);
        // ---- FFN half (MoE) ----
        hc_read(st, st.R.data(), w.hc_ffn_norm, w.hc_ffn_down_inject, w.hc_ffn_up, N, HCD, LR, true,
                st.mixed.data(), st.inject.data());
        {
            float* out = st.block_out.data();
            std::memset(out, 0, (size_t) N * sizeof(float));
            const int64_t kk = cfg.expert_used;
            int ids[64];
            float wts[64];
            bool router_gpu = false;
            if (gpu_router_wanted() && !float_acts_on()) {
                int32_t gids[64];
                float gw[64];
                router_gpu = sm89_gpu_router(w.ffn_gate_inp.type, w.ffn_gate_inp.data,
                                             w.ffn_gate_inp.rows(), N, st.mixed.data(), kk,
                                             gids, gw);
                if (router_gpu) {
                    for (int64_t i = 0; i < kk; ++i) {
                        ids[i] = gids[i];
                        wts[i] = gw[i];
                    }
                }
            }
            if (!router_gpu) {
            mv(w.ffn_gate_inp, st.mixed.data(), st.logits256.data());
            // softmax over all experts (double sum), stable top-k by index, renormalize with clamp
            float mx = st.logits256[0];
            for (int64_t e = 1; e < cfg.expert_count; ++e) mx = std::max(mx, st.logits256[(size_t) e]);
            double sum = 0.0;
            for (int64_t e = 0; e < cfg.expert_count; ++e) {
                const double p = std::exp((double) st.logits256[(size_t) e] - (double) mx);
                st.probs256[(size_t) e] = (float) p;
                sum += p;
            }
            for (int64_t e = 0; e < cfg.expert_count; ++e) st.probs256[(size_t) e] = (float) ((double) st.probs256[(size_t) e] / sum);
            std::vector<char> taken((size_t) cfg.expert_count, 0);
            for (int64_t i = 0; i < kk; ++i) {
                float bv = -INFINITY;
                int bi = (int) cfg.expert_count;
                for (int64_t e = 0; e < cfg.expert_count; ++e) {
                    if (taken[(size_t) e]) continue;
                    const float pe = st.probs256[(size_t) e];
                    if (pe > bv) { bv = pe; bi = (int) e; }
                }
                ids[i] = bi;
                wts[i] = bv;
                taken[(size_t) bi] = 1;
            }
            }  // if (!router_gpu)
            double wsum = 0.0;
            for (int64_t i = 0; i < kk; ++i) wsum += (double) wts[i];
            if (adapt_pin_wanted() && !st.pin_counts.empty()) {
                float* pc = st.pin_counts.data() + (size_t) l * (size_t) cfg.expert_count;
                for (int64_t i = 0; i < kk; ++i) pc[ids[i]]++;
            }
            const double wsc = std::max(wsum, 6.103515625e-05);  // 2^-14
            // Basalt --route-tail-skip (T=1 form): drop entries ranked >= R
            // whose expert no GPU holds; survivors keep wts/wsc with NO
            // renormalisation (wsc frozen above). Decode-only: active from
            // the last prompt token onward (route_from_pos). Window coupling
            // across batch/spec rows is a Phase-4 concern (see
            // tests/parity_vs_basalt/README.md).
            bool drop[64] = {};
            if (cfg.route_tail_skip > 0 && pos >= st.route_from_pos) {
                for (int64_t i = 0; i < kk; ++i) {
                    int64_t rank = 0;
                    for (int64_t j = 0; j < kk; ++j)
                        if (wts[j] > wts[i] || (wts[j] == wts[i] && j < i)) ++rank;
                    const bool held = !cfg.route_held.empty() &&
                                      cfg.route_held[(size_t) l * (size_t) cfg.expert_count +
                                                     (size_t) ids[i]] != 0;
                    drop[i] = !held && rank >= cfg.route_tail_skip;
                }
            }
            if (FILE* dfp = routing_dump_fp()) {
                std::fprintf(dfp, "R pos=%lld layer=%lld ids=", (long long) pos, (long long) l);
                for (int64_t i = 0; i < kk; ++i) std::fprintf(dfp, "%s%d", i ? "," : "", drop[i] ? -1 : ids[i]);
                std::fprintf(dfp, " wts=");
                for (int64_t i = 0; i < kk; ++i)
                    std::fprintf(dfp, "%s%.9g", i ? "," : "", drop[i] ? 0.0f : (float) ((double) wts[i] / wsc));
                std::fprintf(dfp, "\n");
            }
            t_add(TA.router);
            const int64_t rows_per = w.ffn_gate_exps.rows();
            const int64_t ffn = cfg.expert_ffn;
            // Grouped GPU expert path (one launch per matrix for all picked
            // experts); falls back to the per-expert CPU loop on any failure.
            bool grouped = false;
            {
                // Compact survivors (dropped entries contribute exactly 0;
                // skipping their compute is FP-exact vs zero-weight terms).
                int32_t ids32[64];
                float gwts[64];
                int64_t kkg = 0;
                for (int64_t i = 0; i < kk; ++i) {
                    if (drop[i]) continue;
                    ids32[kkg] = ids[i];
                    gwts[kkg] = (float) ((double) wts[i] / wsc);
                    ++kkg;
                }
                const uint64_t gstride = (uint64_t) rows_per * (uint64_t) row_bytes(w.ffn_gate_exps.type, N);
                const uint64_t ustride = (uint64_t) rows_per * (uint64_t) row_bytes(w.ffn_up_exps.type, N);
                const uint64_t dstride = (uint64_t) w.ffn_down_exps.rows() * (uint64_t) row_bytes(w.ffn_down_exps.type, ffn);
                grouped = kkg > 0 &&
                          kernels::experts_chain(w.ffn_gate_exps.type, w.ffn_gate_exps.data, gstride,
                                                 w.ffn_up_exps.type, w.ffn_up_exps.data, ustride,
                                                 w.ffn_down_exps.type, w.ffn_down_exps.data, dstride,
                                                 ids32, kkg, ffn, N, st.mixed.data(),
                                                 st.edown_all.data());
                if (!grouped) {
                    grouped = kkg > 0 &&
                              kernels::experts_matvec(w.ffn_gate_exps.type, w.ffn_gate_exps.data, gstride,
                                                      ids32, kkg, ffn, N, st.mixed.data(), 0, st.egate_all.data()) &&
                              kernels::experts_matvec(w.ffn_up_exps.type, w.ffn_up_exps.data, ustride,
                                                      ids32, kkg, ffn, N, st.mixed.data(), 0, st.eup_all.data());
                    if (grouped) {
                        kernels::silu_mul(st.egate_all.data(), st.eup_all.data(), kkg * ffn);
                        grouped = kernels::experts_matvec(w.ffn_down_exps.type, w.ffn_down_exps.data, dstride,
                                                          ids32, kkg, N, ffn, st.egate_all.data(), ffn,
                                                          st.edown_all.data());
                    }
                }
                if (grouped) {
                    for (int64_t i = 0; i < kkg; ++i) {
                        const float* ed = st.edown_all.data() + (size_t) i * (size_t) N;
                        for (int64_t j = 0; j < N; ++j) out[j] += gwts[i] * ed[j];
                    }
                }
            }
            if (!grouped) {
                for (int64_t i = 0; i < kk; ++i) {
                    if (drop[i]) continue;
                    const int e = ids[i];
                    const float wgt = (float) ((double) wts[i] / wsc);
                    const uint8_t* gbase = w.ffn_gate_exps.data + (size_t) e * (size_t) rows_per * (size_t) row_bytes(w.ffn_gate_exps.type, N);
                    const uint8_t* ubase = w.ffn_up_exps.data + (size_t) e * (size_t) rows_per * (size_t) row_bytes(w.ffn_up_exps.type, N);
                    const uint8_t* dbase = w.ffn_down_exps.data + (size_t) e * (size_t) w.ffn_down_exps.rows() * (size_t) row_bytes(w.ffn_down_exps.type, ffn);
                    mv_rows(gbase, w.ffn_gate_exps.type, N, 0, ffn, st.mixed.data(), st.egate.data());
                    mv_rows(ubase, w.ffn_up_exps.type, N, 0, ffn, st.mixed.data(), st.eup.data());
                    kernels::silu_mul(st.egate.data(), st.eup.data(), ffn);
                    mv_rows(dbase, w.ffn_down_exps.type, ffn, 0, N, st.egate.data(), st.edown.data());
                    for (int64_t j = 0; j < N; ++j) out[j] += wgt * st.edown[(size_t) j];
                }
            }
            t_add(TA.experts);
            // shared expert, sigmoid scalar gate added plain
            float sgw;
            bool shexpert_gpu = false;
            float sg_gpu = 0.0f;
            if (shexpert_chain_wanted()) {
                shexpert_gpu = sm89_gpu_shared_chain(
                    w.ffn_gate_shexp.type, w.ffn_gate_shexp.data, w.ffn_gate_shexp.rows(),
                    w.ffn_up_shexp.type, w.ffn_up_shexp.data, w.ffn_up_shexp.rows(),
                    w.ffn_down_shexp.type, w.ffn_down_shexp.data, N, st.mixed.data(),
                    w.ffn_gate_inp_shexp, st.sdown.data(), &sg_gpu);
            }
            if (shexpert_gpu) {
                sgw = sigmoidf(sg_gpu);
            } else {
                {
                    const MvOut outs[2] = {{&w.ffn_gate_shexp, st.sgate.data()},
                                           {&w.ffn_up_shexp, st.sup.data()}};
                    mv_multi(st.mixed.data(), outs, 2);
                }
                kernels::silu_mul(st.sgate.data(), st.sup.data(), cfg.shared_expert_ffn);
                mv(w.ffn_down_shexp, st.sgate.data(), st.sdown.data());
                double sg = 0.0;
                for (int64_t j = 0; j < N; ++j) sg += (double) w.ffn_gate_inp_shexp[j] * (double) st.mixed[(size_t) j];
                sgw = sigmoidf((float) sg);
            }
            for (int64_t j = 0; j < N; ++j) out[j] += sgw * st.sdown[(size_t) j];
        }
        if (dbg_enabled() && pos < 2)
            std::fprintf(stderr, "pos%lld L%lld ffn_out |bo|=%.3f\n", (long long) pos, (long long) l,
                         vec_norm(st.block_out.data(), N));
        hc_combine(st.R.data(), st.block_out.data(), st.inject.data(), N, HC);
    }

    // head: final HC mix (no inject) -> output projection -> argmax
    hc_read(st, st.R.data(), st.out_hc_norm, st.out_hc_down, st.out_hc_up, N, HCD, LR, false,
            st.final_mixed.data(), nullptr);
    mv(st.output, st.final_mixed.data(), st.logits_vocab.data());
    uint32_t best = 0;
    float bv = st.logits_vocab[0];
    for (uint32_t i = 1; i < st.vocab; ++i) {
        if (st.logits_vocab[i] > bv) { bv = st.logits_vocab[i]; best = i; }
    }
    if (logits_dump_on() || routing_dump_fp()) {
        uint32_t top_ids[5] = {};
        float top_vals[5] = {};
        int n_top = 0;
        for (uint32_t i = 0; i < st.vocab; ++i) {
            float v = st.logits_vocab[i];
            int at = n_top;
            for (int k = 0; k < n_top; ++k)
                if (v > top_vals[k]) { at = k; break; }
            if (at < 5) {
                for (int k = std::min(n_top, 4); k > at; --k) { top_ids[k] = top_ids[k - 1]; top_vals[k] = top_vals[k - 1]; }
                top_ids[at] = i;
                top_vals[at] = v;
                if (n_top < 5) ++n_top;
            }
        }
        FILE* out = routing_dump_fp() ? routing_dump_fp() : stderr;
        std::fprintf(out, "L pos=%lld top=", (long long) pos);
        for (int k = 0; k < n_top; ++k) std::fprintf(out, "%s%u:%.9g", k ? "," : "", top_ids[k], (double) top_vals[k]);
        std::fprintf(out, "\n");
    }
    if (dbg_enabled()) {
        uint32_t second = 0;
        float sv = -INFINITY;
        for (uint32_t i = 0; i < st.vocab; ++i) {
            if (i == best) continue;
            if (st.logits_vocab[i] > sv) { sv = st.logits_vocab[i]; second = i; }
        }
        std::fprintf(stderr,
                     "pos%lld head |mixed|=%.3f best=%u logit=%.3f second=%u margin=%.3f logit9338=%.3f "
                     "logit17163=%.3f\n",
                     (long long) pos, vec_norm(st.final_mixed.data(), N), best, bv, second, bv - sv,
                     st.vocab > 9338 ? st.logits_vocab[9338] : 0.0f,
                     st.vocab > 17163 ? st.logits_vocab[17163] : 0.0f);
    }
    if (timing_on) {
        t_add(TA.rest);
        ++TA.tokens;
        if (TA.tokens % 64 == 0) {
            std::fprintf(stderr,
                         "sm89-timing tokens=%lld mixer=%.1fms router=%.1fms experts=%.1fms rest=%.1fms "
                         "hcpre=%.1fms hc=%.1fms ssm=%.1fms attn=%.1fms "
                         "ssmproj=%.1fms ssmdelta=%.1fms ssmnorm=%.1fms\n",
                         (long long) TA.tokens, TA.mixer, TA.router, TA.experts, TA.rest,
                         TA.hcpre, TA.hc, TA.ssm, TA.attn,
                         TA.ssmproj, TA.ssmdelta, TA.ssmnorm);
            TA = TimingAcc{};
        }
    }
    maybe_adapt_pin(st, cfg);
    st.seq.push_back(token);
    st.pos = pos + 1;
    return best;
}

// ---- recurrent-state snapshot/restore (Phase 4 speculative rollback) ----
// Fixed-size state (SSM delta 60 MiB dominates) is copied; KV/pooled/seq
// are append-only and restored by truncation. See scout audit: 63.1 MiB.
struct StateSnapshot {
    std::vector<std::vector<float>> delta;      // per ssm[] entry (empty preserved)
    std::vector<std::vector<float>> conv_hist;  // per ssm[] entry
    std::vector<float> ple_hist;
    struct AttnSnap {
        size_t klen = 0, vlen = 0, plen = 0;
        float tail[3][128] = {};
        float dead[128] = {};
        bool dead_set = false;
    };
    std::vector<AttnSnap> attn;  // per attn[] entry
    std::vector<uint32_t> seq;
    int64_t pos = 0;
    // Commit-by-replay retained inputs (filled by step_batch when
    // pos_snaps != nullptr): verify runs SSM/PLE against scratch state;
    // commit_replay replays kept rows' retained inputs into real state.
    // No per-position state copies (was 63.1MiB/row of ring copies).
    std::vector<std::vector<float>> retain_qkv;     // [layer][B*ssm_channels]
    std::vector<std::vector<float>> retain_beta;    // [layer][B*ssm_v]
    std::vector<std::vector<float>> retain_gate;    // [layer][B*ssm_v]
    std::vector<std::vector<float>> scratch_delta;  // [layer] final verify delta
    std::vector<std::vector<float>> scratch_conv;   // [layer] final verify conv hist
    std::vector<float> retain_ple_normd;            // [B*HCD]
    std::vector<float> scratch_ple_hist;            // final verify PLE hist
    struct AttnPos {
        size_t klen = 0, vlen = 0, plen = 0;
        float tail[3][128] = {};
        float dead[128] = {};
        bool dead_set = false;
    };
    std::vector<std::vector<AttnPos>> attn_pos;  // [b][attn idx]
};

StateSnapshot save_snapshot(ModelImpl& st, bool with_fixed = true) {
    StateSnapshot s;
    if (with_fixed) {
        s.delta.resize(st.ssm.size());
        s.conv_hist.resize(st.ssm.size());
        for (size_t i = 0; i < st.ssm.size(); ++i) {
            if (gpu_ssm_wanted() && !st.ssm[i].delta.s.empty())
                sm89_gpu_ssm_to_host((int) i, st.ssm[i].delta.s.data(),
                                     (int64_t) st.ssm[i].delta.s.size());
            s.delta[i] = st.ssm[i].delta.s;
            s.conv_hist[i] = st.ssm[i].conv_hist;
        }
    }
    s.ple_hist = st.ple_hist;
    s.attn.resize(st.attn.size());
    for (size_t i = 0; i < st.attn.size(); ++i) {
        s.attn[i].klen = st.attn[i].kcache.size();
        s.attn[i].vlen = st.attn[i].vcache.size();
        s.attn[i].plen = st.attn[i].pooled.size();
        std::memcpy(s.attn[i].tail, st.attn[i].tail, sizeof(s.attn[i].tail));
        std::memcpy(s.attn[i].dead, st.attn[i].dead, sizeof(s.attn[i].dead));
        s.attn[i].dead_set = st.attn[i].dead_set;
    }
    s.seq = st.seq;
    s.pos = st.pos;
    return s;
}

void restore_snapshot(ModelImpl& st, const StateSnapshot& s) {
    for (size_t i = 0; i < st.ssm.size() && i < s.delta.size(); ++i) {
        st.ssm[i].delta.s = s.delta[i];
        if (gpu_ssm_wanted() && !st.ssm[i].delta.s.empty())
            sm89_gpu_ssm_from_host((int) i, st.ssm[i].delta.s.data(),
                                   (int64_t) st.ssm[i].delta.s.size());
        st.ssm[i].conv_hist = s.conv_hist[i];
    }
    st.ple_hist = s.ple_hist;
    for (size_t i = 0; i < st.attn.size() && i < s.attn.size(); ++i) {
        st.attn[i].kcache.resize(s.attn[i].klen);
        st.attn[i].vcache.resize(s.attn[i].vlen);
        st.attn[i].pooled.resize(s.attn[i].plen);
        std::memcpy(st.attn[i].tail, s.attn[i].tail, sizeof(s.attn[i].tail));
        std::memcpy(st.attn[i].dead, s.attn[i].dead, sizeof(s.attn[i].dead));
        st.attn[i].dead_set = s.attn[i].dead_set;
        st.attn[i].kv_upto = 0;  // device cells past the restored prefix may be stale
    }
    st.seq = s.seq;
    st.pos = s.pos;
}

// ---- layer-major batched step (Phase 4): processes B input tokens through
// all layers, returning per-position greedy predictions. Weight rows are
// read once per batch via matvec_batch / flattened experts; recurrent
// state (SSM conv+delta, PLE hist, indexer tail/pooled, KV appends) is
// advanced strictly in ascending position order, and attention per query
// sees only its causal prefix — per-position math matches sequential
// step_token. Commits seq/pos at the end (no commit on the caller's
// behalf beyond that; rollback via save/restore_snapshot).
// Restore to the state after `accepted` batch positions (accepted>=1 uses
// the per-position rings; accepted==0 restores the base snapshot).
// Commit a verify window: advance real SSM/PLE state by the first
// n_keep rows only. Full accept copies the verify scratch state once;
// partial accept replays retained conv inputs + post-transform
// beta/gate through the real conv/delta state (bitwise same ops as
// verify). Attn KV/pooled appends truncate to the attn_pos entry;
// seq/pos commit here (step_batch deferred them when pos_snaps set).
void commit_replay(ModelImpl& st, const ModelConfig& cfg, StateSnapshot& snap,
                   const uint32_t* tokens, int64_t B, int64_t n_keep) {
    const int64_t HCD = cfg.hc_count * cfg.hidden;
    const int64_t qk = st.ssm_state * st.ssm_k;
    const float qscale = 1.0f / std::sqrt((float) st.ssm_state);
    const float eps = (float) st.eps;
    const bool full = n_keep >= B;
    // PLE history
    if (!snap.retain_ple_normd.empty()) {
        if (full) {
            st.ple_hist = snap.scratch_ple_hist;
        } else {
            for (int64_t b = 0; b < n_keep; ++b) {
                const float* normd = snap.retain_ple_normd.data() + (size_t) b * HCD;
                kernels::parallel_for_chunks(HCD, HCD, [&](int64_t c0, int64_t c1) {
                    for (int64_t cidx = c0; cidx < c1; ++cidx) {
                        float* hist_c = st.ple_hist.data() + cidx * 9;
                        for (int r = 0; r < 8; ++r) hist_c[r] = hist_c[r + 1];
                        hist_c[8] = normd[(size_t) cidx];
                    }
                });
            }
        }
    }
    // SSM layers
    for (size_t li = 0; li < st.ssm.size(); ++li) {
        if (!cfg.recurrent_layers[li]) continue;
        auto& sr = st.ssm[li];
        const LayerW& w = st.layers[li];
        const bool layer_full = full && li < snap.scratch_delta.size() &&
                                !snap.scratch_delta[li].empty() &&
                                li < snap.scratch_conv.size() &&
                                !snap.scratch_conv[li].empty();
        if (layer_full) {
            sr.delta.s = snap.scratch_delta[li];
            sr.conv_hist = snap.scratch_conv[li];
        } else if (li < snap.retain_qkv.size() && !snap.retain_qkv[li].empty()) {
            for (int64_t b = 0; b < n_keep; ++b) {
                const float* qkv = snap.retain_qkv[li].data() + (size_t) b * st.ssm_channels;
                kernels::causal_conv1d_step(qkv, w.ssm_conv, nullptr, sr.conv_hist.data(),
                                            st.convout.data(), st.ssm_channels, st.ssm_convk);
                silu_inplace(st.convout.data(), st.ssm_channels);
                float* q = st.convout.data();
                float* k = st.convout.data() + qk;
                float* v = st.convout.data() + 2 * qk;
                l2_norm_rows(q, st.ssm_k, st.ssm_state, eps);
                l2_norm_rows(k, st.ssm_k, st.ssm_state, eps);
                for (int64_t h = 0; h < st.ssm_v; ++h) {
                    const int64_t kh = h % st.ssm_k;
                    for (int64_t i = 0; i < st.ssm_state; ++i) {
                        st.qexp[(size_t) h * st.ssm_state + i] =
                            q[(size_t) kh * st.ssm_state + i] * qscale;
                        st.kexp[(size_t) h * st.ssm_state + i] =
                            k[(size_t) kh * st.ssm_state + i];
                    }
                }
                kernels::gated_delta_step(sr.delta, st.qexp.data(), st.kexp.data(), v,
                                          snap.retain_beta[li].data() + (size_t) b * st.ssm_v,
                                          snap.retain_gate[li].data() + (size_t) b * st.ssm_v,
                                          st.o4096.data(), st.ssm_v, st.ssm_state, st.ssm_state);
            }
        }
        if (gpu_ssm_wanted() && !sr.delta.s.empty())
            sm89_gpu_ssm_from_host((int) li, sr.delta.s.data(), (int64_t) sr.delta.s.size());
    }
    // Attn: truncate appends + restore tail/dead from kept row's entry
    const int64_t b = n_keep - 1;
    for (size_t i = 0; i < st.attn.size(); ++i) {
        if ((int64_t) snap.attn_pos.size() > b && i < snap.attn_pos[(size_t) b].size()) {
            const auto& ap = snap.attn_pos[(size_t) b][i];
            st.attn[i].kcache.resize(ap.klen);
            st.attn[i].vcache.resize(ap.vlen);
            st.attn[i].pooled.resize(ap.plen);
            std::memcpy(st.attn[i].tail, ap.tail, sizeof(ap.tail));
            std::memcpy(st.attn[i].dead, ap.dead, sizeof(ap.dead));
            st.attn[i].dead_set = ap.dead_set;
            const int64_t cell_elems = cfg.head_count_kv * cfg.head_dim;
            if (cell_elems > 0)
                st.attn[i].kv_upto =
                    std::min(st.attn[i].kv_upto, (int64_t) (ap.klen / (size_t) cell_elems));
        }
    }
    st.seq.resize(snap.seq.size());
    for (int64_t i = 0; i < n_keep; ++i) st.seq.push_back(tokens[i]);
    st.pos = snap.pos + n_keep;
}

std::vector<uint32_t> step_batch(ModelImpl& st, const ModelConfig& cfg, const uint32_t* tokens,
                                 int64_t B, StateSnapshot* pos_snaps = nullptr,
                                 std::vector<float>* R_all_out = nullptr) {
    // step_batch's CPU delta/conv state must be authoritative at entry:
    // step_token with GPU SSM leaves host delta stale (device copy leads).
    // One device->host sync per batch call (~62MiB, ~3ms) when GPU SSM
    // state exists; no-op before first GPU delta use (host is authority).
    if (gpu_ssm_wanted()) {
        const size_t elems = (size_t) st.ssm_v * (size_t) st.ssm_state * (size_t) st.ssm_state;
        for (size_t i = 0; i < st.ssm.size(); ++i) {
            auto& d = st.ssm[i].delta.s;
            if (d.empty()) d.assign(elems, 0.0f);
            sm89_gpu_ssm_to_host((int) i, d.data(), (int64_t) d.size());
        }
    }
    const int64_t N = cfg.hidden, HC = cfg.hc_count, HCD = HC * N, LR = cfg.hc_low_rank;
    const int64_t HD = cfg.head_dim, NH = cfg.head_count, NKV = cfg.head_count_kv;
    const int64_t kk = cfg.expert_used;
    const float eps = (float) st.eps;
    const int64_t pos0 = st.pos;
    // SM89_TIMING batched-section buckets: 0 other, 1 ple, 2 ssm_prep,
    // 3 delta, 4 attn, 5 ffn (prefill/verify profiling).
    static const bool batch_timing = [] {
        const char* e = std::getenv("SM89_TIMING");
        return e && e[0] == '1';
    }();
    using bclk = std::chrono::steady_clock;
    static thread_local double bacc[9] = {};
    static thread_local int64_t bcalls = 0;
    auto blast = bclk::now();
    int bcur = 0;
    auto bsw = [&](int nb) {
        if (!batch_timing) return;
        const auto now = bclk::now();
        bacc[bcur] += std::chrono::duration<double, std::milli>(now - blast).count();
        blast = now;
        bcur = nb;
    };
    kernels::RopeSpec rope;
    rope.dim = cfg.rope_dim;
    for (int i = 0; i < 4; ++i) rope.sections[i] = cfg.rope_sections[i];
    rope.freq_base = cfg.rope_freq_base;

    auto seq_at = [&](int64_t p) -> int64_t {
        if (p < pos0) return (p >= 0 && p < (int64_t) st.seq.size()) ? (int64_t) st.seq[(size_t) p] : -1;
        const int64_t bi = p - pos0;
        return (bi >= 0 && bi < B) ? (int64_t) tokens[bi] : -1;
    };
    auto mvb = [&](const TensorRef& t, const float* in, float* out) {
        kernels::matvec_batch(t.data, t.type, t.rows(), t.cols(), in, B, out);
    };
    if (pos_snaps) {
        pos_snaps->retain_qkv.assign((size_t) cfg.block_count, {});
        pos_snaps->retain_beta.assign((size_t) cfg.block_count, {});
        pos_snaps->retain_gate.assign((size_t) cfg.block_count, {});
        pos_snaps->scratch_delta.assign(st.ssm.size(), {});
        pos_snaps->scratch_conv.assign(st.ssm.size(), {});
        pos_snaps->attn_pos.assign((size_t) B, std::vector<StateSnapshot::AttnPos>(st.attn.size()));
    }

    std::vector<float> R((size_t) B * HCD), mixed((size_t) B * N), block_out((size_t) B * N),
        inject((size_t) B * HC);
    for (int64_t b = 0; b < B; ++b) {
        if (!vision_embed_row(st, cfg, tokens[b], st.emb.data())) {
            const uint8_t* row =
                st.token_embd.data + (size_t) tokens[b] * (size_t) row_bytes(st.token_embd.type, N);
            if (type_supported_by_kernels(st.token_embd.type))
                dequantize_row(row, st.token_embd.type, N, st.emb.data());
            else
                dequant_row_local(st.token_embd.type, row, N, st.emb.data());
        }
        for (int64_t c = 0; c < HC; ++c)
            std::memcpy(R.data() + (size_t) b * HCD + c * N, st.emb.data(), (size_t) N * sizeof(float));
    }

    std::vector<float> ple_emb, ple_key_raw_all, ple_val_all, ple_keyn_all, ple_query_all,
        ple_gated_all, ple_normd_all, ple_act_all;
    std::vector<float> qkvz_all, ba_all, y_all;
    // KV quantize staging must outlive the async uploads (block-scoped
    // buffers freed before attention launches corrupted device KV).
    std::vector<uint8_t> kv_kq, kv_vq;
    std::vector<float> idx_raw_all, k_all, v_all, q_all, iq_all, attn_out_all, attn_gated_all;
    std::vector<float> logits256_all, egate_all, eup_all, edown_all, sgate_all, sup_all, sdown_all;
    std::vector<int32_t> ids_all((size_t) B * kk);
    std::vector<float> wts_all((size_t) B * kk), wsc_all((size_t) B, 0.0f);
    std::vector<char> drop_all((size_t) B * kk, 0);
    std::vector<float> final_mixed_all((size_t) B * N), logits_all((size_t) B * st.vocab);

    for (int64_t l = 0; l < cfg.block_count; ++l) {
        bsw(1);
        LayerW& w = st.layers[(size_t) l];

        if (st.ple_enabled && l == st.ple_layer) {
            ple_emb.assign((size_t) B * N, 0.0f);
            for (int64_t b = 0; b < B; ++b) {
                const int64_t pos = pos0 + b;
                float* emb_b = ple_emb.data() + (size_t) b * N;
                int64_t ctxv[3];
                ctxv[0] = (int64_t) tokens[b];
                bool cut = false;
                for (int s = 1; s < 3; ++s) {
                    const int64_t t = (!cut && pos >= s) ? seq_at(pos - s) : -1;
                    cut = cut || t < 0 || t == st.ple_eos;
                    ctxv[s] = cut ? st.ple_eos : t;
                }
                for (int n = 2; n <= 3; ++n) {
                    uint64_t mixed_h = (uint64_t) ctxv[0] * st.ple_mult[0];
                    for (int j = 1; j < n; ++j) mixed_h ^= (uint64_t) ctxv[j] * st.ple_mult[j];
                    const int base = (n - 2) * 8;
                    for (int g = 0; g < 8; ++g) {
                        const int h = base + g;
                        const uint64_t rowid = mixed_h % st.ple_vocab[h] + st.ple_offset[h];
                        dequant_iq4nl_block(st.ple_table.data + (size_t) rowid * st.ple_row_bytes,
                                            emb_b + (size_t) h * st.ple_head_dim);
                        for (int64_t blk = 1; blk < st.ple_head_dim / 32; ++blk)
                            dequant_iq4nl_block(st.ple_table.data + (size_t) rowid * st.ple_row_bytes +
                                                    (size_t) blk * 18,
                                                emb_b + (size_t) h * st.ple_head_dim + (size_t) blk * 32);
                    }
                }
            }
            ple_key_raw_all.assign((size_t) B * HCD, 0.0f);
            ple_val_all.assign((size_t) B * N, 0.0f);
            mvb(w.ple_key, ple_emb.data(), ple_key_raw_all.data());
            mvb(w.ple_value, ple_emb.data(), ple_val_all.data());
            ple_keyn_all.assign((size_t) B * HCD, 0.0f);
            ple_query_all.assign((size_t) B * HCD, 0.0f);
            ple_gated_all.assign((size_t) B * HCD, 0.0f);
            ple_normd_all.assign((size_t) B * HCD, 0.0f);
            ple_act_all.assign((size_t) B * HCD, 0.0f);
            const float inv_sqrt_n = 1.0f / std::sqrt((float) N);
            // Verify against scratch PLE hist (commit replays shifts);
            // without pos_snaps the real hist advances in place as before.
            std::vector<float> ple_hist_scratch;
            float* ple_hist_use = st.ple_hist.data();
            if (pos_snaps) {
                ple_hist_scratch = st.ple_hist;
                ple_hist_use = ple_hist_scratch.data();
            }
            for (int64_t b = 0; b < B; ++b) {
                float* Rb = R.data() + (size_t) b * HCD;
                float* keyn = ple_keyn_all.data() + (size_t) b * HCD;
                float* query = ple_query_all.data() + (size_t) b * HCD;
                float* gated = ple_gated_all.data() + (size_t) b * HCD;
                float* normd = ple_normd_all.data() + (size_t) b * HCD;
                float* act = ple_act_all.data() + (size_t) b * HCD;
                const float* key_raw = ple_key_raw_all.data() + (size_t) b * HCD;
                const float* val_b = ple_val_all.data() + (size_t) b * N;
                for (int64_t c = 0; c < HC; ++c) {
                    kernels::rms_norm(key_raw + c * N, w.ple_norm_key + c * N, keyn + c * N, N, eps);
                    kernels::rms_norm(Rb + c * N, w.ple_norm_query + c * N, query + c * N, N, eps);
                }
                for (int64_t c = 0; c < HC; ++c) {
                    double dot = 0.0;
                    for (int64_t i = 0; i < N; ++i)
                        dot += (double) keyn[(size_t) c * N + i] * (double) query[(size_t) c * N + i];
                    const float s = (float) dot * inv_sqrt_n;
                    const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
                    const float sign = (float) ((s > 0.0f) - (s < 0.0f));
                    const float gate = sigmoidf(sign * mag);
                    for (int64_t i = 0; i < N; ++i) gated[(size_t) c * N + i] = val_b[i] * gate;
                }
                for (int64_t c = 0; c < HC; ++c)
                    kernels::rms_norm(gated + c * N, w.ple_norm_conv + c * N, normd + c * N, N, eps);
                for (int64_t cidx = 0; cidx < HCD; ++cidx) {
                    const float* hist_c = ple_hist_use + cidx * 9;
                    const float* wk = w.ple_conv_f.data() + cidx * 4;
                    const float sum = wk[0] * hist_c[0] + wk[1] * hist_c[3] + wk[2] * hist_c[6] +
                                      wk[3] * normd[(size_t) cidx];
                    act[(size_t) cidx] = sum / (1.0f + std::exp(-sum));
                }
                for (int64_t i = 0; i < HCD; ++i) Rb[i] = Rb[i] + (gated[i] + act[i]);
                for (int64_t cidx = 0; cidx < HCD; ++cidx) {
                    float* hist_c = ple_hist_use + cidx * 9;
                    for (int r = 0; r < 8; ++r) hist_c[r] = hist_c[r + 1];
                    hist_c[8] = normd[(size_t) cidx];
                }
            }
            if (pos_snaps) {
                pos_snaps->retain_ple_normd = ple_normd_all;
                pos_snaps->scratch_ple_hist = ple_hist_scratch;
            }
        }

        bsw(0);
        hc_read_batch(st, R.data(), w.hc_attn_norm, w.hc_attn_down_inject, w.hc_attn_up, N, HCD, LR,
                      true, B, mixed.data(), inject.data());

        bsw(2);
        if (cfg.recurrent_layers[(size_t) l]) {
            qkvz_all.assign((size_t) B * (st.ssm_channels + st.ssm_val), 0.0f);
            ba_all.assign((size_t) B * 2 * st.ssm_v, 0.0f);
            y_all.assign((size_t) B * st.ssm_val, 0.0f);
            mvb(w.attn_qkv_gate, mixed.data(), qkvz_all.data());
            mvb(w.ssm_beta_alpha, mixed.data(), ba_all.data());
            SsmRuntime& sr = st.ssm[(size_t) l];
            // Verify against scratch state when pos_snaps (commit replays
            // retained inputs into real state); plain prefill in place.
            kernels::DeltaState scratch_delta;
            std::vector<float> scratch_conv;
            if (pos_snaps) {
                scratch_delta.s = sr.delta.s;
                scratch_conv = sr.conv_hist;
                auto& rq = pos_snaps->retain_qkv[(size_t) l];
                rq.assign((size_t) B * st.ssm_channels, 0.0f);
                for (int64_t b = 0; b < B; ++b)
                    std::memcpy(rq.data() + (size_t) b * st.ssm_channels,
                                qkvz_all.data() + (size_t) b * (st.ssm_channels + st.ssm_val),
                                (size_t) st.ssm_channels * sizeof(float));
                pos_snaps->retain_beta[(size_t) l].assign((size_t) B * st.ssm_v, 0.0f);
                pos_snaps->retain_gate[(size_t) l].assign((size_t) B * st.ssm_v, 0.0f);
            }
            kernels::DeltaState& use_delta = pos_snaps ? scratch_delta : sr.delta;
            std::vector<float>& use_conv = pos_snaps ? scratch_conv : sr.conv_hist;
            // GPU-delta verify: scratch slots [128,256) seeded from the
            // (entry-synced) host state; commit finals via to_host.
            // Batched multi-row form preferred; single-row behind env.
            bool layer_gpu = false;
            bool gpu_batch = false;
            bool gpu_failed = false;
            // SSM prep feeds the batched-delta buffers, so prep-on also
            // enables the batched form for verify windows (B>=2).
            const bool prep_batch = ssm_prep_wanted() && B >= 2;
            if (gpu_ssm_wanted() && !delta_batch_off() &&
                (pos_snaps ? (delta_batch_optin() || delta_verify_wanted() || prep_batch)
                           : (B >= 16))) {
                const size_t elems =
                    (size_t) st.ssm_v * (size_t) st.ssm_state * (size_t) st.ssm_state;
                const float* seedp = sr.delta.s.empty() ? nullptr : sr.delta.s.data();
                if (sm89_gpu_ssm_seed((int) l + 128, seedp, (int64_t) elems)) {
                    gpu_batch = delta_batch_optin() || B >= 16 || prep_batch;
                    layer_gpu = gpu_batch || (pos_snaps && delta_verify_wanted());
                }
            }
            const int64_t qk = st.ssm_state * st.ssm_k;
            const float qscale = 1.0f / std::sqrt((float) st.ssm_state);
            std::vector<float> qexp_all, kexp_all, v_all2, beta_all, gall_all, gate_all;
            if (gpu_batch) {
                qexp_all.assign((size_t) B * st.ssm_v * st.ssm_state, 0.0f);
                kexp_all.assign((size_t) B * st.ssm_v * st.ssm_state, 0.0f);
                v_all2.assign((size_t) B * st.ssm_v * st.ssm_state, 0.0f);
                beta_all.assign((size_t) B * st.ssm_v, 0.0f);
                gall_all.assign((size_t) B * st.ssm_v, 0.0f);
                gate_all.assign((size_t) B * st.ssm_v, 0.0f);
            }
            // Fused GPU SSM prep (prefill + verify; verify numerics
            // already diverge from sequential via quantized KV, and
            // partial-accept replay recomputes conv on CPU from the
            // retained qkv - ulp-class difference accepted). Fills
            // qexp/kexp/v + beta/gate (+ retain copies for replay);
            // on delta_batch failure the CPU fallback below replays
            // from these buffers.
            bool prep_done = false;
            if (gpu_batch && ssm_prep_wanted() &&
                use_conv.size() == (size_t) st.ssm_channels * 3) {
                if (sm89_gpu_ssm_prep(qkvz_all.data(), B, st.ssm_channels,
                                      st.ssm_channels + st.ssm_val, w.ssm_conv,
                                      use_conv.data(), qexp_all.data(), kexp_all.data(),
                                      v_all2.data(), st.ssm_k, st.ssm_v, st.ssm_state,
                                      eps)) {
                    for (int64_t b = 0; b < B; ++b) {
                        const float* ba = ba_all.data() + (size_t) b * 2 * st.ssm_v;
                        for (int64_t h = 0; h < st.ssm_v; ++h) {
                            beta_all[(size_t) b * st.ssm_v + h] = sigmoidf(ba[h]);
                            const float gl =
                                softplusf(ba[st.ssm_v + h] + w.ssm_dt[h]) * w.ssm_a[h];
                            gate_all[(size_t) b * st.ssm_v + h] = gl;
                            gall_all[(size_t) b * st.ssm_v + h] = std::exp(gl);
                        }
                    }
                    if (pos_snaps) {
                        std::memcpy(pos_snaps->retain_beta[(size_t) l].data(), beta_all.data(),
                                    (size_t) B * st.ssm_v * sizeof(float));
                        std::memcpy(pos_snaps->retain_gate[(size_t) l].data(), gate_all.data(),
                                    (size_t) B * st.ssm_v * sizeof(float));
                    }
                    prep_done = true;
                }
            }
            if (!prep_done)
            for (int64_t b = 0; b < B; ++b) {
                float* qkv = qkvz_all.data() + (size_t) b * (st.ssm_channels + st.ssm_val);
                float* z = qkv + st.ssm_channels;
                float* ba = ba_all.data() + (size_t) b * 2 * st.ssm_v;
                kernels::causal_conv1d_step(qkv, w.ssm_conv, nullptr, use_conv.data(),
                                            st.convout.data(), st.ssm_channels, st.ssm_convk);
                silu_inplace(st.convout.data(), st.ssm_channels);
                float* q = st.convout.data();
                float* k = st.convout.data() + qk;
                float* v = st.convout.data() + 2 * qk;
                l2_norm_rows(q, st.ssm_k, st.ssm_state, eps);
                l2_norm_rows(k, st.ssm_k, st.ssm_state, eps);
                for (int64_t h = 0; h < st.ssm_v; ++h) {
                    st.beta[(size_t) h] = sigmoidf(ba[h]);
                    st.gate_log[(size_t) h] = softplusf(ba[st.ssm_v + h] + w.ssm_dt[h]) * w.ssm_a[h];
                }
                for (int64_t h = 0; h < st.ssm_v; ++h) {
                    const int64_t kh = h % st.ssm_k;
                    for (int64_t i = 0; i < st.ssm_state; ++i) {
                        st.qexp[(size_t) h * st.ssm_state + i] = q[(size_t) kh * st.ssm_state + i] * qscale;
                        st.kexp[(size_t) h * st.ssm_state + i] = k[(size_t) kh * st.ssm_state + i];
                    }
                }
                if (pos_snaps) {
                    std::memcpy(pos_snaps->retain_beta[(size_t) l].data() +
                                    (size_t) b * st.ssm_v,
                                st.beta.data(), (size_t) st.ssm_v * sizeof(float));
                    std::memcpy(pos_snaps->retain_gate[(size_t) l].data() +
                                    (size_t) b * st.ssm_v,
                                st.gate_log.data(), (size_t) st.ssm_v * sizeof(float));
                }
                if (gpu_batch) {
                    std::memcpy(qexp_all.data() + (size_t) b * st.ssm_v * st.ssm_state,
                                st.qexp.data(), (size_t) st.ssm_v * st.ssm_state * sizeof(float));
                    std::memcpy(kexp_all.data() + (size_t) b * st.ssm_v * st.ssm_state,
                                st.kexp.data(), (size_t) st.ssm_v * st.ssm_state * sizeof(float));
                    std::memcpy(v_all2.data() + (size_t) b * st.ssm_v * st.ssm_state, v,
                                (size_t) st.ssm_v * st.ssm_state * sizeof(float));
                    std::memcpy(beta_all.data() + (size_t) b * st.ssm_v, st.beta.data(),
                                (size_t) st.ssm_v * sizeof(float));
                    for (int64_t h = 0; h < st.ssm_v; ++h) {
                        gall_all[(size_t) b * st.ssm_v + h] = std::exp(st.gate_log[(size_t) h]);
                        gate_all[(size_t) b * st.ssm_v + h] = st.gate_log[(size_t) h];
                    }
                    continue;
                }
                bool used_gpu = false;
                if (layer_gpu && !gpu_failed) {
                    thread_local std::vector<float> gv;
                    gv.assign((size_t) st.ssm_v, 0.0f);
                    for (int64_t h = 0; h < st.ssm_v; ++h)
                        gv[(size_t) h] = std::exp(st.gate_log[(size_t) h]);
                    used_gpu = sm89_gpu_delta_step((int) l + 128, nullptr, st.qexp.data(),
                                                   st.kexp.data(), v, st.beta.data(), gv.data(),
                                                   st.o4096.data(), st.ssm_v, st.ssm_state,
                                                   st.ssm_state);
                    if (!used_gpu) {
                        // Resync CPU scratch from device scratch, then
                        // continue this and remaining rows on CPU.
                        gpu_failed = true;
                        if (use_delta.s.empty())
                            use_delta.s.assign((size_t) st.ssm_v * st.ssm_state * st.ssm_state,
                                               0.0f);
                        sm89_gpu_ssm_to_host((int) l + 128, use_delta.s.data(),
                                             (int64_t) use_delta.s.size());
                    }
                }
                if (!used_gpu)
                    kernels::gated_delta_step(use_delta, st.qexp.data(), st.kexp.data(), v, st.beta.data(),
                                              st.gate_log.data(), st.o4096.data(), st.ssm_v, st.ssm_state,
                                              st.ssm_state);
                float* yb = y_all.data() + (size_t) b * st.ssm_val;
                for (int64_t h = 0; h < st.ssm_v; ++h) {
                    kernels::rms_norm(st.o4096.data() + h * st.ssm_state, w.ssm_norm,
                                      yb + h * st.ssm_state, st.ssm_state, eps);
                    for (int64_t i = 0; i < st.ssm_state; ++i) {
                        const float zv = z[(size_t) h * st.ssm_state + i];
                        yb[(size_t) h * st.ssm_state + i] *= sigmoidf(zv);
                    }
                }
            }
            bsw(3);
            if (gpu_batch) {
                std::vector<float> o_all((size_t) B * st.ssm_v * st.ssm_state);
                const bool bok = sm89_gpu_delta_batch(
                    (int) l + 128, qexp_all.data(), kexp_all.data(), v_all2.data(),
                    beta_all.data(), gall_all.data(), o_all.data(), B, st.ssm_v,
                    st.ssm_state, st.ssm_state);
                if (bok) {
                    for (int64_t b = 0; b < B; ++b) {
                        float* yb = y_all.data() + (size_t) b * st.ssm_val;
                        const float* ob = o_all.data() + (size_t) b * st.ssm_v * st.ssm_state;
                        const float* zb = qkvz_all.data() +
                                          (size_t) b * (st.ssm_channels + st.ssm_val) +
                                          st.ssm_channels;
                        for (int64_t h = 0; h < st.ssm_v; ++h) {
                            kernels::rms_norm(ob + h * st.ssm_state, w.ssm_norm,
                                              yb + h * st.ssm_state, st.ssm_state, eps);
                            for (int64_t i = 0; i < st.ssm_state; ++i) {
                                const float zv = zb[(size_t) h * st.ssm_state + i];
                                yb[(size_t) h * st.ssm_state + i] *= sigmoidf(zv);
                            }
                        }
                    }
                } else {
                    gpu_failed = true;
                    for (int64_t b = 0; b < B; ++b) {
                        kernels::gated_delta_step(
                            use_delta, qexp_all.data() + (size_t) b * st.ssm_v * st.ssm_state,
                            kexp_all.data() + (size_t) b * st.ssm_v * st.ssm_state,
                            v_all2.data() + (size_t) b * st.ssm_v * st.ssm_state,
                            beta_all.data() + (size_t) b * st.ssm_v,
                            gate_all.data() + (size_t) b * st.ssm_v,
                            st.o4096.data(), st.ssm_v, st.ssm_state, st.ssm_state);
                        float* yb = y_all.data() + (size_t) b * st.ssm_val;
                        const float* zb = qkvz_all.data() +
                                          (size_t) b * (st.ssm_channels + st.ssm_val) +
                                          st.ssm_channels;
                        for (int64_t h = 0; h < st.ssm_v; ++h) {
                            kernels::rms_norm(st.o4096.data() + h * st.ssm_state, w.ssm_norm,
                                              yb + h * st.ssm_state, st.ssm_state, eps);
                            for (int64_t i = 0; i < st.ssm_state; ++i) {
                                const float zv = zb[(size_t) h * st.ssm_state + i];
                                yb[(size_t) h * st.ssm_state + i] *= sigmoidf(zv);
                            }
                        }
                    }
                }
            }
            if (!pos_snaps && gpu_batch && !gpu_failed) {
                // Prefill: device scratch holds final state; host becomes
                // authoritative again for later decode seeding.
                if (sr.delta.s.empty())
                    sr.delta.s.assign((size_t) st.ssm_v * st.ssm_state * st.ssm_state, 0.0f);
                sm89_gpu_ssm_to_host((int) l + 128, sr.delta.s.data(),
                                      (int64_t) sr.delta.s.size());
            }
            if (pos_snaps) {
                if (layer_gpu && !gpu_failed) {
                    auto& sd = pos_snaps->scratch_delta[(size_t) l];
                    sd.assign((size_t) st.ssm_v * st.ssm_state * st.ssm_state, 0.0f);
                    sm89_gpu_ssm_to_host((int) l + 128, sd.data(), (int64_t) sd.size());
                } else {
                    pos_snaps->scratch_delta[(size_t) l] = std::move(scratch_delta.s);
                }
                pos_snaps->scratch_conv[(size_t) l] = std::move(scratch_conv);
            }
            bsw(0);
            mvb(w.ssm_out, y_all.data(), block_out.data());
        } else {
            bsw(4);
            AttnRuntime& ar = st.attn[(size_t) l];
            const int64_t block = cfg.compress_ratios[(size_t) l] > 0 ? cfg.compress_ratios[(size_t) l] : 4;
            idx_raw_all.assign((size_t) B * st.idx_dim, 0.0f);
            k_all.assign((size_t) B * NKV * HD, 0.0f);
            v_all.assign((size_t) B * NKV * HD, 0.0f);
            q_all.assign((size_t) B * NH * 2 * HD, 0.0f);
            iq_all.assign((size_t) B * st.idx_heads * st.idx_dim, 0.0f);
            attn_out_all.assign((size_t) B * NH * HD, 0.0f);
            attn_gated_all.assign((size_t) B * NH * HD, 0.0f);
            mvb(w.idx_k, mixed.data(), idx_raw_all.data());
            mvb(w.attn_k, mixed.data(), k_all.data());
            mvb(w.attn_v, mixed.data(), v_all.data());
            mvb(w.attn_q, mixed.data(), q_all.data());
            mvb(w.idx_q, mixed.data(), iq_all.data());
            const float scale = 1.0f / std::sqrt((float) HD);
            std::vector<float> qnorm_all((size_t) B * NH * HD);
            // Phase A1 (parallel over positions): K norm+rope in place on
            // k_all rows, Q norm into qnorm_all + rope, idx_q norm+rope in
            // place on iq_all rows. Per-chunk packed scratch.
            kernels::parallel_for_chunks(B, (int64_t) (B * NH * HD), [&](int64_t b0, int64_t b1) {
                std::vector<float> packed;
                for (int64_t b = b0; b < b1; ++b) {
                    const int64_t pos = pos0 + b;
                    auto tr = cell_triple(st, pos);
                    float* kb = k_all.data() + (size_t) b * NKV * HD;
                    for (int64_t h = 0; h < NKV; ++h)
                        kernels::rms_norm(kb + h * HD, w.attn_k_norm, kb + h * HD, HD, eps);
                    rope_heads3(kb, NKV, HD, tr.data(), rope, packed);
                    float* qb = q_all.data() + (size_t) b * NH * 2 * HD;
                    float* qn = qnorm_all.data() + (size_t) b * NH * HD;
                    for (int64_t h = 0; h < NH; ++h)
                        kernels::rms_norm(qb + h * 2 * HD, w.attn_q_norm, qn + h * HD, HD, eps);
                    rope_heads3(qn, NH, HD, tr.data(), rope, packed);
                    float* iq = iq_all.data() + (size_t) b * st.idx_heads * st.idx_dim;
                    for (int64_t h = 0; h < st.idx_heads; ++h)
                        kernels::rms_norm(iq + h * st.idx_dim, w.idx_q_norm, iq + h * st.idx_dim,
                                          st.idx_dim, eps);
                    rope_heads3(iq, st.idx_heads, st.idx_dim, tr.data(), rope, packed);
                }
            });
            // Phase A2 (sequential): indexer appends + KV appends in order.
            for (int64_t b = 0; b < B; ++b) {
                const int64_t pos = pos0 + b;
                const float* idx_raw = idx_raw_all.data() + (size_t) b * st.idx_dim;
                const int64_t slot = pos % block;
                if (pos == 0 && !ar.dead_set) {
                    kernels::rms_norm(idx_raw, w.idx_k_norm, ar.dead, st.idx_dim, eps);
                    ar.dead_set = true;
                }
                if (slot < block - 1) {
                    std::memcpy(ar.tail[(size_t) slot], idx_raw, (size_t) st.idx_dim * sizeof(float));
                } else {
                    if (st.idx_dim > 256) throw std::runtime_error("model: idx_dim > 256 unsupported");
                    float meanv[256];
                    for (int64_t i = 0; i < st.idx_dim; ++i) meanv[i] = idx_raw[i];
                    for (int64_t s2 = 0; s2 < block - 1; ++s2)
                        for (int64_t i = 0; i < st.idx_dim; ++i) meanv[i] += ar.tail[(size_t) s2][(size_t) i];
                    const float inv_b = 1.0f / (float) block;
                    for (int64_t i = 0; i < st.idx_dim; ++i) meanv[i] *= inv_b;
                    float pooled_new[256];
                    kernels::rms_norm(meanv, w.idx_k_norm, pooled_new, st.idx_dim, eps);
                    { auto tr = cell_triple(st, pos - (block - 1)); rope_heads3(pooled_new, 1, st.idx_dim, tr.data(), rope, st.packed_one); }
                    ar.pooled.insert(ar.pooled.end(), pooled_new, pooled_new + st.idx_dim);
                }
                const float* kb = k_all.data() + (size_t) b * NKV * HD;
                const float* vb = v_all.data() + (size_t) b * NKV * HD;
                ar.kcache.insert(ar.kcache.end(), kb, kb + (size_t) NKV * HD);
                ar.vcache.insert(ar.vcache.end(), vb, vb + (size_t) NKV * HD);
                if (pos_snaps) {
                    auto& ap = pos_snaps->attn_pos[(size_t) b][(size_t) l];
                    ap.klen = ar.kcache.size();
                    ap.vlen = ar.vcache.size();
                    ap.plen = ar.pooled.size();
                    std::memcpy(ap.tail, ar.tail, sizeof(ap.tail));
                    std::memcpy(ap.dead, ar.dead, sizeof(ap.dead));
                    ap.dead_set = ar.dead_set;
                }
            }
            // Upload this chunk's KV cells to the GPU cache (Q8_0 blocks) for
            // GPU attention below. Quantization is per (cell, kvhead, 32-block).
            bool kv_ok = false;
            {
                static const bool gpu_attn_on = [] {
                    const char* e = std::getenv("SM89_GPU_ATTN");
                    return !(e && e[0] == '0');
                }();
                if (gpu_attn_on) {
                    const int64_t nblk = NKV * (HD / 32);
                    const bool kv_q4 = gpu_kv_q4_host();
                    const int64_t BKB = kv_q4 ? 18 : 34;
                    // Upload every cell not yet resident: sequential
                    // prefill/decode never populates the GPU KV cache,
                    // so the chunk alone is not enough.
                    const int64_t cells_total = pos0 + B;
                    const int64_t from = std::min(ar.kv_upto, pos0);
                    const int64_t n_up = cells_total - from;
                    kv_kq.assign((size_t) n_up * nblk * BKB, 0);
                    kv_vq.assign((size_t) n_up * nblk * BKB, 0);
                    std::vector<uint8_t>& kq = kv_kq;
                    std::vector<uint8_t>& vq = kv_vq;
                    auto quantize_rows = [&](const float* src, std::vector<uint8_t>& dst) {
                        kernels::parallel_for_chunks(n_up * nblk, (int64_t) n_up * nblk * 32,
                                                     [&](int64_t i0, int64_t i1) {
                            for (int64_t idx = i0; idx < i1; ++idx) {
                                const int64_t b = idx / nblk;
                                const float* row =
                                    src + (size_t) idx * 32;  // (b,kvh,blk) lays out [b][kvh][blk] like src rows
                                float amax = 0.0f;
                                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(row[i]));
                                uint8_t* blk = dst.data() + (size_t) idx * BKB;
                                const float scale = kv_q4 ? amax / 7.0f : amax / 127.0f;
                                const uint16_t sbits = f32_to_f16(scale);
                                std::memcpy(blk, &sbits, 2);
                                if (kv_q4) {
                                    if (scale > 0.0f) {
                                        const float inv = 1.0f / scale;
                                        for (int j = 0; j < 16; ++j) {
                                            int lo = (int) std::lrint(row[2 * j] * inv) + 8;
                                            int hi = (int) std::lrint(row[2 * j + 1] * inv) + 8;
                                            lo = std::max(0, std::min(15, lo));
                                            hi = std::max(0, std::min(15, hi));
                                            blk[2 + j] = (uint8_t) (lo | (hi << 4));
                                        }
                                    } else {
                                        std::memset(blk + 2, 0x88, 16);
                                    }
                                } else if (scale > 0.0f) {
                                    const float inv = 1.0f / scale;
                                    for (int i = 0; i < 32; ++i) {
                                        int v = (int) std::lrint(row[i] * inv);
                                        blk[2 + i] = (uint8_t) (int8_t) std::max(-127, std::min(127, v));
                                    }
                                } else {
                                    std::memset(blk + 2, 0, 32);
                                }
                                (void) b;
                            }
                        });
                    };
                    quantize_rows(ar.kcache.data() + (size_t) from * NKV * HD, kq);
                    quantize_rows(ar.vcache.data() + (size_t) from * NKV * HD, vq);
                    kv_ok = sm89_gpu_kv_upload((int) l, from, kq.data(), vq.data(), n_up, NKV, HD);
                    if (kv_ok) ar.kv_upto = cells_total;
                }
            }
            // Phase B1 (parallel over queries): indexer selection only.
            std::vector<std::vector<int>> sel_all((size_t) B);
            kernels::parallel_for_chunks(B, (int64_t) (B * NH * HD), [&](int64_t b0, int64_t b1) {
                std::vector<float> block_scores;
                for (int64_t b = b0; b < b1; ++b) {
                    const int64_t pos = pos0 + b;
                    const float* iq = iq_all.data() + (size_t) b * st.idx_heads * st.idx_dim;
                    const int64_t n_kv = pos + 1;
                    const int64_t n_bid = n_kv / block;
                    block_scores.assign((size_t) n_bid + 1, 0.0f);
                    auto block_score = [&](const float* key) {
                        float s = 0.0f;
                        for (int64_t h = 0; h < st.idx_heads; ++h) {
                            float d = 0.0f;
                            const float* qh = iq + h * st.idx_dim;
                            for (int64_t i = 0; i < st.idx_dim; ++i) d += key[i] * qh[i];
                            if (d > 0.0f) s += d;
                        }
                        return s;
                    };
                    for (int64_t bb2 = 0; bb2 < n_bid; ++bb2)
                        block_scores[(size_t) bb2] = block_score(ar.pooled.data() + (size_t) bb2 * st.idx_dim);
                    if (n_kv % block != 0) block_scores[(size_t) n_bid] = block_score(ar.dead) + 1e9f;
                    const int64_t width = std::min(n_kv, st.idx_topk + block - 1);
                    std::vector<int>& sel = sel_all[(size_t) b];
                    if (n_kv <= width) {
                        sel.resize((size_t) n_kv);
                        for (int64_t i = 0; i < n_kv; ++i) sel[(size_t) i] = (int) i;
                    } else {
                        std::vector<int> ids((size_t) n_kv);
                        for (int64_t i = 0; i < n_kv; ++i) ids[(size_t) i] = (int) i;
                        auto cell_score = [&](int cell) { return block_scores[(size_t) std::min<int64_t>(cell / block, n_bid)]; };
                        std::nth_element(ids.begin(), ids.begin() + width, ids.end(), [&](int a2, int b2) {
                            const float sa = cell_score(a2), sb = cell_score(b2);
                            if (sa != sb) return sa > sb;
                            return a2 < b2;
                        });
                        ids.resize((size_t) width);
                        std::sort(ids.begin(), ids.end());
                        sel = std::move(ids);
                    }
                }
            });
            // Phase B2: GPU attention if KV resident, else CPU compute.
            bool gpu_attn_done = false;
            if (kv_ok) {
                int64_t width_max = 0;
                for (auto& s : sel_all) width_max = std::max(width_max, (int64_t) s.size());
                std::vector<int32_t> sel_flat((size_t) B * width_max, 0), counts((size_t) B);
                for (int64_t b = 0; b < B; ++b) {
                    counts[(size_t) b] = (int32_t) sel_all[(size_t) b].size();
                    for (size_t i = 0; i < sel_all[(size_t) b].size(); ++i)
                        sel_flat[(size_t) b * width_max + i] = sel_all[(size_t) b][i];
                }
                gpu_attn_done = sm89_gpu_attention((int) l, qnorm_all.data(), B, NH, NKV, HD,
                                                   sel_flat.data(), counts.data(), width_max,
                                                   attn_out_all.data());
            }
            if (gpu_attn_done) {
                kernels::parallel_for_chunks(B * NH, (int64_t) B * NH * HD,
                                             [&](int64_t r0, int64_t r1) {
                    for (int64_t rr = r0; rr < r1; ++rr) {
                        const int64_t b = rr / NH, h = rr - b * NH;
                        float* oh = attn_out_all.data() + ((size_t) b * NH + h) * HD;
                        const float* gate_h =
                            q_all.data() + (size_t) b * NH * 2 * HD + h * 2 * HD + HD;
                        for (int64_t i = 0; i < HD; ++i) oh[i] *= sigmoidf(gate_h[i]);
                    }
                });
            } else {
                kernels::parallel_for_chunks(B, (int64_t) (B * NH * HD), [&](int64_t b0, int64_t b1) {
                    std::vector<float> scores;
                    for (int64_t b = b0; b < b1; ++b) {
                        const std::vector<int>& sel = sel_all[(size_t) b];
                        scores.assign(sel.size(), 0.0f);
                        float* oh_all = attn_out_all.data() + (size_t) b * NH * HD;
                        const float* qn = qnorm_all.data() + (size_t) b * NH * HD;
                        const float* qfull_b = q_all.data() + (size_t) b * NH * 2 * HD;
                        for (int64_t h = 0; h < NH; ++h) {
                            const int64_t kvh = h / (NH / NKV);
                            const float* qh = qn + h * HD;
                            for (size_t j = 0; j < sel.size(); ++j) {
                                const float* kk = ar.kcache.data() + ((size_t) sel[j] * NKV + kvh) * HD;
                                float d = 0.0f;
                                for (int64_t i = 0; i < HD; ++i) d += qh[i] * kk[i];
                                scores[j] = d * scale;
                            }
                            kernels::softmax(scores.data(), (int64_t) sel.size());
                            float* oh = oh_all + h * HD;
                            std::memset(oh, 0, (size_t) HD * sizeof(float));
                            for (size_t j = 0; j < sel.size(); ++j) {
                                const float wgt = scores[j];
                                if (wgt == 0.0f) continue;
                                const float* vv = ar.vcache.data() + ((size_t) sel[j] * NKV + kvh) * HD;
                                for (int64_t i = 0; i < HD; ++i) oh[i] += wgt * vv[i];
                            }
                            const float* gate_h = qfull_b + h * 2 * HD + HD;
                            for (int64_t i = 0; i < HD; ++i) oh[i] *= sigmoidf(gate_h[i]);
                        }
                    }
                });
            }
            mvb(w.attn_output, attn_out_all.data(), block_out.data());
        }

        bsw(0);
        kernels::parallel_for_chunks(B, (int64_t) (B * N), [&](int64_t b0, int64_t b1) {
            for (int64_t b = b0; b < b1; ++b)
                hc_combine(R.data() + (size_t) b * HCD, block_out.data() + (size_t) b * N,
                           inject.data() + (size_t) b * HC, N, HC);
        });

        bsw(5);
        hc_read_batch(st, R.data(), w.hc_ffn_norm, w.hc_ffn_down_inject, w.hc_ffn_up, N, HCD, LR,
                      true, B, mixed.data(), inject.data());

        {
            std::memset(block_out.data(), 0, (size_t) B * N * sizeof(float));
            logits256_all.assign((size_t) B * cfg.expert_count, 0.0f);
            mvb(w.ffn_gate_inp, mixed.data(), logits256_all.data());
            const int64_t rows_per = w.ffn_gate_exps.rows();
            const int64_t ffn = cfg.expert_ffn;
            kernels::parallel_for_chunks(B, B * cfg.expert_count, [&](int64_t rb0, int64_t rb1) {
                std::vector<float> probs((size_t) cfg.expert_count);
                std::vector<char> taken((size_t) cfg.expert_count);
                for (int64_t b = rb0; b < rb1; ++b) {
                const int64_t pos = pos0 + b;
                float* lg = logits256_all.data() + (size_t) b * cfg.expert_count;
                float mx = lg[0];
                for (int64_t e = 1; e < cfg.expert_count; ++e) mx = std::max(mx, lg[(size_t) e]);
                double sum = 0.0;
                for (int64_t e = 0; e < cfg.expert_count; ++e) {
                    const double p = std::exp((double) lg[(size_t) e] - (double) mx);
                    probs[(size_t) e] = (float) p;
                    sum += p;
                }
                for (int64_t e = 0; e < cfg.expert_count; ++e)
                    probs[(size_t) e] = (float) ((double) probs[(size_t) e] / sum);
                std::fill(taken.begin(), taken.end(), 0);
                int32_t* ids_b = ids_all.data() + (size_t) b * kk;
                float* wts_b = wts_all.data() + (size_t) b * kk;
                for (int64_t i = 0; i < kk; ++i) {
                    float bv = -INFINITY;
                    int bi = (int) cfg.expert_count;
                    for (int64_t e = 0; e < cfg.expert_count; ++e) {
                        if (taken[(size_t) e]) continue;
                        const float pe = probs[(size_t) e];
                        if (pe > bv) { bv = pe; bi = (int) e; }
                    }
                    ids_b[i] = bi;
                    wts_b[i] = bv;
                    taken[(size_t) bi] = 1;
                }
                double wsum = 0.0;
                for (int64_t i = 0; i < kk; ++i) wsum += (double) wts_b[i];
                const double wsc = std::max(wsum, 6.103515625e-05);
                wsc_all[(size_t) b] = (float) wsc;
                char* drop_b = drop_all.data() + (size_t) b * kk;
                if (cfg.route_tail_skip > 0 && pos >= st.route_from_pos) {
                    for (int64_t i = 0; i < kk; ++i) {
                        int64_t rank = 0;
                        for (int64_t j = 0; j < kk; ++j)
                            if (wts_b[j] > wts_b[i] || (wts_b[j] == wts_b[i] && j < i)) ++rank;
                        const bool held = !cfg.route_held.empty() &&
                                          cfg.route_held[(size_t) l * (size_t) cfg.expert_count +
                                                         (size_t) ids_b[i]] != 0;
                        drop_b[i] = !held && rank >= cfg.route_tail_skip;
                    }
                }
                if (FILE* dfp = routing_dump_fp()) {
                    std::fprintf(dfp, "R pos=%lld layer=%lld ids=", (long long) pos, (long long) l);
                    for (int64_t i = 0; i < kk; ++i)
                        std::fprintf(dfp, "%s%d", i ? "," : "", drop_b[i] ? -1 : (int) ids_b[i]);
                    std::fprintf(dfp, " wts=");
                    for (int64_t i = 0; i < kk; ++i)
                        std::fprintf(dfp, "%s%.9g", i ? "," : "",
                                     drop_b[i] ? 0.0f : (float) ((double) wts_b[i] / wsc));
                    std::fprintf(dfp, "\n");
                }
                }
            });
            if (adapt_pin_wanted() && !st.pin_counts.empty()) {
                float* pc = st.pin_counts.data() + (size_t) l * (size_t) cfg.expert_count;
                for (int64_t b = 0; b < B; ++b) {
                    const int32_t* ids_b = ids_all.data() + (size_t) b * (size_t) kk;
                    for (int64_t i = 0; i < kk; ++i) pc[ids_b[i]]++;
                }
            }
            const uint64_t gstride = (uint64_t) rows_per * (uint64_t) row_bytes(w.ffn_gate_exps.type, N);
            const uint64_t ustride = (uint64_t) rows_per * (uint64_t) row_bytes(w.ffn_up_exps.type, N);
            const uint64_t dstride =
                (uint64_t) w.ffn_down_exps.rows() * (uint64_t) row_bytes(w.ffn_down_exps.type, ffn);
            egate_all.assign((size_t) B * kk * ffn, 0.0f);
            eup_all.assign((size_t) B * kk * ffn, 0.0f);
            edown_all.assign((size_t) B * kk * N, 0.0f);
            bsw(6);
            bool grouped = kernels::experts_mmq(
                w.ffn_gate_exps.type, w.ffn_gate_exps.data, gstride,
                w.ffn_up_exps.type, w.ffn_up_exps.data, ustride,
                w.ffn_down_exps.type, w.ffn_down_exps.data, dstride, ids_all.data(),
                B * kk, kk, ffn, N, mixed.data(), edown_all.data());
            if (!grouped)
                grouped = kernels::experts_chain_batch(
                w.ffn_gate_exps.type, w.ffn_gate_exps.data, gstride,
                w.ffn_up_exps.type, w.ffn_up_exps.data, ustride,
                w.ffn_down_exps.type, w.ffn_down_exps.data, dstride, ids_all.data(),
                B * kk, kk, ffn, N, mixed.data(), edown_all.data());
            if (!grouped) {
                grouped =
                    kernels::experts_matvec_flat(w.ffn_gate_exps.type, w.ffn_gate_exps.data, gstride,
                                                 ids_all.data(), B * kk, kk, ffn, N, mixed.data(), N,
                                                 egate_all.data()) &&
                    kernels::experts_matvec_flat(w.ffn_up_exps.type, w.ffn_up_exps.data, ustride,
                                                 ids_all.data(), B * kk, kk, ffn, N, mixed.data(), N,
                                                 eup_all.data());
                if (grouped) {
                    kernels::silu_mul(egate_all.data(), eup_all.data(), B * kk * ffn);
                    grouped = kernels::experts_matvec_flat(
                        w.ffn_down_exps.type, w.ffn_down_exps.data, dstride, ids_all.data(), B * kk, 1,
                        N, ffn, egate_all.data(), ffn, edown_all.data());
                }
            }
            if (grouped) {
                for (int64_t idx = 0; idx < B * kk; ++idx) {
                    const int64_t b = idx / kk;
                    if (drop_all[(size_t) idx]) continue;
                    const float wgt = (float) ((double) wts_all[(size_t) idx] / (double) wsc_all[(size_t) b]);
                    float* out = block_out.data() + (size_t) b * N;
                    const float* ed = edown_all.data() + (size_t) idx * N;
                    for (int64_t j = 0; j < N; ++j) out[j] += wgt * ed[j];
                }
            } else {
                for (int64_t b = 0; b < B; ++b) {
                    float* out = block_out.data() + (size_t) b * N;
                    const float* mixed_b = mixed.data() + (size_t) b * N;
                    for (int64_t i = 0; i < kk; ++i) {
                        if (drop_all[(size_t) b * kk + i]) continue;
                        const int e = ids_all[(size_t) b * kk + i];
                        const float wgt =
                            (float) ((double) wts_all[(size_t) b * kk + i] / (double) wsc_all[(size_t) b]);
                        const uint8_t* gbase = w.ffn_gate_exps.data + (size_t) e * (size_t) rows_per *
                                                                               (size_t) row_bytes(w.ffn_gate_exps.type, N);
                        const uint8_t* ubase = w.ffn_up_exps.data + (size_t) e * (size_t) rows_per *
                                                                          (size_t) row_bytes(w.ffn_up_exps.type, N);
                        const uint8_t* dbase = w.ffn_down_exps.data + (size_t) e * (size_t) w.ffn_down_exps.rows() *
                                                                             (size_t) row_bytes(w.ffn_down_exps.type, ffn);
                        mv_rows(gbase, w.ffn_gate_exps.type, N, 0, ffn, mixed_b, st.egate.data());
                        mv_rows(ubase, w.ffn_up_exps.type, N, 0, ffn, mixed_b, st.eup.data());
                        kernels::silu_mul(st.egate.data(), st.eup.data(), ffn);
                        mv_rows(dbase, w.ffn_down_exps.type, ffn, 0, N, st.egate.data(), st.edown.data());
                        for (int64_t j = 0; j < N; ++j) out[j] += wgt * st.edown[(size_t) j];
                    }
                }
            }
            bsw(7);
            sgate_all.assign((size_t) B * cfg.shared_expert_ffn, 0.0f);
            sup_all.assign((size_t) B * cfg.shared_expert_ffn, 0.0f);
            sdown_all.assign((size_t) B * N, 0.0f);
            mvb(w.ffn_gate_shexp, mixed.data(), sgate_all.data());
            mvb(w.ffn_up_shexp, mixed.data(), sup_all.data());
            kernels::silu_mul(sgate_all.data(), sup_all.data(), B * cfg.shared_expert_ffn);
            mvb(w.ffn_down_shexp, sgate_all.data(), sdown_all.data());
            for (int64_t b = 0; b < B; ++b) {
                const float* mixed_b = mixed.data() + (size_t) b * N;
                double sg = 0.0;
                for (int64_t j = 0; j < N; ++j) sg += (double) w.ffn_gate_inp_shexp[j] * (double) mixed_b[j];
                const float sgw = sigmoidf((float) sg);
                float* out = block_out.data() + (size_t) b * N;
                const float* sd = sdown_all.data() + (size_t) b * N;
                for (int64_t j = 0; j < N; ++j) out[j] += sgw * sd[j];
            }
        }

        bsw(0);
        kernels::parallel_for_chunks(B, (int64_t) (B * N), [&](int64_t b0, int64_t b1) {
            for (int64_t b = b0; b < b1; ++b)
                hc_combine(R.data() + (size_t) b * HCD, block_out.data() + (size_t) b * N,
                           inject.data() + (size_t) b * HC, N, HC);
        });
    }

    if (R_all_out) *R_all_out = R;  // final residual per position (MTP anchor)
    hc_read_batch(st, R.data(), st.out_hc_norm, st.out_hc_down, st.out_hc_up, N, HCD, LR, false, B,
                  final_mixed_all.data(), nullptr);
    mvb(st.output, final_mixed_all.data(), logits_all.data());
    std::vector<uint32_t> preds((size_t) B);
    for (int64_t b = 0; b < B; ++b) {
        const float* lg = logits_all.data() + (size_t) b * st.vocab;
        uint32_t best = 0;
        float bv = lg[0];
        for (uint32_t i = 1; i < st.vocab; ++i)
            if (lg[i] > bv) { bv = lg[i]; best = i; }
        preds[(size_t) b] = best;
        if (logits_dump_on() || routing_dump_fp()) {
            uint32_t top_ids[5] = {};
            float top_vals[5] = {};
            int n_top = 0;
            for (uint32_t i = 0; i < st.vocab; ++i) {
                float v = lg[i];
                int at = n_top;
                for (int k = 0; k < n_top; ++k)
                    if (v > top_vals[k]) { at = k; break; }
                if (at < 5) {
                    for (int k = std::min(n_top, 4); k > at; --k) { top_ids[k] = top_ids[k - 1]; top_vals[k] = top_vals[k - 1]; }
                    top_ids[at] = i;
                    top_vals[at] = v;
                    if (n_top < 5) ++n_top;
                }
            }
            FILE* out = routing_dump_fp() ? routing_dump_fp() : stderr;
            std::fprintf(out, "L pos=%lld top=", (long long) (pos0 + b));
            for (int k = 0; k < n_top; ++k) std::fprintf(out, "%s%u:%.9g", k ? "," : "", top_ids[k], (double) top_vals[k]);
            std::fprintf(out, "\n");
        }
    }
    if (!pos_snaps) {
        for (int64_t b = 0; b < B; ++b) st.seq.push_back(tokens[b]);
        st.pos = pos0 + B;
    }
    // pos_snaps: commit_replay appends kept tokens + advances pos.
    if (pos_snaps) {
        // Adaptive tiers advance from batched rows too: step_token-only
        // triggering stalls promotion during long MTP stretches.
        st.pin_tokens += B;
        maybe_adapt_pin(st, cfg);
    }
    bsw(0);
    if (batch_timing && (++bcalls % 16) == 0) {
        std::fprintf(stderr,
                     "sm89-batch-timing calls=%lld other=%.1f ple=%.1f ssmprep=%.1f delta=%.1f attn=%.1f ffn_hc_router=%.1f ffn_experts=%.1f ffn_shared=%.1f ms\n",
                     (long long) bcalls, bacc[0], bacc[1], bacc[2], bacc[3], bacc[4], bacc[5],
                     bacc[6], bacc[7]);
        for (double& v : bacc) v = 0.0;
    }
    return preds;
}

// ---- MTP/NextN draft head (Basalt mtp/forward.cpp semantics) ----
// One full-attention sub-block. Cell i pairs trunk residual R_i with the
// embedding of tok_{i+1}, runs at RoPE position i, predicts tok_{i+2}.
// Draft steps chain on the MTP block's own residual. Own KV cache indexed
// by cell (overwrite semantics, no rollback). Dense attention (Basalt).
void mtp_embed(ModelImpl& st, uint32_t tok, float* emb_out, int64_t N) {
    const uint8_t* row = st.token_embd.data + (size_t) tok * (size_t) row_bytes(st.token_embd.type, N);
    if (type_supported_by_kernels(st.token_embd.type))
        dequantize_row(row, st.token_embd.type, N, emb_out);
    else
        dequant_row_local(st.token_embd.type, row, N, emb_out);
}

// Steps 1-5: hidden+embed -> eh_proj -> attn HC read -> K/V append at cell.
// Optionally returns mixed[N] and the MTP residual R_mtp[HCD] for full step.
void mtp_kv_append(ModelImpl& st, const ModelConfig& cfg, const float* R_in, uint32_t emb_tok,
                   int64_t cell, float* mixed_out = nullptr, float* Rmtp_out = nullptr) {
    const int64_t N = cfg.hidden, HC = cfg.hc_count, HCD = HC * N, LR = cfg.hc_low_rank;
    const int64_t HD = cfg.head_dim, NKV = cfg.head_count_kv;
    const float eps = (float) st.eps;
    const MtpW& mtp = st.mtp;
    const LayerW& w = mtp.blk;
    kernels::RopeSpec rope;
    rope.dim = cfg.rope_dim;
    for (int i = 0; i < 4; ++i) rope.sections[i] = cfg.rope_sections[i];
    rope.freq_base = cfg.rope_freq_base;

    std::vector<float> emb((size_t) N), en((size_t) N), concat_all((size_t) HC * 2 * N),
        hn_all((size_t) HCD);
    std::vector<float> Rmtp((size_t) HCD), mixed((size_t) N), inject((size_t) HC);
    mtp_embed(st, emb_tok, emb.data(), N);
    kernels::rms_norm(emb.data(), mtp.enorm, en.data(), N, eps);
    // Hidden branch: ONE rms_norm over the full HC residual (Basalt
    // record_hidden: cols=HC*N), then per-stream fc_hidden via eh_proj.
    // Streams batched into one matvec_batch (rows = HC streams).
    kernels::rms_norm(R_in, mtp.hnorm, hn_all.data(), HCD, eps);
    for (int64_t s = 0; s < HC; ++s) {
        float* concat = concat_all.data() + (size_t) s * 2 * N;
        std::memcpy(concat, en.data(), (size_t) N * sizeof(float));
        std::memcpy(concat + N, hn_all.data() + (size_t) s * N, (size_t) N * sizeof(float));
    }
    kernels::matvec_batch(mtp.eh_proj.data, mtp.eh_proj.type, mtp.eh_proj.rows(),
                          mtp.eh_proj.cols(), concat_all.data(), HC, Rmtp.data());
    hc_read(st, Rmtp.data(), w.hc_attn_norm, w.hc_attn_down_inject, w.hc_attn_up, N, HCD, LR, true,
            mixed.data(), inject.data());
    // K/V append at cell (indexed overwrite)
    std::vector<float> kcur((size_t) NKV * HD), vcur((size_t) NKV * HD);
    mv(w.attn_k, mixed.data(), kcur.data());
    mv(w.attn_v, mixed.data(), vcur.data());
    for (int64_t h = 0; h < NKV; ++h)
        kernels::rms_norm(kcur.data() + h * HD, w.attn_k_norm, kcur.data() + h * HD, HD, eps);
    { auto tr = cell_triple(st, cell); rope_heads3(kcur.data(), NKV, HD, tr.data(), rope, st.packed_k); }
    AttnRuntime& ar = st.mtp_attn;
    const size_t need = (size_t) (cell + 1) * NKV * HD;
    if (ar.kcache.size() < need) ar.kcache.resize(need, 0.0f);
    if (ar.vcache.size() < need) ar.vcache.resize(need, 0.0f);
    std::memcpy(ar.kcache.data() + (size_t) cell * NKV * HD, kcur.data(),
                (size_t) NKV * HD * sizeof(float));
    std::memcpy(ar.vcache.data() + (size_t) cell * NKV * HD, vcur.data(),
                (size_t) NKV * HD * sizeof(float));
    if (mixed_out) std::memcpy(mixed_out, mixed.data(), (size_t) N * sizeof(float));
    if (Rmtp_out) std::memcpy(Rmtp_out, Rmtp.data(), (size_t) HCD * sizeof(float));
    // stashing inject for the full step is handled by mtp_step recomputing
    // the attn HC read output: we return mixed and let mtp_step redo the
    // read only when needed — instead, pack inject into Rmtp_out tail is
    // fragile. mtp_step calls eh+hc_read itself via kv_append outputs:
    // inject is recovered there by re-running hc_read on Rmtp (cheap,
    // deterministic) — see mtp_step.
    (void) inject;
}

// Full draft step: steps 1-13. Returns argmax draft token; *prob_out gets
// its softmax probability; R_out receives the MTP residual for chaining.
uint32_t mtp_step(ModelImpl& st, const ModelConfig& cfg, const float* R_in, uint32_t emb_tok,
                  int64_t cell, float* R_out, float* prob_out) {
    const int64_t N = cfg.hidden, HC = cfg.hc_count, HCD = HC * N, LR = cfg.hc_low_rank;
    const int64_t HD = cfg.head_dim, NH = cfg.head_count, NKV = cfg.head_count_kv;
    const float eps = (float) st.eps;
    const MtpW& mtp = st.mtp;
    const LayerW& w = mtp.blk;
    kernels::RopeSpec rope;
    rope.dim = cfg.rope_dim;
    for (int i = 0; i < 4; ++i) rope.sections[i] = cfg.rope_sections[i];
    rope.freq_base = cfg.rope_freq_base;

    std::vector<float> mixed((size_t) N), Rmtp((size_t) HCD), inject((size_t) HC);
    mtp_kv_append(st, cfg, R_in, emb_tok, cell, mixed.data(), Rmtp.data());
    // Recompute attn inject (kv_append's hc_read also produced it; redoing
    // the read is deterministic and cheap relative to the block).
    {
        std::vector<float> mixed2((size_t) N);
        hc_read(st, Rmtp.data(), w.hc_attn_norm, w.hc_attn_down_inject, w.hc_attn_up, N, HCD, LR,
                true, mixed2.data(), inject.data());
    }
    // Q + gate
    std::vector<float> qfull((size_t) NH * 2 * HD), q((size_t) NH * HD);
    mv(w.attn_q, mixed.data(), qfull.data());
    for (int64_t h = 0; h < NH; ++h)
        kernels::rms_norm(qfull.data() + h * 2 * HD, w.attn_q_norm, q.data() + h * HD, HD, eps);
    { auto tr = cell_triple(st, cell); rope_heads3(q.data(), NH, HD, tr.data(), rope, st.packed_q); }
    // Dense attention over cells 0..cell
    AttnRuntime& ar = st.mtp_attn;
    const float scale = 1.0f / std::sqrt((float) HD);
    std::vector<float> attn_out((size_t) NH * HD, 0.0f), scores;
    for (int64_t h = 0; h < NH; ++h) {
        const int64_t kvh = h / (NH / NKV);
        const float* qh = q.data() + h * HD;
        scores.assign((size_t) (cell + 1), 0.0f);
        for (int64_t c = 0; c <= cell; ++c) {
            const float* kk = ar.kcache.data() + ((size_t) c * NKV + kvh) * HD;
            float d = 0.0f;
            for (int64_t i = 0; i < HD; ++i) d += qh[i] * kk[i];
            scores[(size_t) c] = d * scale;
        }
        kernels::softmax(scores.data(), cell + 1);
        float* oh = attn_out.data() + h * HD;
        for (int64_t c = 0; c <= cell; ++c) {
            const float wgt = scores[(size_t) c];
            if (wgt == 0.0f) continue;
            const float* vv = ar.vcache.data() + ((size_t) c * NKV + kvh) * HD;
            for (int64_t i = 0; i < HD; ++i) oh[i] += wgt * vv[i];
        }
        const float* gate_h = qfull.data() + h * 2 * HD + HD;
        for (int64_t i = 0; i < HD; ++i) oh[i] *= sigmoidf(gate_h[i]);
    }
    std::vector<float> block_out((size_t) N);
    mv(w.attn_output, attn_out.data(), block_out.data());
    hc_combine(Rmtp.data(), block_out.data(), inject.data(), N, HC);
    // FFN
    std::vector<float> mixed2((size_t) N), inject2((size_t) HC);
    hc_read(st, Rmtp.data(), w.hc_ffn_norm, w.hc_ffn_down_inject, w.hc_ffn_up, N, HCD, LR, true,
            mixed2.data(), inject2.data());
    std::fill(block_out.begin(), block_out.end(), 0.0f);
    mv(w.ffn_gate_inp, mixed2.data(), st.logits256.data());
    {
        float mx = st.logits256[0];
        for (int64_t e = 1; e < cfg.expert_count; ++e) mx = std::max(mx, st.logits256[(size_t) e]);
        double sum = 0.0;
        for (int64_t e = 0; e < cfg.expert_count; ++e) {
            const double p = std::exp((double) st.logits256[(size_t) e] - (double) mx);
            st.probs256[(size_t) e] = (float) p;
            sum += p;
        }
        for (int64_t e = 0; e < cfg.expert_count; ++e)
            st.probs256[(size_t) e] = (float) ((double) st.probs256[(size_t) e] / sum);
    }
    const int64_t kk = cfg.expert_used;
    int ids[64];
    float wts[64];
    {
        std::vector<char> taken((size_t) cfg.expert_count, 0);
        for (int64_t i = 0; i < kk; ++i) {
            float bv = -INFINITY;
            int bi = (int) cfg.expert_count;
            for (int64_t e = 0; e < cfg.expert_count; ++e) {
                if (taken[(size_t) e]) continue;
                const float pe = st.probs256[(size_t) e];
                if (pe > bv) { bv = pe; bi = (int) e; }
            }
            ids[i] = bi;
            wts[i] = bv;
            taken[(size_t) bi] = 1;
        }
    }
    double wsum = 0.0;
    for (int64_t i = 0; i < kk; ++i) wsum += (double) wts[i];
    const double wsc = std::max(wsum, 6.103515625e-05);
    const int64_t rows_per = w.ffn_gate_exps.rows();
    const int64_t ffn = cfg.expert_ffn;
    bool grouped_ok = false;
    {
        int32_t ids32[64];
        for (int64_t i = 0; i < kk; ++i) ids32[i] = ids[i];
        const uint64_t gstride = (uint64_t) rows_per * (uint64_t) row_bytes(w.ffn_gate_exps.type, N);
        const uint64_t ustride = (uint64_t) rows_per * (uint64_t) row_bytes(w.ffn_up_exps.type, N);
        const uint64_t dstride =
            (uint64_t) w.ffn_down_exps.rows() * (uint64_t) row_bytes(w.ffn_down_exps.type, ffn);
        grouped_ok = kernels::experts_chain(w.ffn_gate_exps.type, w.ffn_gate_exps.data, gstride,
                                            w.ffn_up_exps.type, w.ffn_up_exps.data, ustride,
                                            w.ffn_down_exps.type, w.ffn_down_exps.data, dstride,
                                            ids32, kk, ffn, N, mixed2.data(), st.edown_all.data());
        if (!grouped_ok) {
            grouped_ok =
                kernels::experts_matvec(w.ffn_gate_exps.type, w.ffn_gate_exps.data, gstride, ids32, kk,
                                        ffn, N, mixed2.data(), 0, st.egate_all.data()) &&
                kernels::experts_matvec(w.ffn_up_exps.type, w.ffn_up_exps.data, ustride, ids32, kk, ffn,
                                        N, mixed2.data(), 0, st.eup_all.data());
            if (grouped_ok) {
                kernels::silu_mul(st.egate_all.data(), st.eup_all.data(), kk * ffn);
                grouped_ok = kernels::experts_matvec(w.ffn_down_exps.type, w.ffn_down_exps.data, dstride,
                                                     ids32, kk, N, ffn, st.egate_all.data(), ffn,
                                                     st.edown_all.data());
            }
        }
        if (grouped_ok) {
            for (int64_t i = 0; i < kk; ++i) {
                const float wgt = (float) ((double) wts[i] / wsc);
                const float* ed = st.edown_all.data() + (size_t) i * N;
                for (int64_t j = 0; j < N; ++j) block_out[(size_t) j] += wgt * ed[j];
            }
        }
    }
    for (int64_t i = 0; !grouped_ok && i < kk; ++i) {
        const int e = ids[i];
        const float wgt = (float) ((double) wts[i] / wsc);
        const uint8_t* gbase = w.ffn_gate_exps.data + (size_t) e * (size_t) rows_per *
                                                           (size_t) row_bytes(w.ffn_gate_exps.type, N);
        const uint8_t* ubase = w.ffn_up_exps.data + (size_t) e * (size_t) rows_per *
                                                       (size_t) row_bytes(w.ffn_up_exps.type, N);
        const uint8_t* dbase = w.ffn_down_exps.data + (size_t) e * (size_t) w.ffn_down_exps.rows() *
                                                         (size_t) row_bytes(w.ffn_down_exps.type, ffn);
        mv_rows(gbase, w.ffn_gate_exps.type, N, 0, ffn, mixed2.data(), st.egate.data());
        mv_rows(ubase, w.ffn_up_exps.type, N, 0, ffn, mixed2.data(), st.eup.data());
        kernels::silu_mul(st.egate.data(), st.eup.data(), ffn);
        mv_rows(dbase, w.ffn_down_exps.type, ffn, 0, N, st.egate.data(), st.edown.data());
        for (int64_t j = 0; j < N; ++j) block_out[(size_t) j] += wgt * st.edown[(size_t) j];
    }
    mv(w.ffn_gate_shexp, mixed2.data(), st.sgate.data());
    mv(w.ffn_up_shexp, mixed2.data(), st.sup.data());
    kernels::silu_mul(st.sgate.data(), st.sup.data(), cfg.shared_expert_ffn);
    mv(w.ffn_down_shexp, st.sgate.data(), st.sdown.data());
    {
        double sg = 0.0;
        for (int64_t j = 0; j < N; ++j) sg += (double) w.ffn_gate_inp_shexp[j] * (double) mixed2[(size_t) j];
        const float sgw = sigmoidf((float) sg);
        for (int64_t j = 0; j < N; ++j) block_out[(size_t) j] += sgw * st.sdown[(size_t) j];
    }
    hc_combine(Rmtp.data(), block_out.data(), inject2.data(), N, HC);
    std::memcpy(R_out, Rmtp.data(), (size_t) HCD * sizeof(float));
    // Final mixer (no inject) + shared head
    std::vector<float> sample((size_t) N);
    hc_read(st, Rmtp.data(), mtp.hc_head_norm, mtp.hc_head_down, mtp.hc_head_up, N, HCD, LR, false,
            sample.data(), nullptr);
    mv(st.output, sample.data(), st.logits_vocab.data());
    uint32_t best = 0;
    float bv = st.logits_vocab[0];
    for (uint32_t i = 1; i < st.vocab; ++i)
        if (st.logits_vocab[i] > bv) { bv = st.logits_vocab[i]; best = i; }
    if (prob_out) {
        double mx = bv, sum = 0.0;
        for (uint32_t i = 0; i < st.vocab; ++i) sum += std::exp((double) st.logits_vocab[i] - mx);
        *prob_out = (float) (1.0 / sum);
    }
    if (std::getenv("SM89_MTP_DEBUG")) {
        std::fprintf(stderr, "mtp cell=%lld emb=%u argmax=%u prob=%.4f |mixed|=%.3f |sample|=%.3f top=%.3f\n",
                     (long long) cell, emb_tok, best, prob_out ? *prob_out : 0.0f,
                     vec_norm(mixed.data(), N), vec_norm(sample.data(), N), (double) bv);
    }
    return best;
}

double mtp_draft_acc_bin(float p) {
    if (p < 0.3f) return 0.12;
    if (p < 0.5f) return 0.32;
    if (p < 0.7f) return 0.50;
    if (p < 0.8f) return 0.64;
    if (p < 0.9f) return 0.75;
    if (p < 0.95f) return 0.85;
    if (p < 0.99f) return 0.93;
    return 0.99;
}

// draft chain: step0 (R_anchor, anchor_next_tok) at cell0, then chain on
// own residual. Keeps draft j iff cumprod acc >= th. Returns kept count.
int64_t mtp_draft_chain(ModelImpl& st, const ModelConfig& cfg, const float* R_anchor,
                        uint32_t anchor_next_tok, int64_t cell0, int64_t max_drafts, double th,
                        uint32_t* drafts, bool want_prob) {
    if (!st.mtp_pinned) {
        st.mtp_pinned = true;  // one-shot per process; failures fall back to CPU experts
        const LayerW& w = st.mtp.blk;
        auto pin_all = [&](const TensorRef& t, int64_t rows_per_exp, int64_t cols) {
            const uint64_t stride = (uint64_t) rows_per_exp * (uint64_t) row_bytes(t.type, cols);
            for (int64_t e = 0; e < cfg.expert_count; ++e)
                sm89_gpu_pin_range(t.data + (size_t) e * (size_t) stride, stride, t.type);
        };
        pin_all(w.ffn_gate_exps, w.ffn_gate_exps.rows(), cfg.hidden);
        pin_all(w.ffn_up_exps, w.ffn_up_exps.rows(), cfg.hidden);
        pin_all(w.ffn_down_exps, w.ffn_down_exps.rows(), cfg.expert_ffn);
    }
    const int64_t HCD = cfg.hc_count * cfg.hidden;
    std::vector<float> Rcur(R_anchor, R_anchor + HCD), Rnext((size_t) HCD);
    double cum = 1.0;
    int64_t kept = 0;
    for (int64_t j = 0; j < max_drafts; ++j) {
        const uint32_t emb_tok = (j == 0) ? anchor_next_tok : drafts[j - 1];
        float prob = 0.0f;
        uint32_t d = mtp_step(st, cfg, Rcur.data(), emb_tok, cell0 + j, Rnext.data(),
                              want_prob ? &prob : nullptr);
        if (want_prob) {
            cum *= mtp_draft_acc_bin(prob);
            if (cum < th) break;
        }
        drafts[kept++] = d;
        Rcur = Rnext;
    }
    return kept;
}

}  // namespace

std::vector<uint32_t> Model::generate(const std::vector<uint32_t>& prompt, int max_new,
                                      const std::function<void(uint32_t)>& on_token,
                                      const VisionTokens* vision) {
    if (state_ == nullptr) throw std::runtime_error("model: generate before load");
    if (max_new <= 0 || prompt.empty()) return {};
    reset();
    ModelImpl& st = state_->impl;
    // Basalt applies route-tail-skip from the last prompt token onward
    // (it is processed by the first decode verify window); prompt tokens
    // before it are exact.
    st.route_from_pos = (cfg_.route_tail_skip > 0 && !prompt.empty())
                            ? (int64_t) prompt.size() - 1
                            : INT64_MAX;
    if (const char* e = std::getenv("SM89_ROUTE_FROM_POS"))
        st.route_from_pos = std::atoll(e);  // diagnostic override (oracle parity)
    // Vision: per-cell M-RoPE triples + embedding rows for this generate.
    st.vis_rows = vision ? vision->rows : nullptr;
    if (vision) st.vis_runs = vision->runs;
    if (vision) {
        int64_t m = 0, ord = -1, run_p = 0;
        size_t run_idx = 0;
        for (uint32_t tok : prompt) {
            if (tok == cfg_.image_id && run_idx < vision->runs.size()) {
                if (ord < 0) {
                    ord = 0;
                    run_p = m;
                }
                const VisionRun& run = vision->runs[run_idx];
                st.pos3.push_back({run_p, run_p + ord / run.nx, run_p + ord % run.nx});
                if (++ord >= run.nx * run.ny) {
                    ord = -1;
                    ++run_idx;
                    m = run_p + std::max(run.nx, run.ny);
                }
            } else {
                if (ord >= 0) {
                    const VisionRun& run = vision->runs[run_idx];
                    m = run_p + std::max(run.nx, run.ny);
                    ord = -1;
                    ++run_idx;
                }
                st.pos3.push_back({m, m, m});
                ++m;
            }
        }
        if (ord >= 0) {
            const VisionRun& run = vision->runs[run_idx];
            m = run_p + std::max(run.nx, run.ny);
        }
        st.mrope_cursor = m;
    }
    uint32_t next = 0;
    static const int64_t mtp_d = [] {
        const char* e = std::getenv("SM89_MTP_DRAFT");
        return e ? (int64_t) std::atoll(e) : 0;
    }();
    static const bool mtp_ctrl = [] {
        const char* e = std::getenv("SM89_MTP_CONTROLLER");
        return e && e[0] == '1';
    }();
    const int64_t mtp_cap = mtp_d > 0 ? mtp_d : (mtp_ctrl ? 8 : 0);
    const bool mtp_on = mtp_cap > 0 && st.mtp.present && !vision;  // MTP drafting: text-only v1
    std::vector<float> mtp_R_anchor;
    bool have_mtp_anchor = false;
    {
        static const int64_t batch_prefill = [] {
            const char* e = std::getenv("SM89_BATCH_PREFILL");
            return e ? (int64_t) std::atoll(e) : 0;
        }();
        if (batch_prefill >= 1) {
            for (size_t i = 0; i < prompt.size();) {
                const int64_t chunk = std::min<int64_t>(batch_prefill, (int64_t) (prompt.size() - i));
                for (int64_t k = 0; k < chunk; ++k)
                    if (prompt[i + (size_t) k] >= st.vocab)
                        throw std::runtime_error("model: prompt token out of vocab");
                std::vector<float> R_all;
                std::vector<uint32_t> preds =
                    step_batch(st, cfg_, prompt.data() + i, chunk, nullptr, mtp_on ? &R_all : nullptr);
                next = preds.back();
                if (mtp_on) {
                    const int64_t HCD = cfg_.hc_count * cfg_.hidden;
                    for (int64_t b = 0; b < chunk; ++b) {
                        const uint32_t emb_tok =
                            (i + (size_t) b + 1 < prompt.size()) ? prompt[i + (size_t) b + 1] : preds[(size_t) b];
                        mtp_kv_append(st, cfg_, R_all.data() + (size_t) b * HCD, emb_tok,
                                      (int64_t) i + b);
                    }
                    mtp_R_anchor.assign(R_all.end() - HCD, R_all.end());
                    have_mtp_anchor = true;
                }
                i += (size_t) chunk;
            }
        } else {
            for (size_t pi = 0; pi < prompt.size(); ++pi) {
                const uint32_t tok = prompt[pi];
                if (tok >= st.vocab) throw std::runtime_error("model: prompt token out of vocab");
                next = step_token(st, cfg_, tok);
                if (mtp_on) {
                    mtp_kv_append(st, cfg_, st.R.data(), next, (int64_t) pi);
                    mtp_R_anchor = st.R;
                    have_mtp_anchor = true;
                }
            }
        }
    }
    maybe_adapt_pin(st, cfg_, true);  // prompt-seeded tier placement
    std::vector<uint32_t> out;
    out.reserve((size_t) max_new);
    static const int64_t spec_d = [] {
        const char* e = std::getenv("SM89_SPECULATIVE");
        return e ? (int64_t) std::atoll(e) : 0;
    }();
    static const bool batch_decode = std::getenv("SM89_BATCH_DECODE") != nullptr;
    if (mtp_on && have_mtp_anchor) {
        // MTP speculative decode: neural draft (blk.40) + trunk verify.
        out.push_back(next);
        if (on_token) on_token(next);
        if (next == cfg_.eos_id) return out;
        uint32_t cur = next;
        int64_t p = st.pos;  // next position to feed
        const int64_t HCD = cfg_.hc_count * cfg_.hidden;
        bool stop = false;
        // Cost-model controller (Basalt src/spec pattern): EMA acceptance
        // per draft position (prior 0.86) + EMA round-ms per k (priors:
        // Basalt dense ratios scaled to our ~45ms/token, plus a draft
        // allowance; both adapt online). Chooses k maximizing expected
        // tokens/ms, requiring >5% gain over k=0.
        double ctrl_acc[8];
        for (int i = 0; i < 8; ++i) ctrl_acc[i] = 0.86;
        static const double ctrl_ratio[9] = {1.0, 1.05, 1.3, 1.45, 1.85, 2.2, 2.6, 3.0, 3.3};
        double ctrl_ms[9];
        for (int k = 0; k < 9; ++k) ctrl_ms[k] = 54.0 * ctrl_ratio[k] + 12.0 * k;
        while ((int64_t) out.size() < max_new && !stop) {
            uint32_t drafts_buf[16];
            static const double mtp_th = [] {
                const char* e = std::getenv("SM89_MTP_TH");
                return e ? std::atof(e) : 0.35;
            }();
            const int64_t remaining = (int64_t) max_new - (int64_t) out.size();
            int64_t kchoose = 0;
            if (mtp_ctrl) {
                const int64_t kc = std::min<int64_t>({mtp_cap, (int64_t) 8, remaining - 1});
                double best_rate = 1.0 / ctrl_ms[0];
                double run = 1.0, exp_tok = 1.0;
                for (int64_t k = 1; k <= kc; ++k) {
                    run *= ctrl_acc[k - 1];
                    exp_tok += run;
                    const double rate = exp_tok / ctrl_ms[k];
                    if (rate > best_rate) {
                        best_rate = rate;
                        kchoose = k;
                    }
                }
                if (kchoose > 0 && best_rate < (1.0 / ctrl_ms[0]) * 1.05) kchoose = 0;
            }
            const auto round_t0 = std::chrono::steady_clock::now();
            if (mtp_ctrl && kchoose == 0) {
                // Plain sequential step (step_batch B=1 is slower than
                // step_token; the controller's k=0 must cost seq price).
                const uint32_t nxt = step_token(st, cfg_, cur);
                mtp_kv_append(st, cfg_, st.R.data(), nxt, p);
                mtp_R_anchor = st.R;
                out.push_back(nxt);
                if (on_token) on_token(nxt);
                stop = nxt == cfg_.eos_id;
                cur = nxt;
                ++p;
                const double rms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - round_t0)
                                       .count();
                ctrl_ms[0] += 0.15 * (rms - ctrl_ms[0]);
                if (std::getenv("SM89_SPEC_DEBUG"))
                    std::fprintf(stderr, "ctrl k=0 acc=0 round=%.1fms ms_k=%.1f acc0=%.2f\n", rms,
                                 ctrl_ms[0], ctrl_acc[0]);
                continue;
            }
            const int64_t kept =
                mtp_ctrl ? mtp_draft_chain(st, cfg_, mtp_R_anchor.data(), cur, p - 1, kchoose, 0.0,
                                           drafts_buf, false)
                         : mtp_draft_chain(st, cfg_, mtp_R_anchor.data(), cur, p - 1, mtp_cap, mtp_th,
                                           drafts_buf, true);
            const double draft_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - round_t0)
                                        .count();
            const auto verify_t0 = std::chrono::steady_clock::now();
            int64_t d = std::min<int64_t>({kept, mtp_cap, remaining - 1});
            if (d < 0) d = 0;
            StateSnapshot snap = save_snapshot(st, false);
            std::vector<uint32_t> inputs;
            inputs.push_back(cur);
            for (int64_t i = 0; i < d; ++i) inputs.push_back(drafts_buf[(size_t) i]);
            std::vector<float> R_all;
            std::vector<uint32_t> preds =
                step_batch(st, cfg_, inputs.data(), (int64_t) inputs.size(), &snap, &R_all);
            const double verify_ms = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - verify_t0)
                                         .count();
            int64_t accepted = 0;
            while (accepted < d && preds[(size_t) accepted] == drafts_buf[(size_t) accepted]) ++accepted;
            const uint32_t bonus = preds[(size_t) accepted];
            if (std::getenv("SM89_SPEC_DEBUG")) {
                std::fprintf(stderr, "mtp round out=%zu cur=%u kept=%lld d=%lld drafts=", out.size(), cur,
                             (long long) kept, (long long) d);
                for (int64_t i2 = 0; i2 < kept; ++i2) std::fprintf(stderr, "%u,", drafts_buf[(size_t) i2]);
                std::fprintf(stderr, " preds=");
                for (uint32_t t : preds) std::fprintf(stderr, "%u,", t);
                std::fprintf(stderr, " accepted=%lld bonus=%u draft=%.1fms verify=%.1fms\n",
                             (long long) accepted, bonus, draft_ms, verify_ms);
            }
            commit_replay(st, cfg_, snap, inputs.data(), (int64_t) inputs.size(), accepted + 1);
            // MTP KV catch-up for fed cells p..p+accepted-1 (chain cells
            // beyond are overwritten next round by position).
            for (int64_t b = 0; b < accepted; ++b)
                mtp_kv_append(st, cfg_, R_all.data() + (size_t) b * HCD, inputs[(size_t) b + 1], p + b);
            std::vector<uint32_t> emit;
            for (int64_t i = 0; i < accepted; ++i) emit.push_back(drafts_buf[(size_t) i]);
            emit.push_back(bonus);
            for (uint32_t t : emit) {
                out.push_back(t);
                if (on_token) on_token(t);
                if (t == cfg_.eos_id) { stop = true; break; }
            }
            mtp_R_anchor.assign(R_all.begin() + (size_t) accepted * HCD,
                                R_all.begin() + (size_t) (accepted + 1) * HCD);
            if (mtp_ctrl) {
                const double rms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - round_t0)
                                       .count();
                ctrl_ms[kchoose] += 0.15 * (rms - ctrl_ms[kchoose]);
                const int64_t seen = std::min(kchoose, accepted + 1);
                for (int64_t i = 0; i < seen; ++i) {
                    const double hit = i < accepted ? 1.0 : 0.0;
                    ctrl_acc[i] += 0.05 * (hit - ctrl_acc[i]);
                }
                if (accepted == kchoose && kchoose > 0 && kchoose < 8)
                    for (int64_t i = kchoose; i < 8; ++i)
                        ctrl_acc[i] += 0.05 * (ctrl_acc[kchoose - 1] - ctrl_acc[i]);
                if (std::getenv("SM89_SPEC_DEBUG"))
                    std::fprintf(stderr, "ctrl k=%lld acc=%lld round=%.1fms ms_k=%.1f acc0=%.2f\n",
                                 (long long) kchoose, (long long) accepted, rms,
                                 ctrl_ms[kchoose], ctrl_acc[0]);
            }
            p += accepted + 1;
            cur = bonus;
        }
        return out;
    }
    if (spec_d > 0) {
        // Speculative verification (Phase 4): n-gram draft + batched
        // verify via step_batch; rollback = snapshot restore + B=1 replay
        // of the accepted prefix. Output is greedy w.r.t. batched-step
        // numerics (self-consistent; sequential step_token remains the
        // Tier-A reference path).
        auto ngram_draft = [](const std::vector<uint32_t>& ctx, int64_t want) {
            for (int64_t L = 16; L >= 1; --L) {
                if ((int64_t) ctx.size() < L + 1) continue;
                const size_t suf = ctx.size() - (size_t) L;
                const int64_t p_min = std::max<int64_t>(0, (int64_t) suf - 8192);
                for (int64_t p = (int64_t) suf - 1; p >= p_min; --p) {
                    bool match = true;
                    for (int64_t k = 0; k < L; ++k)
                        if (ctx[(size_t) p + (size_t) k] != ctx[suf + (size_t) k]) { match = false; break; }
                    if (!match) continue;
                    std::vector<uint32_t> d;
                    for (int64_t k = 0; k < want && (size_t) (p + L + k) < ctx.size(); ++k)
                        d.push_back(ctx[(size_t) (p + L + k)]);
                    if (!d.empty()) return d;
                }
            }
            return std::vector<uint32_t>{};
        };
        std::vector<uint32_t> ctx = prompt;
        ctx.push_back(next);
        uint32_t cur = next;
        // cur is emitted-but-not-fed at every round top (initially the
        // prefill prediction; later rounds' bonus, emitted last round).
        out.push_back(cur);
        if (on_token) on_token(cur);
        if (cur == cfg_.eos_id) return out;
        bool stop = false;
        while ((int64_t) out.size() < max_new && !stop) {
            std::vector<uint32_t> draft = ngram_draft(ctx, spec_d);
            const int64_t remaining = (int64_t) max_new - (int64_t) out.size();
            int64_t d = std::min<int64_t>({(int64_t) draft.size(), spec_d, remaining - 1});
            if (d < 0) d = 0;
            StateSnapshot snap = save_snapshot(st, false);  // rings cover rollback; base = seq/pos/lens only
            std::vector<uint32_t> inputs;
            inputs.push_back(cur);
            for (int64_t i = 0; i < d; ++i) inputs.push_back(draft[(size_t) i]);
            std::vector<uint32_t> preds =
                step_batch(st, cfg_, inputs.data(), (int64_t) inputs.size(), &snap);
            int64_t accepted = 0;
            while (accepted < d && preds[(size_t) accepted] == draft[(size_t) accepted]) ++accepted;
            const uint32_t bonus = preds[(size_t) accepted];
            if (std::getenv("SM89_SPEC_DEBUG")) {
                std::fprintf(stderr, "spec round out=%zu cur=%u draft=", out.size(), cur);
                for (uint32_t t : draft) std::fprintf(stderr, "%u,", t);
                std::fprintf(stderr, " preds=");
                for (uint32_t t : preds) std::fprintf(stderr, "%u,", t);
                std::fprintf(stderr, " accepted=%lld bonus=%u\n", (long long) accepted, bonus);
            }
            // Keep cur + accepted draft inputs (accepted+1 positions); the
            // bonus token is emitted but not yet fed.
            commit_replay(st, cfg_, snap, inputs.data(), (int64_t) inputs.size(), accepted + 1);
            std::vector<uint32_t> emit;
            for (int64_t i = 0; i < accepted; ++i) emit.push_back(draft[(size_t) i]);
            emit.push_back(bonus);
            for (uint32_t t : emit) {
                out.push_back(t);
                ctx.push_back(t);
                if (on_token) on_token(t);
                if (t == cfg_.eos_id) { stop = true; break; }
            }
            cur = bonus;
        }
        return out;
    }
    for (int i = 0; i < max_new; ++i) {
        out.push_back(next);
        if (on_token) on_token(next);
        if (next == cfg_.eos_id) break;
        if (i + 1 < max_new) {
            if (batch_decode) {
                std::vector<uint32_t> p1 = step_batch(st, cfg_, &next, 1);
                next = p1[0];
            } else {
                next = step_token(st, cfg_, next);
            }
        }
    }
    return out;
}

}  // namespace sm89
