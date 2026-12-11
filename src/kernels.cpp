#include "sm89/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "sm89/dequant.hpp"

namespace sm89::kernels {
namespace {

// Rotate `n_head` rows of `dim` floats in place, NEOX (half-split) pairing:
// pair i couples element i with element i + dim/2. Angles are formed in
// double (ang = pos * freq_base^(-2i/dim)), matching the reference's
// host-side float64 table (see docs/KERNEL_SEMANTICS.md).
void rope_rows(float* rows, int64_t n_head, int64_t dim,
               const std::vector<double>& cos_tab, const std::vector<double>& sin_tab) {
    if (rows == nullptr || n_head <= 0) return;
    const int64_t half = dim / 2;
    for (int64_t r = 0; r < n_head; ++r) {
        float* row = rows + (size_t) r * (size_t) dim;
        for (int64_t i = 0; i < half; ++i) {
            const float a = row[i];
            const float b = row[i + half];
            const float c = (float) cos_tab[(size_t) i];
            const float s = (float) sin_tab[(size_t) i];
            row[i] = a * c - b * s;
            row[i + half] = a * s + b * c;
        }
    }
}

}  // namespace

void rms_norm(const float* x, const float* w, float* out, int64_t n, float eps) {
    if (n <= 0 || x == nullptr || out == nullptr) return;
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double v = (double) x[i];
        ss += v * v;
    }
    const double inv = 1.0 / std::sqrt(ss / (double) n + (double) eps);
    for (int64_t i = 0; i < n; ++i) {
        const double v = (double) x[i] * inv;
        out[i] = (float) (w != nullptr ? v * (double) w[i] : v);
    }
}

void add_inplace(float* out, const float* x, int64_t n) {
    if (n <= 0 || out == nullptr || x == nullptr) return;
    for (int64_t i = 0; i < n; ++i) out[i] += x[i];
}

void silu_mul(float* gate, const float* up, int64_t n) {
    if (n <= 0 || gate == nullptr || up == nullptr) return;
    for (int64_t i = 0; i < n; ++i) {
        const double g = (double) gate[i];
        // g very negative: exp(-g) overflows to +inf and g/(1+inf) -> -0, the
        // correct limit; g very positive: exp(-g) -> 0 and the factor -> g.
        const double silu = g / (1.0 + std::exp(-g));
        gate[i] = (float) (silu * (double) up[i]);
    }
}

void softmax(float* x, int64_t n) {
    if (n <= 0 || x == nullptr) return;
    float mx = x[0];
    for (int64_t i = 1; i < n; ++i) mx = std::max(mx, x[i]);
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double e = std::exp((double) x[i] - (double) mx);
        x[i] = (float) e;
        sum += e;
    }
    const float inv = (float) (1.0 / sum);
    for (int64_t i = 0; i < n; ++i) x[i] *= inv;
}

// y[r] = dot(W_row_r, x). Each row is dequantized into a reused scratch
// buffer (correctness first; a fused quantized dot comes later). W rows are
// contiguous, `cols` elements each, in GGUF layout (dims[0]=cols fastest).
void matvec(const uint8_t* w, uint32_t type, int64_t rows, int64_t cols,
            const float* x, float* y) {
    if (rows <= 0 || cols <= 0 || w == nullptr || x == nullptr || y == nullptr) return;
    uint64_t per_block = 0;
    const uint64_t bytes_per_block = block_bytes(type, &per_block);  // throws on unknown type
    if (per_block == 0 || (uint64_t) cols % per_block != 0)
        throw std::runtime_error("kernels::matvec: cols is not a multiple of the block size");
    const size_t row_bytes = (size_t) bytes_per_block * (size_t) ((uint64_t) cols / per_block);

    std::vector<float> scratch((size_t) cols);
    for (int64_t r = 0; r < rows; ++r) {
        dequantize_row(w + (size_t) r * row_bytes, type, cols, scratch.data());
        float acc = 0.0f;
        for (int64_t c = 0; c < cols; ++c) acc += scratch[(size_t) c] * x[c];
        y[r] = acc;
    }
}

void rope_apply(float* q, float* k, int64_t pos, int64_t n_head_q, int64_t n_head_kv,
                const RopeSpec& spec) {
    const int64_t dim = spec.dim;
    if (dim < 2 || (dim % 2) != 0) return;
    // Text path: t == h == w == pos for every pair, so the MRoPE section
    // routing (pair % 3 in the interleaved scheme; sections [11,11,10,0]
    // merely count the pairs per stream) collapses to the single position
    // above. The frequency exponent is the global pair index, not
    // restarted per section. See docs/KERNEL_SEMANTICS.md.
    const int64_t half = dim / 2;
    std::vector<double> cos_tab((size_t) half), sin_tab((size_t) half);
    for (int64_t i = 0; i < half; ++i) {
        const double inv = std::pow(spec.freq_base, -2.0 * (double) i / (double) dim);
        const double ang = (double) pos * inv;
        cos_tab[(size_t) i] = std::cos(ang);
        sin_tab[(size_t) i] = std::sin(ang);
    }
    rope_rows(q, n_head_q, dim, cos_tab, sin_tab);
    rope_rows(k, n_head_kv, dim, cos_tab, sin_tab);
}

void gated_delta_step(DeltaState& st, const float* q, const float* k, const float* v,
                      const float* beta, const float* decay, float* out,
                      int64_t heads, int64_t head_dim, int64_t state_dim) {
    if (heads <= 0 || head_dim <= 0 || state_dim <= 0 ||
        q == nullptr || k == nullptr || v == nullptr ||
        beta == nullptr || decay == nullptr || out == nullptr)
        return;
    const size_t state_elems = (size_t) heads * (size_t) state_dim * (size_t) head_dim;
    if (st.s.empty()) {
        st.s.assign(state_elems, 0.0f);
    } else if (st.s.size() != state_elems) {
        throw std::runtime_error("kernels::gated_delta_step: state size does not match "
                                 "heads*state_dim*head_dim");
    }

    std::vector<float> delta((size_t) head_dim);
    // `decay` is the PRE-exp log-decay per head (Basalt's `gate`):
    // g = exp(decay[h]). `beta` is already sigmoided by the caller, in (0,1).
    // No 1/sqrt(head_dim) scale here: the caller pre-scales q if it wants it
    // (kernels.hpp contract; see docs/KERNEL_SEMANTICS.md).
    for (int64_t h = 0; h < heads; ++h) {
        float* S = st.s.data() + (size_t) h * (size_t) state_dim * (size_t) head_dim;
        const float* kh = k + (size_t) h * (size_t) state_dim;
        const float* qh = q + (size_t) h * (size_t) state_dim;
        const float* vh = v + (size_t) h * (size_t) head_dim;
        float* oh = out + (size_t) h * (size_t) head_dim;
        const float g = std::exp(decay[h]);
        const float b = beta[h];

        // 1) Decay the state in place, BEFORE contracting against k
        //    (Basalt gdn.cu: "Decay BEFORE the update").
        for (int64_t i = 0; i < state_dim * head_dim; ++i) S[i] *= g;

        // 2) kv_mem[j] = sum_d S[d][j] * k[d];  delta = beta * (v - kv_mem).
        for (int64_t j = 0; j < head_dim; ++j) {
            float kv = 0.0f;
            for (int64_t d = 0; d < state_dim; ++d)
                kv += S[(size_t) d * (size_t) head_dim + (size_t) j] * kh[d];
            delta[(size_t) j] = b * (vh[j] - kv);
        }

        // 3) Rank-1 update: S[d][j] += k[d] * delta[j].
        for (int64_t d = 0; d < state_dim; ++d) {
            const float kd = kh[d];
            float* row = S + (size_t) d * (size_t) head_dim;
            for (int64_t j = 0; j < head_dim; ++j) row[j] += kd * delta[(size_t) j];
        }

        // 4) out[j] = sum_d S_new[d][j] * q[d].
        for (int64_t j = 0; j < head_dim; ++j) {
            float acc = 0.0f;
            for (int64_t d = 0; d < state_dim; ++d)
                acc += S[(size_t) d * (size_t) head_dim + (size_t) j] * qh[d];
            oh[j] = acc;
        }
    }
}

void causal_conv1d_step(const float* x, const float* w, const float* bias,
                        float* hist /* [channels][kernel-1], oldest first */, float* out,
                        int64_t channels, int64_t kernel) {
    if (channels <= 0 || kernel <= 0 || x == nullptr || w == nullptr || out == nullptr) return;
    const int64_t hist_len = kernel - 1;
    for (int64_t c = 0; c < channels; ++c) {
        const float* wrow = w + (size_t) c * (size_t) kernel;
        float* hrow = hist_len > 0 ? hist + (size_t) c * (size_t) hist_len : nullptr;
        float acc = bias != nullptr ? bias[c] : 0.0f;
        for (int64_t i = 0; i < hist_len; ++i) acc += wrow[i] * hrow[i];  // tap 0 = oldest
        acc += wrow[kernel - 1] * x[c];                                  // new input = last tap
        out[c] = acc;
        // Slide: drop the oldest, append the newest input. No activation
        // here -- SiLU is the caller's job (see docs/KERNEL_SEMANTICS.md).
        for (int64_t i = 0; i + 1 < hist_len; ++i) hrow[i] = hrow[i + 1];
        if (hist_len > 0) hrow[hist_len - 1] = x[c];
    }
}

}  // namespace sm89::kernels
