// Self-contained tests for src/kernels.cpp with hand-computed expectations
// (derivations spelled out next to each case). No model file or network.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "sm89/kernels.hpp"

static int failures = 0;
static int checks = 0;

#define CHECK(cond, msg)                                       \
    do {                                                       \
        ++checks;                                              \
        if (!(cond)) {                                         \
            ++failures;                                        \
            std::printf("FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); \
        }                                                      \
    } while (0)

static bool near(float a, float b, float tol = 1e-5f) { return std::fabs(a - b) <= tol; }

using namespace sm89::kernels;

// ---------------------------------------------------------------- rms_norm
static void test_rms_norm() {
    // x = [1,-2,3,-4]; mean(x^2) = (1+4+9+16)/4 = 30/4 = 7.5; eps = 0.
    // inv = 1/sqrt(7.5); out = x*inv*w with w = [2, 0.5, -1, 3].
    const float x[4] = {1.f, -2.f, 3.f, -4.f};
    const float w[4] = {2.f, 0.5f, -1.f, 3.f};
    float out[4] = {};
    const double inv = 1.0 / std::sqrt(7.5);
    rms_norm(x, w, out, 4, 0.0f);
    CHECK(near(out[0], (float) (1.0 * inv * 2.0)), "rms_norm weighted [0]");
    CHECK(near(out[1], (float) (-2.0 * inv * 0.5)), "rms_norm weighted [1]");
    CHECK(near(out[2], (float) (3.0 * inv * -1.0)), "rms_norm weighted [2]");
    CHECK(near(out[3], (float) (-4.0 * inv * 3.0)), "rms_norm weighted [3]");

    // Unweighted, eps present: x=[2,2], mean(x^2)=4, inv=1/sqrt(4+5)=1/3.
    const float x2[2] = {2.f, 2.f};
    float out2[2] = {};
    rms_norm(x2, nullptr, out2, 2, 5.0f);
    CHECK(near(out2[0], (float) (2.0 / 3.0)) && near(out2[1], (float) (2.0 / 3.0)),
          "rms_norm unweighted with eps");
}

// ------------------------------------------------------------ add / silu_mul
static void test_elementwise() {
    float a[3] = {1.f, -2.f, 3.f};
    const float b[3] = {0.5f, 2.f, -3.f};
    add_inplace(a, b, 3);
    CHECK(near(a[0], 1.5f) && near(a[1], 0.f) && near(a[2], 0.f), "add_inplace");

    // silu(g) = g/(1+e^-g): silu(0)=0, silu(1)=0.7310586, silu(-1)=-0.2689414.
    float gate[3] = {0.f, 1.f, -1.f};
    const float up[3] = {2.f, 3.f, 4.f};
    silu_mul(gate, up, 3);
    const double s1 = 1.0 / (1.0 + std::exp(-1.0));
    const double sm1 = -1.0 / (1.0 + std::exp(1.0));
    CHECK(near(gate[0], 0.f), "silu_mul at 0");
    CHECK(near(gate[1], (float) (s1 * 3.0)), "silu_mul at 1");
    CHECK(near(gate[2], (float) (sm1 * 4.0)), "silu_mul at -1");
}

// ------------------------------------------------------------------ softmax
static void test_softmax() {
    // x=[1,2,3]: subtract max 3 -> [e^-2, e^-1, 1], normalise by their sum.
    float x[3] = {1.f, 2.f, 3.f};
    softmax(x, 3);
    const double e0 = std::exp(-2.0), e1 = std::exp(-1.0), sum = e0 + e1 + 1.0;
    CHECK(near(x[0], (float) (e0 / sum)) && near(x[1], (float) (e1 / sum)) &&
              near(x[2], (float) (1.0 / sum)),
          "softmax [1,2,3]");
    CHECK(near(x[0] + x[1] + x[2], 1.f), "softmax sums to 1");
}

// ------------------------------------------------------------------- matvec
static void test_matvec_f32() {
    // rows=2, cols=3, GGUF layout (row-major, cols fastest):
    //   W = [[1,2,3],[0,-1,4]], x = [0.5,-2,1]
    //   y0 = 0.5 - 4 + 3 = -0.5 ; y1 = 0 + 2 + 4 = 6
    const float W[6] = {1.f, 2.f, 3.f, 0.f, -1.f, 4.f};
    const float x[3] = {0.5f, -2.f, 1.f};
    float y[2] = {};
    matvec((const uint8_t*) W, 0 /*F32*/, 2, 3, x, y);
    CHECK(near(y[0], -0.5f) && near(y[1], 6.f), "matvec F32");
}

static void test_matvec_q8_0() {
    // Two Q8_0 rows of 32. Row 0: scale 0.5 (f16 0x3800), qs[i] = i-16
    // (the hand-built block pattern from tests/test_gguf.cpp), so the
    // dequantized row is w[i] = 0.5*(i-16). Row 1: scale 1.0 (0x3c00),
    // qs[i] = 1 for all i, so w[i] = 1.
    uint8_t W[2 * 34] = {};
    *(uint16_t*) (W + 0) = 0x3800;
    for (int i = 0; i < 32; ++i) W[2 + i] = (uint8_t) (int8_t) (i - 16);
    *(uint16_t*) (W + 34) = 0x3c00;
    for (int i = 0; i < 32; ++i) W[34 + 2 + i] = 1;

    float x[32];
    for (int i = 0; i < 32; ++i) x[i] = 0.25f * (float) ((i % 5) - 2);

    // Manual dot products against the known dequantized rows.
    float exp0 = 0.f, exp1 = 0.f;
    for (int i = 0; i < 32; ++i) {
        exp0 += 0.5f * (float) (i - 16) * x[i];
        exp1 += 1.0f * x[i];
    }
    float y[2] = {};
    matvec(W, 8 /*Q8_0*/, 2, 32, x, y);
    CHECK(near(y[0], exp0, 1e-4f), "matvec Q8_0 row 0");
    CHECK(near(y[1], exp1, 1e-4f), "matvec Q8_0 row 1");
}

// ------------------------------------------------------------ gated delta
static void test_gated_delta() {
    // 1 head, state_dim=2 (k/q axis), head_dim=2 (v/out axis).
    // State S[d][j], d in [0,2), j in [0,2), flat row-major [d*2+j].
    // Kernel contract: decay[h] is the PRE-exp log-decay, g = exp(decay[h]);
    // beta[h] already in (0,1); NO q scaling inside the kernel.
    //
    // Step 1: S=0, k=[1,2], v=[3,4], beta=0.5, decay=0 (g=1), q=[1,1].
    //   S*g = 0
    //   kv_mem[j] = sum_d 0*k[d] = [0,0]
    //   delta = 0.5*([3,4]-[0,0]) = [1.5, 2]
    //   S_new[d][j] = k[d]*delta[j] -> [[1.5,2],[3,4]]
    //   out[j] = sum_d S_new[d][j]*q[d] = [1.5+3, 2+4] = [4.5, 6]
    //
    // Step 2: k=[0,1], v=[10,20], beta=0.25, decay=ln(0.5) (g=0.5), q=[1,0].
    //   S*g = [[0.75,1],[1.5,2]]            (decay BEFORE the contraction)
    //   kv_mem[j] = sum_d S[d][j]*k[d] = S[1][j] = [1.5, 2]
    //   delta = 0.25*([10,20]-[1.5,2]) = [2.125, 4.5]
    //   S_new = [[0.75,1],[1.5+2.125, 2+4.5]] = [[0.75,1],[3.625,6.5]]
    //   out[j] = S_new[0][j]*1 + S_new[1][j]*0 = [0.75, 1]
    // (Contracting against the UNdecayed state would give kv_mem=[3,4] and a
    // different delta/out -- this step pins the decay-first order.)
    DeltaState st;  // empty: kernel must zero-initialize
    const float q1[2] = {1.f, 1.f}, k1[2] = {1.f, 2.f}, v1[2] = {3.f, 4.f};
    const float beta1[1] = {0.5f}, decay1[1] = {0.f};
    float out[2] = {};
    gated_delta_step(st, q1, k1, v1, beta1, decay1, out, 1, 2, 2);
    CHECK(near(out[0], 4.5f) && near(out[1], 6.f), "gated_delta step1 out");
    CHECK(st.s.size() == 4 && near(st.s[0], 1.5f) && near(st.s[1], 2.f) &&
              near(st.s[2], 3.f) && near(st.s[3], 4.f),
          "gated_delta step1 state");

    const float q2[2] = {1.f, 0.f}, k2[2] = {0.f, 1.f}, v2[2] = {10.f, 20.f};
    const float beta2[1] = {0.25f};
    const float decay2[1] = {(float) std::log(0.5)};
    gated_delta_step(st, q2, k2, v2, beta2, decay2, out, 1, 2, 2);
    CHECK(near(out[0], 0.75f) && near(out[1], 1.f), "gated_delta step2 out (decay-first)");
    CHECK(near(st.s[0], 0.75f) && near(st.s[1], 1.f) && near(st.s[2], 3.625f) &&
              near(st.s[3], 6.5f),
          "gated_delta step2 state");
}

// ------------------------------------------------------------- causal conv
static void test_causal_conv() {
    // channels=2, kernel=4. hist[ch] oldest first (3 entries), w[ch][tap],
    // tap 0 reads the oldest history entry, x enters at the last tap.
    //   hist = ch0:[1,2,3], ch1:[0,-1,1]
    //   w    = ch0:[0.5,-1,2,0.25], ch1:[1,1,1,1];  bias=[0.75,-0.5]
    // Step A, x=[4,-2]:
    //   out0 = 0.75 + 0.5*1 -1*2 +2*3 +0.25*4 = 0.75+0.5-2+6+1 = 6.25
    //   out1 = -0.5 + 1*0 +1*(-1) +1*1 +1*(-2) = -2.5
    //   hist -> ch0:[2,3,4], ch1:[-1,1,-2]
    // Step B, x=[0,10]:
    //   out0 = 0.75 + 0.5*2 -1*3 +2*4 +0.25*0 = 0.75+1-3+8 = 6.75
    //   out1 = -0.5 + 1*(-1) +1*1 +1*(-2) +1*10 = 7.5
    //   hist -> ch0:[3,4,0], ch1:[1,-2,10]
    // (No SiLU in the kernel: the caller applies it.)
    float hist[2 * 3] = {1.f, 2.f, 3.f, 0.f, -1.f, 1.f};
    const float w[2 * 4] = {0.5f, -1.f, 2.f, 0.25f, 1.f, 1.f, 1.f, 1.f};
    const float bias[2] = {0.75f, -0.5f};
    float out[2] = {};

    const float xa[2] = {4.f, -2.f};
    causal_conv1d_step(xa, w, bias, hist, out, 2, 4);
    CHECK(near(out[0], 6.25f) && near(out[1], -2.5f), "conv step A out");
    CHECK(near(hist[0], 2.f) && near(hist[1], 3.f) && near(hist[2], 4.f) &&
              near(hist[3], -1.f) && near(hist[4], 1.f) && near(hist[5], -2.f),
          "conv step A hist");

    const float xb[2] = {0.f, 10.f};
    causal_conv1d_step(xb, w, bias, hist, out, 2, 4);
    CHECK(near(out[0], 6.75f) && near(out[1], 7.5f), "conv step B out");
    CHECK(near(hist[0], 3.f) && near(hist[1], 4.f) && near(hist[2], 0.f) &&
              near(hist[3], 1.f) && near(hist[4], -2.f) && near(hist[5], 10.f),
          "conv step B hist");

    // kernel=1 edge: no history at all; bias==nullptr must be tolerated.
    {
        float h1[1] = {123.f};  // must be left untouched
        const float w1[1] = {2.f};
        const float x1[1] = {3.f};
        float o1[1] = {};
        causal_conv1d_step(x1, w1, nullptr, h1, o1, 1, 1);
        CHECK(near(o1[0], 6.f) && near(h1[0], 123.f), "conv kernel=1, null bias");
    }
}

// ---------------------------------------------------------------------- rope
static void test_rope() {
    RopeSpec spec;  // dim=64, sections {11,11,10,0}, freq_base=1e7
    // pos=0 is the identity (angle 0 for every pair).
    {
        std::vector<float> q(64), k(64);
        for (int i = 0; i < 64; ++i) { q[i] = 0.1f * (float) (i - 32); k[i] = -q[i]; }
        const std::vector<float> q0 = q, k0 = k;
        rope_apply(q.data(), k.data(), 0, 1, 1, spec);
        bool same = true;
        for (int i = 0; i < 64; ++i) same = same && q[i] == q0[i] && k[i] == k0[i];
        CHECK(same, "rope pos=0 identity");
    }
    // pos=1, NEOX pair i=1 couples dims 1 and 1+32=33 (NOT adjacent 2).
    // inv = freq_base^(-2*1/64) = 1e7^(-1/32); ang = 1*inv.
    // With q[1]=2, q[33]=3: out[1] = 2c-3s, out[33] = 2s+3c.
    {
        std::vector<float> q(64, 0.f), k(64, 0.f);
        q[1] = 2.f; q[33] = 3.f;
        k[1] = 1.f;  // k[33] = 0 -> out_k[33] = sin(ang), out_k[1] = cos(ang)
        rope_apply(q.data(), k.data(), 1, 1, 1, spec);
        const double inv = std::pow(1e7, -2.0 / 64.0);
        const double c = std::cos(inv), s = std::sin(inv);
        CHECK(near(q[1], (float) (2.0 * c - 3.0 * s)), "rope pos=1 pair1 lo");
        CHECK(near(q[33], (float) (2.0 * s + 3.0 * c)), "rope pos=1 pair1 hi");
        CHECK(near(k[1], (float) c) && near(k[33], (float) s), "rope pos=1 k pair1");
        // NEOX structure: dim 2 belongs to pair 2 (couples with 34), so an
        // input nonzero only at dim 33 must not move dim 2.
        CHECK(q[2] == 0.f && q[34] == 0.f, "rope NEOX pairing (dim2 untouched)");
    }
    // Multi-head stride: second q row rotates with the same angle.
    {
        std::vector<float> q(2 * 64, 0.f), k(64, 0.f);
        q[64 + 0] = 1.f;  // pair 0 in head 1: ang = pos*1 = 1 rad
        rope_apply(q.data(), k.data(), 1, 2, 1, spec);
        CHECK(near(q[64 + 0], (float) std::cos(1.0)) &&
                  near(q[64 + 32], (float) std::sin(1.0)),
              "rope head stride / pair0 angle");
    }
}

int main() {
    test_rms_norm();
    test_elementwise();
    test_softmax();
    test_matvec_f32();
    test_matvec_q8_0();
    test_gated_delta();
    test_causal_conv();
    test_rope();
    std::printf("%d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
