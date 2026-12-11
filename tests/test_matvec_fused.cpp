// Fused quantized matvec checks: kernels::matvec (fused dot, parallel)
// against the independent dequantize-then-dot path and analytic expectations.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "sm89/dequant.hpp"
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

static bool near(float a, float b, float tol) { return std::fabs(a - b) <= tol; }

static std::vector<float> make_x(int64_t n) {
    std::vector<float> x((size_t) n);
    for (int64_t i = 0; i < n; ++i) x[(size_t) i] = (float) (((i * 37) % 101) - 50) / 25.0f;
    return x;
}

// One Q4_K block: d=1, dmin=0.5, scales encode sc=2/m=1, nibbles all 8 -> 15.5/elem.
static void fill_q4k_block(uint8_t* blk, uint16_t d_bits, uint16_t dmin_bits, uint8_t sc, uint8_t m,
                           uint8_t qbyte) {
    std::memset(blk, 0, 144);
    std::memcpy(blk + 0, &d_bits, 2);
    std::memcpy(blk + 2, &dmin_bits, 2);
    uint8_t* s = blk + 4;
    for (int j = 0; j < 4; ++j) { s[j] = sc; s[j + 4] = m; }
    for (int j = 4; j < 8; ++j) s[j + 4] = (sc & 0xF) | ((m & 0xF) << 4);
    std::memset(blk + 16, qbyte, 128);
}

int main() {
    // Q4_K: 3 rows x 256 cols. Row0: const 15.5. Row1: d=0.5, dmin=0, sc=1, m=0, qs 0x21.
    std::vector<uint8_t> w4(3 * 144);
    fill_q4k_block(w4.data(), 0x3c00, 0x3800, 2, 1, 0x88);
    fill_q4k_block(w4.data() + 144, 0x3800, 0x0000, 1, 0, 0x21);
    fill_q4k_block(w4.data() + 288, 0x3c00, 0x3800, 2, 1, 0x88);
    auto x = make_x(256);
    std::vector<float> y(3);
    sm89::kernels::matvec(w4.data(), 12, 3, 256, x.data(), y.data());

    float sumx = 0.0f, sumabsx = 0.0f;
    for (float v : x) { sumx += v; sumabsx += std::fabs(v); }
    std::printf("row0 got=%.9g expected=%.9g (sumx=%.9g)\n", y[0], 15.5f * sumx, sumx);
    // Tolerance relative to Σ|terms| (activation quantization error scales with that, not |Σx|).
    CHECK(near(y[0], 15.5f * sumx, 2e-2f * 15.5f * sumabsx), "Q4_K row0 const 15.5 dot");
    // Row1 expectation via the dequant reference (Q4_K layout interleaves
    // low/high per 64-group: 32 lo, 32 hi, ...).
    std::vector<float> ref(256);
    sm89::dequantize_row(w4.data() + 144, 12, 256, ref.data());
    float expect1_ref = 0.0f;
    for (int i = 0; i < 256; ++i) expect1_ref += ref[(size_t) i] * x[(size_t) i];
    std::printf("row1 got=%.9g expected=%.9g\n", y[1], expect1_ref);
    CHECK(near(y[1], expect1_ref, 6e-2f * (1.0f + std::fabs(expect1_ref))), "Q4_K row1 vs dequant reference");
    CHECK(near(y[2], y[0], 0.0f), "Q4_K row2 == row0 (identical rows)");

    // Determinism under parallelism: same output bit-for-bit on rerun.
    std::vector<float> y2(3);
    sm89::kernels::matvec(w4.data(), 12, 3, 256, x.data(), y2.data());
    CHECK(std::memcmp(y.data(), y2.data(), sizeof(float) * 3) == 0, "matvec deterministic");

    // Q5_K: 2 rows x 256. Row pattern from test_gguf (d=1, dmin=0, sc=1, qh=0xFF, qs=0x21):
    // lows 17, highs 18 per 64-group.
    std::vector<uint8_t> w5(2 * 176);
    for (int r = 0; r < 2; ++r) {
        uint8_t* blk = w5.data() + r * 176;
        std::memset(blk, 0, 176);
        uint16_t d = 0x3c00;
        std::memcpy(blk + 0, &d, 2);
        uint8_t* s = blk + 4;
        for (int j = 0; j < 4; ++j) { s[j] = 1; s[j + 4] = 0; }
        for (int j = 4; j < 8; ++j) s[j + 4] = 1;
        std::memset(blk + 16, 0xFF, 32);
        std::memset(blk + 48, 0x21, 128);
    }
    std::vector<float> y5(2);
    sm89::kernels::matvec(w5.data(), 13, 2, 256, x.data(), y5.data());
    float expect5 = 0.0f;
    for (int g = 0; g < 4; ++g)
        for (int i = 0; i < 32; ++i)
            expect5 += 17.0f * x[g * 64 + i] + 18.0f * x[g * 64 + 32 + i];
    std::printf("q5 got=%.9g expected=%.9g\n", y5[0], expect5);
    CHECK(near(y5[0], expect5, 6e-2f * (1.0f + std::fabs(expect5))), "Q5_K fused dot analytic");
    CHECK(near(y5[1], y5[0], 0.0f), "Q5_K row1 == row0");

    // Q6_K + IQ4_XS (float-activation fused dots) vs dequantize-then-dot on
    // pseudo-random blocks (deterministic LCG, moderate scales).
    auto fill_rand = [&](uint8_t* p, size_t n, uint32_t& st) {
        for (size_t i = 0; i < n; ++i) {
            st = st * 1664525u + 1013904223u;
            p[i] = (uint8_t) (st >> 24);
        }
    };
    auto ref_dot = [&](const uint8_t* wrow, uint32_t type, size_t rowbytes, const float* xx, int64_t cols) {
        std::vector<float> r((size_t) cols);
        sm89::dequantize_row(wrow, type, cols, r.data());
        double e = 0.0, a = 0.0;
        for (int64_t i = 0; i < cols; ++i) {
            e += (double) r[(size_t) i] * (double) xx[(size_t) i];
            a += std::fabs((double) r[(size_t) i] * (double) xx[(size_t) i]);
        }
        (void) rowbytes;
        return std::pair<float, float>{(float) e, (float) (1e-3 * (1.0 + a))};
    };

    {
        uint32_t st = 12345u;
        std::vector<uint8_t> w6(2 * 210);
        fill_rand(w6.data(), w6.size(), st);
        for (int r = 0; r < 2; ++r) {
            uint16_t d = 0x3600;  // 0.25
            std::memcpy(w6.data() + r * 210 + 208, &d, 2);
            // keep int8 scales small-ish
            for (int i = 0; i < 16; ++i) {
                int8_t* sc = (int8_t*) (w6.data() + r * 210 + 192 + i);
                *sc = (int8_t) (((*sc) % 8 + 8) % 8 - 4);
            }
        }
        std::vector<float> y6(2);
        sm89::kernels::matvec(w6.data(), 14, 2, 256, x.data(), y6.data());
        auto [e6, tol6] = ref_dot(w6.data(), 14, 210, x.data(), 256);
        std::printf("q6 got=%.9g expected=%.9g tol=%.3g\n", y6[0], e6, tol6);
        CHECK(near(y6[0], e6, tol6), "Q6_K fused dot vs dequant reference");
    }
    {
        uint32_t st = 6789u;
        std::vector<uint8_t> wi(2 * 136);
        fill_rand(wi.data(), wi.size(), st);
        for (int r = 0; r < 2; ++r) {
            uint16_t d = 0x3400;  // 0.125
            std::memcpy(wi.data() + r * 136 + 0, &d, 2);
        }
        std::vector<float> yi(2);
        sm89::kernels::matvec(wi.data(), 23, 2, 256, x.data(), yi.data());
        auto [ei, toli] = ref_dot(wi.data(), 23, 136, x.data(), 256);
        std::printf("iq4xs got=%.9g expected=%.9g tol=%.3g\n", yi[0], ei, toli);
        CHECK(near(yi[0], ei, toli), "IQ4_XS fused dot vs dequant reference");
    }

    std::printf("%d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
