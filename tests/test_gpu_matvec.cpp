// GPU matvec checks (only meaningful in the USE_CUDA build; in the CPU
// build this exercises the CPU path and should also pass). Compares
// kernels::matvec against dequantize-then-dot on pseudo-random blocks with
// shapes large enough to cross the GPU dispatch threshold.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sm89/dequant.hpp"
#include "sm89/kernels.hpp"

static int failures = 0;
static int checks = 0;
#define CHECK(cond, msg)                                        \
    do {                                                        \
        ++checks;                                               \
        if (!(cond)) {                                          \
            ++failures;                                         \
            std::printf("FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); \
        }                                                       \
    } while (0)

static uint32_t lcg = 999331u;
static uint8_t rnd8() {
    lcg = lcg * 1664525u + 1013904223u;
    return (uint8_t)(lcg >> 24);
}

static void check_type(uint32_t type, int64_t rows, int64_t cols, size_t row_bytes,
                       const char* name) {
    std::vector<uint8_t> w((size_t)rows * row_bytes);
    for (auto& b : w) b = rnd8();
    // Pin block scales to sane values (0.5 etc.) per type.
    for (int64_t r = 0; r < rows; ++r) {
        uint8_t* row = w.data() + (size_t)r * row_bytes;
        if (type == 8) {
            for (int64_t b = 0; b < cols / 32; ++b) {
                uint16_t d = 0x3800;  // 0.5
                std::memcpy(row + b * 34, &d, 2);
            }
        } else if (type == 23) {
            for (int64_t b = 0; b < cols / 256; ++b) {
                uint16_t d = 0x3400;  // 0.125
                std::memcpy(row + b * 136, &d, 2);
            }
        } else if (type == 13) {
            for (int64_t b = 0; b < cols / 256; ++b) {
                uint16_t d = 0x3800, mn = 0x3400;
                std::memcpy(row + b * 176, &d, 2);
                std::memcpy(row + b * 176 + 2, &mn, 2);
            }
        } else if (type == 14) {
            for (int64_t b = 0; b < cols / 256; ++b) {
                uint16_t d = 0x3800;
                std::memcpy(row + b * 210 + 208, &d, 2);
                for (int i = 0; i < 16; ++i) {
                    int8_t* sc = (int8_t*)(row + b * 210 + 192 + i);
                    *sc = (int8_t)(((int)*sc % 8 + 8) % 8 - 4);
                }
            }
        }
    }
    std::vector<float> x((size_t)cols);
    for (int64_t i = 0; i < cols; ++i) x[(size_t)i] = (float)(((i * 37) % 101) - 50) / 25.0f;
    std::vector<float> y((size_t)rows);
    sm89::kernels::matvec(w.data(), type, rows, cols, x.data(), y.data());

    double worst = 0.0;
    int64_t worst_r = -1;
    for (int64_t r = 0; r < rows; ++r) {
        std::vector<float> refrow((size_t)cols);
        sm89::dequantize_row(w.data() + (size_t)r * row_bytes, type, cols, refrow.data());
        double e = 0, a = 0;
        for (int64_t i = 0; i < cols; ++i) {
            e += (double)refrow[(size_t)i] * (double)x[(size_t)i];
            a += std::fabs((double)refrow[(size_t)i] * (double)x[(size_t)i]);
        }
        const double tol = 1e-3 * (1.0 + a);
        const double d = std::fabs((double)y[(size_t)r] - e);
        if (d > worst) { worst = d; worst_r = r; }
        if (d > tol) {
            std::printf("%s row%lld got=%.9g expected=%.9g tol=%.3g\n", name,
                        (long long)r, y[(size_t)r], e, tol);
            CHECK(false, name);
            return;
        }
    }
    std::printf("%s: rows=%lld cols=%lld worst_abs_err=%.3g (row %lld) OK\n", name,
                (long long)rows, (long long)cols, worst, (long long)worst_r);
    CHECK(true, name);
}

static void check_batch(uint32_t type, int64_t rows, int64_t cols, size_t row_bytes,
                        int64_t n_batch, const char* name) {
    std::vector<uint8_t> w((size_t)rows * row_bytes);
    for (auto& b : w) b = rnd8();
    for (int64_t r = 0; r < rows; ++r) {
        uint8_t* row = w.data() + (size_t)r * row_bytes;
        if (type == 8) {
            for (int64_t b = 0; b < cols / 32; ++b) {
                uint16_t d = 0x3800;
                std::memcpy(row + b * 34, &d, 2);
            }
        } else if (type == 14) {
            for (int64_t b = 0; b < cols / 256; ++b) {
                uint16_t d = 0x3800;
                std::memcpy(row + b * 210 + 208, &d, 2);
                for (int i = 0; i < 16; ++i) {
                    int8_t* sc = (int8_t*)(row + b * 210 + 192 + i);
                    *sc = (int8_t)(((int)*sc % 8 + 8) % 8 - 4);
                }
            }
        }
    }
    std::vector<float> X((size_t)n_batch * (size_t)cols);
    for (size_t i = 0; i < X.size(); ++i) X[i] = (float)(((int)i * 53) % 89 - 44) / 17.0f;
    std::vector<float> Y((size_t)n_batch * (size_t)rows);
    sm89::kernels::matvec_batch(w.data(), type, rows, cols, X.data(), n_batch, Y.data());
    double worst = 0.0;
    for (int64_t b = 0; b < n_batch; ++b) {
        for (int64_t r = 0; r < rows; ++r) {
            std::vector<float> refrow((size_t)cols);
            sm89::dequantize_row(w.data() + (size_t)r * row_bytes, type, cols, refrow.data());
            double e = 0, a = 0;
            for (int64_t i = 0; i < cols; ++i) {
                e += (double)refrow[(size_t)i] * (double)X[(size_t)b * cols + i];
                a += std::fabs((double)refrow[(size_t)i] * (double)X[(size_t)b * cols + i]);
            }
            const double tol = 1e-3 * (1.0 + a);
            const double d = std::fabs((double)Y[(size_t)b * rows + r] - e);
            if (d > worst) worst = d;
            if (d > tol) {
                std::printf("%s b%lld row%lld got=%.9g exp=%.9g tol=%.3g\n", name,
                            (long long)b, (long long)r, Y[(size_t)b * rows + r], e, tol);
                CHECK(false, name);
                return;
            }
        }
    }
    std::printf("%s: B=%lld worst_abs_err=%.3g OK\n", name, (long long)n_batch, worst);
    CHECK(true, name);
}

static void check_grouped(uint32_t type, int64_t rows_per, int64_t cols, size_t row_bytes,
                          const char* name) {
    const int64_t n_exp = 4;
    const int64_t total_rows = n_exp * rows_per;
    const uint64_t stride = (uint64_t) rows_per * row_bytes;
    std::vector<uint8_t> w((size_t) n_exp * stride);
    for (auto& b : w) b = rnd8();
    const int64_t per_block = (type == 12 ? 144 : type == 13 ? 176 : 136);
    for (int64_t r = 0; r < n_exp * rows_per; ++r) {
        uint8_t* row = w.data() + (size_t) r * row_bytes;
        for (int64_t b = 0; b < cols / 256; ++b) {
            uint16_t d = 0x3800, mn = 0x3400;
            std::memcpy(row + b * per_block, &d, 2);
            if (type == 12 || type == 13) std::memcpy(row + b * per_block + 2, &mn, 2);
        }
    }
    std::vector<float> x((size_t) cols);
    for (int64_t i = 0; i < cols; ++i) x[(size_t) i] = (float)(((i * 37) % 101) - 50) / 25.0f;
    std::vector<float> y((size_t) total_rows);
    const int32_t ids[4] = {2, 0, 3, 1};
    sm89::kernels::experts_matvec(type, w.data(), stride, ids, n_exp, rows_per, cols, x.data(), 0,
                                  y.data());
    double worst = 0.0;
    for (int64_t e = 0; e < n_exp; ++e) {
        for (int64_t r = 0; r < rows_per; ++r) {
            std::vector<float> refrow((size_t) cols);
            sm89::dequantize_row(w.data() + (size_t) ids[e] * stride + (size_t) r * row_bytes, type,
                                 cols, refrow.data());
            double expv = 0, a = 0;
            for (int64_t i = 0; i < cols; ++i) {
                expv += (double) refrow[(size_t) i] * (double) x[(size_t) i];
                a += std::fabs((double) refrow[(size_t) i] * (double) x[(size_t) i]);
            }
            const double got = y[(size_t) e * rows_per + r];
            const double d = std::fabs(got - expv);
            if (d > worst) worst = d;
            if (d > 1e-3 * (1.0 + a)) {
                std::printf("%s e%lld row%lld got=%.9g exp=%.9g\n", name, (long long) e,
                            (long long) r, got, expv);
                CHECK(false, name);
                return;
            }
        }
    }
    std::printf("%s: worst_abs_err=%.3g OK\n", name, worst);
    CHECK(true, name);
}

int main() {
    setenv("SM89_GPU_EXPERTS_UPLOAD", "1", 1);
    // Shapes cross the 1M-MAC GPU dispatch threshold.
    check_type(8, 64, 2048, 34 * 64, "Q8_0 gpu matvec");
    check_type(8, 260, 8192, 34 * 256, "Q8_0 tall gpu matvec");
    check_type(14, 64, 2048, 210 * 8, "Q6_K gpu matvec");
    check_type(14, 1024, 2048, 210 * 8, "Q6_K lm_head-shape gpu matvec");
    check_type(23, 512, 2048, 136 * 8, "IQ4_XS expert-shape gpu matvec");
    check_type(13, 2048, 512, 176 * 2, "Q5_K expert-shape gpu matvec");
    check_batch(8, 64, 2048, 34 * 64, 4, "Q8_0 batch gpu matvec");
    check_batch(8, 260, 8192, 34 * 256, 3, "Q8_0 tall batch gpu matvec");
    check_batch(14, 64, 2048, 210 * 8, 4, "Q6_K batch gpu matvec");
    check_batch(14, 1024, 2048, 210 * 8, 2, "Q6_K lm_head-shape batch gpu matvec");
    check_grouped(12, 64, 2048, 144 * 8, "Q4_K grouped experts");
    check_grouped(13, 2048, 512, 176 * 2, "Q5_K grouped experts");
    check_grouped(23, 512, 2048, 136 * 8, "IQ4_XS grouped experts");
    std::printf("%d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
