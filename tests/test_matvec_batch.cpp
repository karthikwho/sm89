// Batched matvec checks: matvec_batch must reproduce per-element matvec
// results exactly (same per-row dot kernels and summation order).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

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

static uint32_t lcg = 424243u;
static uint8_t rnd8() {
    lcg = lcg * 1664525u + 1013904223u;
    return (uint8_t)(lcg >> 24);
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
        } else if (type == 12) {
            for (int64_t b = 0; b < cols / 256; ++b) {
                uint16_t d = 0x3800, mn = 0x3400;
                std::memcpy(row + b * 144, &d, 2);
                std::memcpy(row + b * 144 + 2, &mn, 2);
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
        } else if (type == 23) {
            for (int64_t b = 0; b < cols / 256; ++b) {
                uint16_t d = 0x3400;
                std::memcpy(row + b * 136, &d, 2);
            }
        }
    }
    std::vector<float> X((size_t)n_batch * (size_t)cols);
    for (size_t i = 0; i < X.size(); ++i)
        X[i] = (float)(((int)i * 37) % 101 - 50) / 25.0f;
    std::vector<float> Yb((size_t)n_batch * (size_t)rows);
    sm89::kernels::matvec_batch(w.data(), type, rows, cols, X.data(), n_batch, Yb.data());
    bool ok = true;
    for (int64_t b = 0; b < n_batch; ++b) {
        std::vector<float> y1((size_t)rows);
        sm89::kernels::matvec(w.data(), type, rows, cols, X.data() + (size_t)b * cols, y1.data());
        if (std::memcmp(Yb.data() + (size_t)b * rows, y1.data(), (size_t)rows * sizeof(float)) != 0)
            ok = false;
    }
    std::printf("%s B=%lld exact=%d\n", name, (long long)n_batch, (int)ok);
    CHECK(ok, name);
}

int main() {
    check_batch(8, 64, 2048, 34 * 64, 4, "Q8_0 batch");
    check_batch(12, 64, 2048, 144 * 8, 4, "Q4_K batch");
    check_batch(13, 64, 512, 176 * 2, 3, "Q5_K batch B=3");
    check_batch(14, 64, 2048, 210 * 8, 5, "Q6_K batch B=5");
    check_batch(23, 64, 2048, 136 * 8, 4, "IQ4_XS batch");
    check_batch(12, 64, 2048, 144 * 8, 1, "Q4_K batch B=1");
    std::printf("%d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
