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
#include "sm89/gpu.hpp"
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

// GPU gated-delta step vs CPU kernels::gated_delta_step: exact equality
// expected (same d-ascending accumulation order, host-computed decay).
// Skipped (no-op pass) when the GPU path is unavailable.
static void check_delta() {
    using namespace sm89::kernels;
    const int64_t heads = 4, hd = 128, sd = 128;
    std::vector<float> q((size_t) heads * sd), k((size_t) heads * sd), v((size_t) heads * hd);
    std::vector<float> beta((size_t) heads), gate((size_t) heads), g((size_t) heads);
    DeltaState ref;
    ref.s.assign((size_t) heads * sd * hd, 0.0f);
    auto frand = [](int i) { return (float)(((i * 2654435761u) >> 8) % 1000) / 1000.0f - 0.5f; };
    for (size_t i = 0; i < q.size(); ++i) q[i] = frand((int) i + 1);
    for (size_t i = 0; i < k.size(); ++i) k[i] = frand((int) i + 777);
    for (size_t i = 0; i < v.size(); ++i) v[i] = frand((int) i + 31337);
    for (size_t i = 0; i < ref.s.size(); ++i) ref.s[i] = frand((int) i + 999) * 0.1f;
    for (int64_t h = 0; h < heads; ++h) {
        beta[(size_t) h] = 0.2f + 0.15f * (float) h;
        gate[(size_t) h] = -0.3f - 0.1f * (float) h;
        g[(size_t) h] = std::exp(gate[(size_t) h]);
    }
    std::vector<float> out_ref((size_t) heads * hd), out_gpu((size_t) heads * hd);
    std::vector<float> init = ref.s;
    bool gpu_ok = true;
    for (int step = 0; step < 2; ++step) {
        gated_delta_step(ref, q.data(), k.data(), v.data(), beta.data(), gate.data(),
                         out_ref.data(), heads, hd, sd);
        const float* initp = (step == 0) ? init.data() : nullptr;
        // After step 0 the device state is authoritative; pass nullptr and
        // rely on sm89_gpu_delta_step not re-uploading (ptr non-null state).
        if (step == 1) {
            // Ensure device holds ref state from step 0: it does (same layer).
            initp = nullptr;
        }
        gpu_ok = sm89_gpu_delta_step(3, initp, q.data(), k.data(), v.data(),
                                     beta.data(), g.data(), out_gpu.data(), heads,
                                     hd, sd) &&
                 gpu_ok;
        if (!gpu_ok) break;
        double worst = 0.0;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            const double d = std::fabs((double) out_ref[i] - (double) out_gpu[i]);
            if (d > worst) worst = d;
        }
        std::vector<float> dev_state(ref.s.size());
        sm89_gpu_ssm_to_host(3, dev_state.data(), (int64_t) dev_state.size());
        double worst_s = 0.0;
        for (size_t i = 0; i < ref.s.size(); ++i) {
            const double d = std::fabs((double) ref.s[i] - (double) dev_state[i]);
            if (d > worst_s) worst_s = d;
        }
        std::printf("delta step%d: out_maxdiff=%.3g state_maxdiff=%.3g\n", step, worst, worst_s);
        CHECK(worst == 0.0 && worst_s == 0.0, "gpu delta bit-identical");
        if (worst != 0.0 || worst_s != 0.0) return;
    }
    sm89_gpu_ssm_invalidate(3);
    if (!gpu_ok) std::printf("delta: GPU path unavailable, skipped\n");
    CHECK(true, "gpu delta available-or-skipped");
}

// Basalt MMVQ row-invariance: a B=4 multi-column call must be bitwise
// equal to B=1 calls per column (exact layout). Requires SM89_MMVQ=1
// (set here); without GPU it compares CPU batch vs CPU single (also equal).
static void check_mmvq_invariance(uint32_t type, int64_t rows, int64_t cols, size_t row_bytes,
                                  const char* label) {
    std::vector<uint8_t> w((size_t) rows * row_bytes);
    for (auto& b : w) b = rnd8();
    for (int64_t r = 0; r < rows; ++r) {
        uint8_t* row = w.data() + (size_t) r * row_bytes;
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
                    int8_t* sc = (int8_t*) (row + b * 210 + 192 + i);
                    *sc = (int8_t) (((int) *sc % 8 + 8) % 8 - 4);
                }
            }
        } else if (type == 23) {
            for (int64_t b = 0; b < cols / 256; ++b) {
                uint16_t d = 0x3800;
                std::memcpy(row + b * 136, &d, 2);
                uint16_t sh = 0;
                std::memcpy(row + b * 136 + 2, &sh, 2);
                for (int i = 0; i < 4; ++i) row[b * 136 + 4 + i] = 0x22;
            }
        }
    }
    const int64_t B = 4;
    std::vector<float> X((size_t) B * (size_t) cols);
    for (size_t i = 0; i < X.size(); ++i) X[i] = (float) (((int) i * 53) % 89 - 44) / 17.0f;
    std::vector<float> YB((size_t) B * (size_t) rows);
    sm89::kernels::matvec_batch(w.data(), type, rows, cols, X.data(), B, YB.data());
    bool ok = true;
    for (int64_t j = 0; j < B; ++j) {
        std::vector<float> Y1((size_t) rows);
        sm89::kernels::matvec_batch(w.data(), type, rows, cols, X.data() + (size_t) j * cols, 1,
                                    Y1.data());
        if (std::memcmp(YB.data() + (size_t) j * rows, Y1.data(),
                        (size_t) rows * sizeof(float)) != 0) {
            for (int64_t r = 0; r < rows; ++r) {
                if (YB[(size_t) j * rows + r] != Y1[(size_t) r]) {
                    std::printf("mmvq invariance col%lld row%lld multi=%.9g single=%.9g\n",
                                (long long) j, (long long) r, YB[(size_t) j * rows + r],
                                Y1[(size_t) r]);
                    break;
                }
            }
            ok = false;
            break;
        }
    }
    std::printf("MMVQ %s row-invariance B=4 vs B=1: %s\n", label, ok ? "OK" : "FAIL");
    CHECK(ok, label);
}

// Fused GPU SSM prep vs CPU reference (conv+SiLU+L2+expand): hist must
// match bitwise (raw input copies); qexp/kexp/v within float tolerance
// (expf + tree reduction differ from CPU exp/sequential sums by ulps).
static void check_ssm_prep() {
    using namespace sm89::kernels;
    const int64_t B = 8, state = 128, ssm_k = 16, ssm_v = 32;
    const int64_t qk = state * ssm_k, v_elems = ssm_v * state;
    const int64_t channels = 2 * qk + v_elems, ld = channels + 4096;
    const float eps = 1e-6f;
    auto frand = [](int i) { return (float) (((i * 2654435761u) >> 8) % 1000) / 500.0f - 1.0f; };
    std::vector<float> qkv((size_t) B * ld), convw((size_t) channels * 4);
    std::vector<float> hist((size_t) channels * 3);
    for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = frand((int) i + 3);
    for (size_t i = 0; i < convw.size(); ++i) convw[i] = frand((int) i + 555) * 0.25f;
    for (size_t i = 0; i < hist.size(); ++i) hist[i] = frand((int) i + 901) * 0.5f;
    // CPU reference.
    std::vector<float> hist_ref = hist;
    std::vector<float> qe_ref((size_t) B * v_elems), ke_ref((size_t) B * v_elems),
        v_ref((size_t) B * v_elems), co((size_t) channels);
    const float qscale = 1.0f / std::sqrt((float) state);
    for (int64_t b = 0; b < B; ++b) {
        causal_conv1d_step(qkv.data() + (size_t) b * ld, convw.data(), nullptr,
                           hist_ref.data(), co.data(), channels, 4);
        for (auto& v : co) v = v / (1.0f + std::exp(-v));
        auto l2 = [&](float* seg) {
            for (int64_t r = 0; r < ssm_k; ++r) {
                double ss = 0.0;
                for (int64_t i = 0; i < state; ++i) {
                    const double x = seg[(size_t) r * state + i];
                    ss += x * x;
                }
                const float inv = (float) (1.0 / std::sqrt(ss + (double) eps));
                for (int64_t i = 0; i < state; ++i) seg[(size_t) r * state + i] *= inv;
            }
        };
        l2(co.data());
        l2(co.data() + qk);
        for (int64_t h = 0; h < ssm_v; ++h) {
            const int64_t kh = h % ssm_k;
            for (int64_t i = 0; i < state; ++i) {
                qe_ref[((size_t) b * ssm_v + h) * state + i] =
                    co[(size_t) kh * state + i] * qscale;
                ke_ref[((size_t) b * ssm_v + h) * state + i] =
                    co[(size_t) qk + kh * state + i];
            }
        }
        std::memcpy(v_ref.data() + (size_t) b * v_elems, co.data() + 2 * qk,
                    (size_t) v_elems * sizeof(float));
    }
    // GPU path on a copy of hist (in/out).
    std::vector<float> hist_gpu = hist, qe((size_t) B * v_elems), ke((size_t) B * v_elems),
        vv((size_t) B * v_elems);
    const bool ok = sm89_gpu_ssm_prep(qkv.data(), B, channels, ld, convw.data(),
                                      hist_gpu.data(), qe.data(), ke.data(), vv.data(),
                                      ssm_k, ssm_v, state, eps);
    if (!ok) {
        std::printf("ssm_prep: GPU path unavailable, skipped\n");
        CHECK(true, "gpu ssm_prep available-or-skipped");
        return;
    }
    auto worst = [](const std::vector<float>& a, const std::vector<float>& b) {
        double w = 0.0;
        for (size_t i = 0; i < a.size(); ++i)
            w = std::max(w, (double) std::fabs(a[i] - b[i]));
        return w;
    };
    const double wq = worst(qe, qe_ref), wk = worst(ke, ke_ref), wv = worst(vv, v_ref);
    const bool hist_exact =
        std::memcmp(hist_gpu.data(), hist_ref.data(), hist.size() * sizeof(float)) == 0;
    std::printf("ssm_prep: qexp_maxdiff=%.3g kexp_maxdiff=%.3g v_maxdiff=%.3g hist_exact=%d\n",
                wq, wk, wv, (int) hist_exact);
    CHECK(hist_exact, "gpu ssm_prep hist bitwise");
    CHECK(wq < 1e-4 && wk < 1e-4 && wv < 1e-4, "gpu ssm_prep outputs within tol");
}

// GPU attention vs CPU reference on identical Q8_0 KV blocks (scale
// 0.5, random int8 payloads): isolates the kernel from host quantize.
static void check_attention() {
    const int64_t B = 3, NH = 16, NKV = 2, HD = 256, width = 6;
    const int64_t counts[3] = {5, 3, 6};
    auto frand = [](int i) { return (float) (((i * 2654435761u) >> 8) % 1000) / 250.0f - 2.0f; };
    std::vector<float> Q((size_t) B * NH * HD);
    for (size_t i = 0; i < Q.size(); ++i) Q[i] = frand((int) i + 11);
    const int64_t ncells = 8, nblk = NKV * (HD / 32), BKB = 34;
    std::vector<uint8_t> KQ((size_t) ncells * nblk * BKB), VQ((size_t) ncells * nblk * BKB);
    uint16_t half05 = 0x3800;
    for (size_t c = 0; c < (size_t) ncells * (size_t) nblk; ++c) {
        std::memcpy(KQ.data() + c * BKB, &half05, 2);
        std::memcpy(VQ.data() + c * BKB, &half05, 2);
        for (int i = 0; i < 32; ++i) {
            KQ[c * BKB + 2 + i] = (uint8_t) (int8_t) (((int) (c * 7 + i * 13) % 61) - 30);
            VQ[c * BKB + 2 + i] = (uint8_t) (int8_t) (((int) (c * 11 + i * 7) % 53) - 26);
        }
    }
    auto deq = [](const uint8_t* blk, int i) {
        return 0.5f * (float) ((const int8_t*) blk)[2 + (i & 31)];
    };
    std::vector<int32_t> sel((size_t) B * width), cnts((size_t) B);
    int32_t sels[3][6] = {{0, 1, 2, 3, 4, 0}, {2, 0, 5, 0, 0, 0}, {7, 5, 3, 1, 0, 6}};
    for (int64_t b = 0; b < B; ++b) {
        cnts[(size_t) b] = (int32_t) counts[b];
        for (int64_t j = 0; j < width; ++j) sel[(size_t) b * width + j] = sels[b][j];
    }
    // Layer slot 9 (fresh in this process).
    if (!sm89_gpu_kv_upload(9, 0, KQ.data(), VQ.data(), ncells, NKV, HD)) {
        std::printf("attention: kv upload unavailable, skipped\n");
        CHECK(true, "gpu attention available-or-skipped");
        return;
    }
    std::vector<float> out_gpu((size_t) B * NH * HD, 0.0f);
    const bool ok = sm89_gpu_attention(9, Q.data(), B, NH, NKV, HD, sel.data(), cnts.data(),
                                       width, out_gpu.data());
    if (!ok) {
        std::printf("attention: GPU path unavailable, skipped\n");
        CHECK(true, "gpu attention available-or-skipped");
        return;
    }
    const float scale = 1.0f / std::sqrt((float) HD);
    double worst = 0.0;
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < NH; ++h) {
            const int64_t kvh = h / (NH / NKV);
            const float* qh = Q.data() + ((size_t) b * NH + h) * HD;
            std::vector<float> sc((size_t) counts[b]);
            float mx = -1e30f;
            for (int64_t j = 0; j < counts[b]; ++j) {
                const int cell = sels[b][j];
                const uint8_t* krow = KQ.data() + (((size_t) cell * NKV + kvh) * (HD / 32)) * BKB;
                float d = 0.0f;
                for (int64_t i = 0; i < HD; ++i) d += qh[i] * deq(krow + (i / 32) * BKB, (int) i);
                sc[(size_t) j] = d * scale;
                mx = std::max(mx, sc[(size_t) j]);
            }
            double sum = 0.0;
            for (auto& s : sc) { s = std::exp(s - mx); sum += s; }
            for (int64_t i = 0; i < HD; ++i) {
                double acc = 0.0;
                for (int64_t j = 0; j < counts[b]; ++j) {
                    const int cell = sels[b][j];
                    const uint8_t* vrow = VQ.data() + (((size_t) cell * NKV + kvh) * (HD / 32)) * BKB;
                    acc += (sc[(size_t) j] / sum) * deq(vrow + (i / 32) * BKB, (int) i);
                }
                const double dff = std::fabs(acc - out_gpu[((size_t) b * NH + h) * HD + i]);
                if (dff > worst) worst = dff;
            }
        }
    }
    std::printf("attention: worst_abs_err=%.3g\n", worst);
    CHECK(worst < 1e-3, "gpu attention vs cpu dequant reference");
}

int main() {
    setenv("SM89_GPU_EXPERTS_UPLOAD", "1", 1);
    // B=1 reference calls must reach the GPU impl (matvec single gate
    // excludes type 23 by default) for the MMVQ invariance comparison.
    setenv("SM89_GPU_EXPERTS_SINGLE", "1", 1);
    setenv("SM89_MMVQ", "1", 1);
    // Shapes cross the 1M-MAC GPU dispatch threshold.
    check_type(8, 64, 2048, 34 * 64, "Q8_0 gpu matvec");
    check_type(8, 260, 8192, 34 * 256, "Q8_0 tall gpu matvec");
    check_type(14, 64, 2048, 210 * 8, "Q6_K gpu matvec");
    check_type(14, 1024, 2048, 210 * 8, "Q6_K lm_head-shape gpu matvec");
    check_type(23, 512, 2048, 136 * 8, "IQ4_XS expert-shape gpu matvec");
    check_type(13, 2048, 512, 176 * 2, "Q5_K expert-shape gpu matvec");
    check_batch(8, 64, 2048, 34 * 64, 4, "Q8_0 batch gpu matvec");
    setenv("SM89_MMVQ_B1", "1", 1);
    check_mmvq_invariance(8, 512, 2048, 34 * 64, "Q8_0 mmvq row invariance");
    check_mmvq_invariance(14, 512, 2048, 210 * 8, "Q6_K mmvq row invariance");
    check_mmvq_invariance(23, 512, 2048, 136 * 8, "IQ4_XS mmvq row invariance");
    setenv("SM89_MMVQ_B1", "0", 1);
    check_batch(8, 260, 8192, 34 * 256, 3, "Q8_0 tall batch gpu matvec");
    check_batch(14, 64, 2048, 210 * 8, 4, "Q6_K batch gpu matvec");
    check_batch(14, 1024, 2048, 210 * 8, 2, "Q6_K lm_head-shape batch gpu matvec");
    check_grouped(12, 64, 2048, 144 * 8, "Q4_K grouped experts");
    check_grouped(13, 2048, 512, 176 * 2, "Q5_K grouped experts");
    check_grouped(23, 512, 2048, 136 * 8, "IQ4_XS grouped experts");
    setenv("SM89_LMHEAD_DP4A", "1", 1);
    check_batch(14, 8192, 2048, 210 * 8, 1, "Q6_K tall dp4a matvec");
    setenv("SM89_LMHEAD_DP4A", "0", 1);
    check_delta();
    check_ssm_prep();
    check_attention();
    std::printf("%d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
