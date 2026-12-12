#include "sm89/kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#include "sm89/dequant.hpp"
#include "sm89/gpu.hpp"

#ifndef USE_CUDA
// CPU-only build stubs (src/gpu.cu provides the real ones under USE_CUDA).
bool sm89_gpu_matvec(uint32_t, const uint8_t*, int64_t, int64_t, const float*, float*) {
    return false;
}
bool sm89_gpu_matvec_batch(uint32_t, const uint8_t*, int64_t, int64_t, const float*, int64_t,
                           float*) {
    return false;
}
bool sm89_gpu_matvec_multi(const GpuMvEntry*, int64_t, int64_t, const float*) { return false; }
bool sm89_gpu_experts_matvec(uint32_t, const uint8_t*, uint64_t, const int32_t*, int64_t,
                             int64_t, int64_t, const float*, int64_t, float*, bool) {
    return false;
}
bool sm89_gpu_experts_matvec_flat(uint32_t, const uint8_t*, uint64_t, const int32_t*, int64_t,
                                  int64_t, int64_t, int64_t, const float*, int64_t, float*,
                                  bool) {
    return false;
}
bool sm89_gpu_promote_expert(uint32_t, const uint8_t*, uint64_t) { return false; }
bool sm89_gpu_pin_range(const uint8_t*, uint64_t, uint32_t) { return false; }
bool sm89_gpu_kv_upload(int, int64_t, const uint8_t*, const uint8_t*, int64_t, int64_t, int64_t) {
    return false;
}
bool sm89_gpu_expert_resident(const uint8_t*, uint64_t, uint32_t) { return false; }
bool sm89_gpu_experts_launch_resident(uint32_t, const uint8_t*, uint64_t, const int32_t*,
                                      const int32_t*, int64_t, int64_t, int64_t, const float*,
                                      int64_t) {
    return false;
}
void sm89_gpu_experts_split_finish(float*, const int32_t*, int64_t, int64_t) {}
bool sm89_gpu_attention(int, const float*, int64_t, int64_t, int64_t, int64_t, const int32_t*,
                        const int32_t*, int64_t, float*) {
    return false;
}
uint64_t sm89_gpu_resident_bytes() { return 0; }
bool sm89_gpu_delta_step(int, const float*, const float*, const float*, const float*,
                         const float*, const float*, float*, int64_t, int64_t, int64_t) {
    return false;
}
void sm89_gpu_ssm_to_host(int, float*, int64_t) {}
bool sm89_gpu_ssm_seed(int, const float*, int64_t) { return false; }
bool sm89_gpu_delta_batch(int, const float*, const float*, const float*, const float*,
                          const float*, float*, int64_t, int64_t, int64_t, int64_t) {
    return false;
}
bool sm89_gpu_ssm_prep(const float*, int64_t, int64_t, int64_t, const float*, float*,
                       float*, float*, float*, int64_t, int64_t, int64_t, float) {
    return false;
}
void sm89_gpu_ssm_from_host(int, const float*, int64_t) {}
void sm89_gpu_ssm_invalidate(int) {}
bool sm89_gpu_mmq_experts(uint32_t, const uint8_t*, uint64_t, uint32_t,
                          const uint8_t*, uint64_t, uint32_t, const uint8_t*,
                          uint64_t, const int32_t*, int64_t, int64_t, int64_t,
                          int64_t, const float*, float*) {
    return false;
}
bool sm89_gpu_experts_chain_batch(uint32_t, const uint8_t*, uint64_t, uint32_t,
                                  const uint8_t*, uint64_t, uint32_t, const uint8_t*,
                                  uint64_t, const int32_t*, int64_t, int64_t, int64_t,
                                  int64_t, const float*, float*, bool) {
    return false;
}
bool sm89_gpu_shared_chain(uint32_t, const uint8_t*, int64_t, uint32_t,
                           const uint8_t*, int64_t, uint32_t, const uint8_t*,
                           int64_t, const float*, const float*, float*, float*) {
    return false;
}
bool sm89_gpu_experts_chain(uint32_t, const uint8_t*, uint64_t, uint32_t,
                            const uint8_t*, uint64_t, uint32_t, const uint8_t*,
                            uint64_t, const int32_t*, int64_t, int64_t, int64_t,
                            const float*, float*, bool) {
    return false;
}
bool sm89_gpu_router(uint32_t, const uint8_t*, int64_t, int64_t, const float*,
                     int64_t, int32_t*, float*) {
    return false;
}
bool sm89_gpu_hc_read(const float*, uint32_t, const uint8_t*, int64_t,
                      uint32_t, const uint8_t*, int64_t, int64_t, int64_t, int64_t,
                      float*, float*) {
    return false;
}
#endif

namespace sm89::kernels {
namespace {

// ---------------------------------------------------------------------------
// Persistent thread pool for row/head-parallel kernels. Threads are spawned
// once; work is handed out as contiguous chunks over [0, n). Chunking keeps
// per-output-element summation order identical to the serial loops, so
// parallel results are bit-identical to serial ones. Thread count:
// SM89_THREADS env override, else hardware_concurrency - 1 (leave a core
// for the OS/server), minimum 1.
// ---------------------------------------------------------------------------
class Pool {
  public:
    explicit Pool(int nthreads) : nthreads_(nthreads) {
        for (int i = 1; i < nthreads_; ++i) workers_.emplace_back([this, i] { worker_loop(i); });
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_.store(true, std::memory_order_release);
            generation_.fetch_add(1, std::memory_order_release);
        }
        cv_work_.notify_all();
        for (auto& t : workers_) t.join();
    }
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    int threads() const { return nthreads_; }

    // Run fn(begin, end) over a partition of [0, n) across all threads
    // (calling thread takes chunk 0). Blocks until every chunk finished.
    void run(int64_t n, const std::function<void(int64_t, int64_t)>& fn) {
        if (nthreads_ <= 1 || n <= 0) {
            fn(0, n);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            job_ = &fn;
            job_n_ = n;
            remaining_.store(nthreads_, std::memory_order_relaxed);
            next_.store(0, std::memory_order_relaxed);
            block_ = std::max<int64_t>(1, n / (int64_t) (nthreads_ * 16));
            // Bump under the lock: a worker checking the wait predicate under
            // the same lock can then never miss this generation (no lost wakeup).
            generation_.fetch_add(1, std::memory_order_release);
        }
        cv_work_.notify_all();
        // Main thread steals blocks alongside the workers (dynamic grabbing
        // balances the hybrid P/E topology: fast cores simply take more).
        for (;;) {
            const int64_t b = next_.fetch_add(block_, std::memory_order_relaxed);
            if (b >= n) break;
            fn(b, std::min(b + block_, n));
        }
        remaining_.fetch_sub(1, std::memory_order_acq_rel);
        while (remaining_.load(std::memory_order_acquire) > 0) pause_cpu();
    }

  private:
    static void pause_cpu() {
#if defined(__x86_64__) || defined(__i386__)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }
    void bounds(int64_t n, int idx, int64_t& begin, int64_t& end) const {
        const int64_t t = nthreads_;
        const int64_t base = n / t, rem = n % t;
        begin = (int64_t) idx * base + std::min<int64_t>(idx, rem);
        end = begin + base + (idx < rem ? 1 : 0);
    }
    void worker_loop(int idx) {
        uint64_t seen = 0;
        for (;;) {
            // Spin briefly for the next task (token decode issues ~1000 small
            // parallel_for calls back-to-back), then sleep on the CV.
            for (int s = 0; s < 20000; ++s) {
                if (stop_.load(std::memory_order_acquire)) return;
                if (generation_.load(std::memory_order_acquire) != seen) break;
                pause_cpu();
            }
            if (stop_.load(std::memory_order_acquire)) return;
            if (generation_.load(std::memory_order_acquire) == seen) {
                std::unique_lock<std::mutex> lk(m_);
                cv_work_.wait(lk, [&] {
                    return stop_.load(std::memory_order_relaxed) ||
                           generation_.load(std::memory_order_relaxed) != seen;
                });
                if (stop_.load(std::memory_order_acquire)) return;
            }
            seen = generation_.load(std::memory_order_acquire);
            const auto* fn = job_;
            const int64_t n = job_n_;
            (void) idx;
            if (fn != nullptr) {
                for (;;) {
                    const int64_t b = next_.fetch_add(block_, std::memory_order_relaxed);
                    if (b >= n) break;
                    (*fn)(b, std::min(b + block_, n));
                }
            }
            remaining_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    int nthreads_;
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_work_;
    const std::function<void(int64_t, int64_t)>* job_ = nullptr;  // published under m_, read after generation bump
    int64_t job_n_ = 0;
    int64_t block_ = 1;                 // steal block size for the current job
    std::atomic<int64_t> next_{0};      // next unclaimed begin index (work stealing)
    std::atomic<int> remaining_{0};
    std::atomic<uint64_t> generation_{0};
    std::atomic<bool> stop_{false};
};

Pool& pool() {
    static Pool* p = [] {
        int t = 0;
        if (const char* env = std::getenv("SM89_THREADS")) t = std::atoi(env);
        if (t <= 0) {
            // SM89 targets one rig: i7-13650HX = 6 P-cores x HT (12 threads)
            // + 8 E-cores. Measured decode (spec prompt, 140-token diff):
            // T12 9.0 tok/s vs T19 2.4 tok/s — E-core workers destroy the
            // steal-pool balance on small blocks. Default to the P threads.
            const unsigned hc = std::thread::hardware_concurrency();
            t = hc >= 20 ? 12 : (hc > 1 ? (int) hc - 1 : 1);
        }
        return new Pool(t);
    }();
    return *p;
}

// Run fn(begin,end) over [0,n), in parallel when the work is large enough
// for the wake-up cost to pay off.
void parallel_for(int64_t n, int64_t work_elems, const std::function<void(int64_t, int64_t)>& fn) {
    if (n <= 0) return;
    if (pool().threads() <= 1 || work_elems < 262144) {
        fn(0, n);
        return;
    }
    pool().run(n, fn);
}

// --- scalar conversions (same algorithms as dequant.cpp's, local copy) ---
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

float bf16_to_f32(uint16_t h) {
    const uint32_t bits = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

void scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// Fused quantized dot products: never materialize a dequantized row.
// ---- Q8_K activations (llama.cpp vec_dot design): x quantized once per
// matvec into 256-blocks {float d; int8 qs[256]; int16 bsums[16]}, then
// integer dots against the packed weights. bsums are the per-16 sums used
// for the Q4_K/Q5_K min correction terms.
struct BlockQ8K {
    float d = 0.0f;
    int8_t qs[256] = {};
    int16_t bsums[16] = {};
};

void quantize_q8k(const float* x, int64_t n, std::vector<BlockQ8K>& out) {
    const int64_t nb = n / 256;
    out.assign((size_t) nb, BlockQ8K{});
    // Blocks are independent: quantize in parallel (this runs once per
    // matvec, on the calling thread, so serializing here would dominate).
    parallel_for(nb, nb * 256, [&](int64_t b0, int64_t b1) {
        for (int64_t b = b0; b < b1; ++b) {
            const float* xb = x + b * 256;
            BlockQ8K& y = out[(size_t) b];
            float amax = 0.0f, mx = 0.0f;
            for (int j = 0; j < 256; ++j) {
                const float ax = std::fabs(xb[j]);
                if (ax > amax) { amax = ax; mx = xb[j]; }
            }
            if (amax == 0.0f) continue;  // d=0, qs/bsums already zero
            const float iscale = -127.0f / mx;
            for (int j = 0; j < 256; ++j) {
                const float v = iscale * xb[j];
                int iv = (int) (v + (v >= 0.0f ? 0.5f : -0.5f));
                if (iv > 127) iv = 127;
                y.qs[j] = (int8_t) iv;
            }
            for (int k = 0; k < 16; ++k) {
                int s = 0;
                for (int j = 0; j < 16; ++j) s += y.qs[k * 16 + j];
                y.bsums[k] = (int16_t) s;
            }
            y.d = 1.0f / iscale;
        }
    });
}

#if defined(__AVX2__)
float dot_q5_k_q8k_avx2(const uint8_t* w, const BlockQ8K* acts, int64_t n);
float dot_q6_k_avx2(const uint8_t* w, const float* x, int64_t n);
float dot_iq4_xs_avx2(const uint8_t* w, const float* x, int64_t n);
#endif

#if defined(__AVX2__)
#include <immintrin.h>

bool has_avx2() {
    static const bool v = __builtin_cpu_supports("avx2");
    return v;
}
bool has_f16c() {
    static const bool v = __builtin_cpu_supports("f16c");
    return v;
}
bool has_fma() {
    static const bool v = __builtin_cpu_supports("fma");
    return v;
}
inline float f16_fast(uint16_t h) {
    if (has_f16c()) {
        __m128i v = _mm_cvtsi32_si128((int32_t) h);
        return _mm_cvtss_f32(_mm_cvtph_ps(v));
    }
    return f16_to_f32(h);
}
inline float hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtss_f32(s);
}
// AVX2 exp for float32 (Cephes-style range reduction + polynomial, the
// classic public-domain algorithm). Input clamped to [-80, 80] by callers.
inline __m256 exp_ps256(__m256 x) {
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 k = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT);
    __m256 r = _mm256_fnmadd_ps(k, ln2_hi, x);
    r = _mm256_fnmadd_ps(k, ln2_lo, r);
    // y = 1 + r + r^2 * P(r), P = c0 + r*(c1 + r*(c2 + r*(c3 + r*c4)))
    const __m256 c0 = _mm256_set1_ps(1.6666667163e-01f);
    const __m256 c1 = _mm256_set1_ps(-2.7777778450e-03f);
    const __m256 c2 = _mm256_set1_ps(6.6137559770e-05f);
    const __m256 c3 = _mm256_set1_ps(-1.6533902200e-06f);
    const __m256 c4 = _mm256_set1_ps(4.1381367970e-08f);
    __m256 p = _mm256_fmadd_ps(c4, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, c1);
    p = _mm256_fmadd_ps(p, r, c0);
    __m256 y = _mm256_add_ps(r, _mm256_mul_ps(p, _mm256_mul_ps(r, r)));
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    // 2^k
    __m256i ki = _mm256_cvtps_epi32(k);
    __m256i pow2n = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(pow2n));
}

// Convert an epi16x16 vector to 2 float vectors of 8 (low, high halves).
inline void epi16_to_ps2(__m256i v, __m256& lo, __m256& hi) {
    lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(v)));
    hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(v, 1)));
}

inline int32_t hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

float dot_q8_0_q8k_avx2(const uint8_t* w, const BlockQ8K* acts, int64_t n) {
    float acc = 0.0f;
    const int64_t nb = n / 32;
    // Accumulate epi32 partials weighted to float per 32-block into a ps
    // vector across the 8 blocks of a 256 superblock: one hsum per 256.
    for (int64_t sb = 0; sb < nb; sb += 8) {
        const BlockQ8K& A = acts[sb / 8];
        __m256 vacc = _mm256_setzero_ps();
        const bool use_fma = has_fma();
        const int64_t lim = std::min<int64_t>(sb + 8, nb);
        for (int64_t b = sb; b < lim; ++b) {
            const uint8_t* blk = w + (size_t) b * 34;
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float dw = f16_fast(dh);
            const int8_t* wq = (const int8_t*) (blk + 2);
            const int8_t* aq = A.qs + (b % 8) * 32;
            __m256i wl = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) wq));
            __m256i wh = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) (wq + 16)));
            __m256i al = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) aq));
            __m256i ah = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) (aq + 16)));
            __m256i s = _mm256_add_epi32(_mm256_madd_epi16(wl, al), _mm256_madd_epi16(wh, ah));
            const __m256 sp = _mm256_cvtepi32_ps(s);
            const __m256 wvec = _mm256_set1_ps(dw * A.d);
            vacc = use_fma ? _mm256_fmadd_ps(sp, wvec, vacc) : _mm256_add_ps(vacc, _mm256_mul_ps(sp, wvec));
        }
        acc += hsum_ps(vacc);
    }
    return acc;
}

float dot_q4_k_q8k_avx2(const uint8_t* w, const BlockQ8K* acts, int64_t n) {
    // maddubs path (llama.cpp vec_dot style): weights stay epi8 (values
    // 0..15), activations epi8; _mm256_maddubs_epi16 (unsigned x signed ->
    // epi16, max |pair| 2*15*127 fits) then madd_epi16 by ones -> epi32.
    // ~7 vector ops per 32 elems vs ~21 for the epi16-unpack version.
    float acc = 0.0f;
    const int64_t nb = n / 256;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w + (size_t) b * 144;
        uint16_t dh, mh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&mh, blk + 2, 2);
        const float d = f16_fast(dh);
        const float min = f16_fast(mh);
        const uint8_t* scales = blk + 4;
        const uint8_t* q = blk + 16;
        const BlockQ8K& A = acts[b];
        // Integer-weighted epi32 accumulation: one horizontal sum per
        // 256-block (max |acc| ~4e6, far from overflow).
        __m256i acc_sc = _mm256_setzero_si256();
        float sum_m = 0.0f;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            const __m256i qv = _mm256_loadu_si256((const __m256i*) q);
            const __m256i lo = _mm256_and_si256(qv, mask0f);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask0f);
            for (int half = 0; half < 2; ++half) {
                uint8_t sc, m;
                scale_min_k4(is, scales, sc, m);
                const int seg = (int) (j / 32) + half;
                const __m256i aq = _mm256_loadu_si256((const __m256i*) (A.qs + seg * 32));
                const __m256i wv = half == 0 ? lo : hi;
                __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(wv, aq), ones16);
                acc_sc = _mm256_add_epi32(acc_sc, _mm256_mullo_epi32(s, _mm256_set1_epi32((int32_t) sc)));
                sum_m += (float) m * (float) (A.bsums[seg * 2] + A.bsums[seg * 2 + 1]);
                ++is;
            }
            q += 32;
        }
        const float sum_sc = (float) hsum_epi32(acc_sc);
        acc += A.d * (d * sum_sc - min * sum_m);
    }
    return acc;
}
#else
bool has_avx2() { return false; }
#endif

float dot_q8_0_q8k(const uint8_t* w, const BlockQ8K* acts, int64_t n) {
#if defined(__AVX2__)
    if (has_avx2()) return dot_q8_0_q8k_avx2(w, acts, n);
#else
    (void) has_avx2;
#endif
    float acc = 0.0f;
    const int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w + (size_t) b * 34;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float dw = f16_to_f32(dh);
        const int8_t* qs = (const int8_t*) (blk + 2);
        const BlockQ8K& A = acts[b / 8];
        const int8_t* aq = A.qs + (b % 8) * 32;
        int32_t s = 0;
        for (int j = 0; j < 32; ++j) s += (int32_t) qs[j] * (int32_t) aq[j];
        acc += (float) s * dw * A.d;
    }
    return acc;
}

float dot_q4_k_q8k(const uint8_t* w, const BlockQ8K* acts, int64_t n) {
#if defined(__AVX2__)
    if (has_avx2()) return dot_q4_k_q8k_avx2(w, acts, n);
#else
    (void) has_avx2;
#endif
    float acc = 0.0f;
    const int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w + (size_t) b * 144;
        uint16_t dh, mh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&mh, blk + 2, 2);
        const float d = f16_to_f32(dh);
        const float min = f16_to_f32(mh);
        const uint8_t* scales = blk + 4;
        const uint8_t* q = blk + 16;
        const BlockQ8K& A = acts[b];
        float sum_sc = 0.0f, sum_m = 0.0f;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            for (int half = 0; half < 2; ++half) {
                uint8_t sc, m;
                scale_min_k4(is, scales, sc, m);
                const int seg = (int) (j / 32) + half;  // 32-wide segment index in block
                const int8_t* aq = A.qs + seg * 32;
                int32_t s = 0;
                if (half == 0) {
                    for (int l = 0; l < 32; ++l) s += (int32_t) (q[l] & 0xF) * (int32_t) aq[l];
                } else {
                    for (int l = 0; l < 32; ++l) s += (int32_t) (q[l] >> 4) * (int32_t) aq[l];
                }
                sum_sc += (float) sc * (float) s;
                sum_m += (float) m * (float) (A.bsums[seg * 2] + A.bsums[seg * 2 + 1]);
                ++is;
            }
            q += 32;
        }
        acc += A.d * (d * sum_sc - min * sum_m);
    }
    return acc;
}

float dot_q5_k_q8k(const uint8_t* w, const BlockQ8K* acts, int64_t n) {
#if defined(__AVX2__)
    if (has_avx2()) return dot_q5_k_q8k_avx2(w, acts, n);
#else
    (void) has_avx2;
#endif
    float acc = 0.0f;
    const int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w + (size_t) b * 176;
        uint16_t dh, mh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&mh, blk + 2, 2);
        const float d = f16_to_f32(dh);
        const float min = f16_to_f32(mh);
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48;
        const BlockQ8K& A = acts[b];
        float sum_sc = 0.0f, sum_m = 0.0f;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            for (int half = 0; half < 2; ++half) {
                uint8_t sc, m;
                scale_min_k4(is, scales, sc, m);
                const int seg = (int) (j / 32) + half;
                const int8_t* aq = A.qs + seg * 32;
                int32_t s = 0;
                if (half == 0) {
                    for (int l = 0; l < 32; ++l)
                        s += (int32_t) ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) * (int32_t) aq[l];
                } else {
                    for (int l = 0; l < 32; ++l)
                        s += (int32_t) ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) * (int32_t) aq[l];
                }
                sum_sc += (float) sc * (float) s;
                sum_m += (float) m * (float) (A.bsums[seg * 2] + A.bsums[seg * 2 + 1]);
                ++is;
            }
            ql += 32;
            u1 <<= 2;
            u2 <<= 2;
        }
        acc += A.d * (d * sum_sc - min * sum_m);
    }
    return acc;
}

// IQ4_NL codebook (ggml spec values).
constexpr int kIq4NlValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                  1,    13,   25,   38,   53,   69,   89,   113};

float dot_q6_k(const uint8_t* w, const float* x, int64_t n) {
#if defined(__AVX2__)
    if (has_avx2()) return dot_q6_k_avx2(w, x, n);
#else
    (void) has_avx2;
#endif
    float acc = 0.0f;
    const int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w + (size_t) b * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = (const int8_t*) (blk + 192);
        uint16_t dbits;
        std::memcpy(&dbits, blk + 208, 2);
        const float d = f16_to_f32(dbits);
        const float* xb = x + b * 256;
        for (int p = 0; p < 256; ++p) {
            const int chunk = p / 32, within = p % 32;
            const int a = chunk / 4, rem = chunk % 4;
            const int s = rem / 2, hi = rem % 2;
            const int qlc = (ql[a * 64 + hi * 32 + within] >> (4 * s)) & 0xF;
            const int qhc = (qh[a * 32 + within] >> (2 * (chunk % 4))) & 0x3;
            const float val = (float) ((qlc | (qhc << 4)) - 32) * (float) sc[p / 16] * d;
            acc += val * xb[p];
        }
    }
    return acc;
}

float dot_iq4_xs(const uint8_t* w, const float* x, int64_t n) {
#if defined(__AVX2__)
    if (has_avx2()) return dot_iq4_xs_avx2(w, x, n);
#else
    (void) has_avx2;
#endif
    float acc = 0.0f;
    const int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w + (size_t) b * 136;
        uint16_t dbits, sh;
        std::memcpy(&dbits, blk, 2);
        std::memcpy(&sh, blk + 2, 2);
        const float d = f16_to_f32(dbits);
        const uint8_t* sl = blk + 4;
        const uint8_t* qs = blk + 8;
        int sc6s[8];
        for (int g = 0; g < 8; ++g)
            sc6s[g] = (int) (((sl[g / 2] >> (4 * (g % 2))) & 0xF) | (((sh >> (2 * g)) & 0x3) << 4));
        const float* xb = x + b * 256;
        for (int p = 0; p < 256; ++p) {
            const int g = p / 32, within = p % 32;
            const int j = within % 16;
            const uint8_t byte = qs[g * 16 + j];
            const int nib = within < 16 ? (byte & 0xF) : (byte >> 4);
            acc += d * (float) (sc6s[g] - 32) * (float) kIq4NlValues[nib] * xb[p];
        }
    }
    return acc;
}

#if defined(__AVX2__)
// Epi16 unpack of a 32-wide segment's low/high nibbles from 32 packed bytes:
// produces lo[16], hi[16] epi16 vectors (values 0..15) in registration order.
inline void unpack_nibbles_32(const uint8_t* q32, __m256i& lo0, __m256i& lo1,
                              __m256i& hi0, __m256i& hi1) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m128i q0 = _mm_loadu_si128((const __m128i*) q32);
    const __m128i q1 = _mm_loadu_si128((const __m128i*) (q32 + 16));
    const __m128i m128 = _mm256_castsi256_si128(mask0f);
    lo0 = _mm256_cvtepu8_epi16(_mm_and_si128(q0, m128));
    lo1 = _mm256_cvtepu8_epi16(_mm_and_si128(q1, m128));
    hi0 = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(q0, 4), m128));
    hi1 = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(q1, 4), m128));
}

float dot_q5_k_q8k_avx2(const uint8_t* w, const BlockQ8K* acts, int64_t n) {
    // maddubs epi8 path (see Q4_K note): weights 0..31 epi8, activations
    // epi8; pair products <= 2*31*127 = 7874 fit epi16. The qh bit-16 term
    // is expanded in epi8: ((qh >> bp) & 1) << 4 per byte, where the epi16
    // shifts are safe because the &1 mask (or the <<4) keeps each byte
    // lane's value within its own byte (see analysis in commit history).
    float acc = 0.0f;
    const int64_t nb = n / 256;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i mask01 = _mm256_set1_epi8(0x01);
    const __m256i ones16 = _mm256_set1_epi16(1);
    auto bit16_epi8 = [&](__m256i qhv, int bp) -> __m256i {
        __m256i t = _mm256_and_si256(_mm256_srli_epi16(qhv, bp), mask01);
        return _mm256_slli_epi16(t, 4);  // epi8 bytes become 0 or 16
    };
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w + (size_t) b * 176;
        uint16_t dh, mh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&mh, blk + 2, 2);
        const float d = f16_fast(dh);
        const float min = f16_fast(mh);
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48;
        const BlockQ8K& A = acts[b];
        __m256i acc_sc = _mm256_setzero_si256();  // integer-weighted, hsum once per block
        float sum_m = 0.0f;
        int is = 0;
        const __m256i qhv = _mm256_loadu_si256((const __m256i*) qh);  // fixed 32B per block
        for (int j = 0; j < 256; j += 64) {
            const int grp = j / 64;
            const __m256i qv = _mm256_loadu_si256((const __m256i*) ql);
            const __m256i lo = _mm256_and_si256(qv, mask0f);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask0f);
            const __m256i vlo = _mm256_add_epi8(lo, bit16_epi8(qhv, 2 * grp));
            const __m256i vhi = _mm256_add_epi8(hi, bit16_epi8(qhv, 2 * grp + 1));
            for (int half = 0; half < 2; ++half) {
                uint8_t sc, m;
                scale_min_k4(is, scales, sc, m);
                const int seg = (int) (j / 32) + half;
                const __m256i aq = _mm256_loadu_si256((const __m256i*) (A.qs + seg * 32));
                const __m256i wv = half == 0 ? vlo : vhi;
                __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(wv, aq), ones16);
                acc_sc = _mm256_add_epi32(acc_sc, _mm256_mullo_epi32(s, _mm256_set1_epi32((int32_t) sc)));
                sum_m += (float) m * (float) (A.bsums[seg * 2] + A.bsums[seg * 2 + 1]);
                ++is;
            }
            ql += 32;
        }
        const float sum_sc = (float) hsum_epi32(acc_sc);
        acc += A.d * (d * sum_sc - min * sum_m);
    }
    return acc;
}

float dot_q6_k_avx2(const uint8_t* w, const float* x, int64_t n) {
    float acc = 0.0f;
    const int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w + (size_t) b * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = (const int8_t*) (blk + 192);
        uint16_t dbits;
        std::memcpy(&dbits, blk + 208, 2);
        const float d = f16_fast(dbits);
        const float* xb = x + b * 256;
        __m256 vacc = _mm256_setzero_ps();
        const bool use_fma = has_fma();
        for (int a = 0; a < 2; ++a) {
            for (int s = 0; s < 2; ++s) {
                // Two chunks share this (a, s): lo chunk (hi=0) and hi chunk (hi=1),
                // both reading ql[a*64 + hi*32 ..] with nibble shift 4*s and
                // qh[a*32 + within] bits at position 2*(2*s+hi).
                // (nibble unpack per chunk below)
                for (int hi = 0; hi < 2; ++hi) {
                    const int chunk = a * 4 + 2 * s + hi;
                    const float* xseg = xb + chunk * 32;
                    const uint8_t* qbits = qh + a * 32;
                    const __m256i qh0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) qbits));
                    const __m256i qh1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) (qbits + 16)));
                    const int shift = 2 * (chunk % 4);
                    const __m256i qhc0 = _mm256_and_si256(_mm256_srli_epi16(qh0, shift), _mm256_set1_epi16(3));
                    const __m256i qhc1 = _mm256_and_si256(_mm256_srli_epi16(qh1, shift), _mm256_set1_epi16(3));
                    // Nibble vectors for this chunk: byte index within qseg2 = ql + a*64 + hi*32.
                    const uint8_t* qc = ql + a * 64 + hi * 32;
                    __m256i n0, n1, d0, d1;
                    unpack_nibbles_32(qc, n0, n1, d0, d1);
                    (void) s;
                    // [n0,n1] = low nibbles (s=0), [d0,d1] = high nibbles (s=1)
                    const __m256i nib0 = (s == 0 ? n0 : d0);
                    const __m256i nib1 = (s == 0 ? n1 : d1);
                    const __m256i v0 = _mm256_add_epi16(nib0, _mm256_slli_epi16(qhc0, 4));
                    const __m256i v1 = _mm256_add_epi16(nib1, _mm256_slli_epi16(qhc1, 4));
                    const __m256i bias = _mm256_set1_epi16(32);
                    const __m256i val0 = _mm256_sub_epi16(v0, bias);
                    const __m256i val1 = _mm256_sub_epi16(v1, bias);
                    // Per-16 scale groups: chunk covers p in [chunk*32, chunk*32+32):
                    // scale index p/16 = chunk*2 (first half) and chunk*2+1 (second half).
                    const __m256i sc0 = _mm256_set1_epi16(sc[chunk * 2]);
                    const __m256i sc1 = _mm256_set1_epi16(sc[chunk * 2 + 1]);
                    const __m256i m0 = _mm256_mullo_epi16(val0, sc0);
                    const __m256i m1 = _mm256_mullo_epi16(val1, sc1);
                    if (use_fma) {
                        __m256 p0, p1, p2, p3;
                        epi16_to_ps2(m0, p0, p1);
                        epi16_to_ps2(m1, p2, p3);
                        vacc = _mm256_fmadd_ps(p0, _mm256_loadu_ps(xseg), vacc);
                        vacc = _mm256_fmadd_ps(p1, _mm256_loadu_ps(xseg + 8), vacc);
                        vacc = _mm256_fmadd_ps(p2, _mm256_loadu_ps(xseg + 16), vacc);
                        vacc = _mm256_fmadd_ps(p3, _mm256_loadu_ps(xseg + 24), vacc);
                    } else {
                        alignas(32) int16_t sv[32];
                        _mm256_store_si256((__m256i*) (sv), m0);
                        _mm256_store_si256((__m256i*) (sv + 16), m1);
                        float sacc = 0.0f;
                        for (int i = 0; i < 32; ++i) sacc += (float) sv[i] * xseg[i];
                        acc += d * sacc;
                    }
                }
            }
        }
        if (use_fma) acc += d * hsum_ps(vacc);
    }
    return acc;
}

float dot_iq4_xs_avx2(const uint8_t* w, const float* x, int64_t n) {
    alignas(32) static const int8_t kTable[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                                  1,    13,   25,   38,   53,   69,   89,   113};
    float acc = 0.0f;
    const int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w + (size_t) b * 136;
        uint16_t dbits, sh;
        std::memcpy(&dbits, blk, 2);
        std::memcpy(&sh, blk + 2, 2);
        const float d = f16_fast(dbits);
        const uint8_t* sl = blk + 4;
        const uint8_t* qs = blk + 8;
        const float* xb = x + b * 256;
        __m256 vacc = _mm256_setzero_ps();
        const bool use_fma = has_fma();
        for (int g = 0; g < 8; ++g) {
            const int sc6 = (int) (((sl[g / 2] >> (4 * (g % 2))) & 0xF) | (((sh >> (2 * g)) & 0x3) << 4));
            const float scale = d * (float) (sc6 - 32);
            const uint8_t* qb = qs + g * 16;
            const __m128i tbl = _mm_load_si128((const __m128i*) kTable);
            // within 0..15: low nibbles; 16..31: high nibbles of the same 16 bytes.
            const __m128i bytes = _mm_loadu_si128((const __m128i*) qb);
            const __m128i lo_idx = _mm_and_si128(bytes, _mm_set1_epi8(0x0F));
            const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(bytes, 4), _mm_set1_epi8(0x0F));
            const __m256i vlo = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(tbl, lo_idx));
            const __m256i vhi = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(tbl, hi_idx));
            const float* xg = xb + g * 32;
            if (use_fma) {
                __m256 p0, p1, p2, p3;
                epi16_to_ps2(vlo, p0, p1);
                epi16_to_ps2(vhi, p2, p3);
                const __m256 svec = _mm256_set1_ps(scale);
                vacc = _mm256_fmadd_ps(_mm256_mul_ps(p0, svec), _mm256_loadu_ps(xg), vacc);
                vacc = _mm256_fmadd_ps(_mm256_mul_ps(p1, svec), _mm256_loadu_ps(xg + 8), vacc);
                vacc = _mm256_fmadd_ps(_mm256_mul_ps(p2, svec), _mm256_loadu_ps(xg + 16), vacc);
                vacc = _mm256_fmadd_ps(_mm256_mul_ps(p3, svec), _mm256_loadu_ps(xg + 24), vacc);
            } else {
                alignas(32) int16_t sv[32];
                _mm256_store_si256((__m256i*) sv, vlo);
                _mm256_store_si256((__m256i*) (sv + 16), vhi);
                float s = 0.0f;
                for (int i = 0; i < 32; ++i) s += (float) sv[i] * xg[i];
                acc += scale * s;
            }
        }
        if (use_fma) acc += hsum_ps(vacc);  // scale already folded in
    }
    return acc;
}
#endif

float dot_f32(const float* w, const float* x, int64_t n) {
    float acc = 0.0f;
    for (int64_t i = 0; i < n; ++i) acc += w[i] * x[i];
    return acc;
}
float dot_f16(const uint16_t* w, const float* x, int64_t n) {
    float acc = 0.0f;
    for (int64_t i = 0; i < n; ++i) acc += f16_to_f32(w[i]) * x[i];
    return acc;
}
float dot_bf16(const uint16_t* w, const float* x, int64_t n) {
    float acc = 0.0f;
    for (int64_t i = 0; i < n; ++i) acc += bf16_to_f32(w[i]) * x[i];
    return acc;
}
#if defined(__AVX2__)
// Float-activation AVX2 dots (Basalt-numerics parity path; replaces the
// scalar loops below when SM89_FLOAT_ACTS=1 disables the Q8_K integer path).
float dot_q8_0_f32act_avx2(const uint8_t* w, const float* x, int64_t n) {
    float acc = 0.0f;
    const int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w + (size_t)b * 34;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float d = f16_fast(dh);
        const int8_t* qs = (const int8_t*)(blk + 2);
        const float* xb = x + b * 32;
        __m256i wl = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)qs));
        __m256i wh = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(qs + 16)));
        __m256 p0, p1, p2, p3;
        epi16_to_ps2(wl, p0, p1);
        epi16_to_ps2(wh, p2, p3);
        __m256 vacc = _mm256_fmadd_ps(p0, _mm256_loadu_ps(xb), _mm256_setzero_ps());
        vacc = _mm256_fmadd_ps(p1, _mm256_loadu_ps(xb + 8), vacc);
        vacc = _mm256_fmadd_ps(p2, _mm256_loadu_ps(xb + 16), vacc);
        vacc = _mm256_fmadd_ps(p3, _mm256_loadu_ps(xb + 24), vacc);
        acc += d * hsum_ps(vacc);
    }
    return acc;
}

float dot_q4_k_f32act_avx2(const uint8_t* w, const float* x, int64_t n, const float* seg_sums) {
    float acc = 0.0f;
    const int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w + (size_t)b * 144;
        uint16_t dh, mh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&mh, blk + 2, 2);
        const float d = f16_fast(dh);
        const float min = f16_fast(mh);
        const uint8_t* scales = blk + 4;
        const uint8_t* q = blk + 16;
        const float* xb = x + b * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            __m256i lo0, lo1, hi0, hi1;
            unpack_nibbles_32(q, lo0, lo1, hi0, hi1);
            for (int half = 0; half < 2; ++half) {
                uint8_t sc, m;
                scale_min_k4(is, scales, sc, m);
                __m256i v0 = half == 0 ? lo0 : hi0;
                __m256i v1 = half == 0 ? lo1 : hi1;
                __m256 p0, p1, p2, p3;
                epi16_to_ps2(v0, p0, p1);
                epi16_to_ps2(v1, p2, p3);
                const float* xs = xb + j + half * 32;
                __m256 vacc = _mm256_fmadd_ps(p0, _mm256_loadu_ps(xs), _mm256_setzero_ps());
                vacc = _mm256_fmadd_ps(p1, _mm256_loadu_ps(xs + 8), vacc);
                vacc = _mm256_fmadd_ps(p2, _mm256_loadu_ps(xs + 16), vacc);
                vacc = _mm256_fmadd_ps(p3, _mm256_loadu_ps(xs + 24), vacc);
                acc += (d * (float)sc) * hsum_ps(vacc) -
                       (min * (float)m) * seg_sums[(b * 256 + j) / 32 + half];
                ++is;
            }
            q += 32;
        }
    }
    return acc;
}

float dot_q5_k_f32act_avx2(const uint8_t* w, const float* x, int64_t n, const float* seg_sums) {
    float acc = 0.0f;
    const int64_t nb = n / 256;
    auto bit16 = [](__m256i qhv, uint8_t u) -> __m256i {
        __m256i t = _mm256_and_si256(qhv, _mm256_set1_epi16((int16_t)u));
        switch (u) {
            case 1: return _mm256_slli_epi16(t, 4);
            case 2: return _mm256_slli_epi16(t, 3);
            case 4: return _mm256_slli_epi16(t, 2);
            case 8: return _mm256_slli_epi16(t, 1);
            case 16: return t;
            case 32: return _mm256_srli_epi16(t, 1);
            case 64: return _mm256_srli_epi16(t, 2);
            default: return _mm256_srli_epi16(t, 3);
        }
    };
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w + (size_t)b * 176;
        uint16_t dh, mh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&mh, blk + 2, 2);
        const float d = f16_fast(dh);
        const float min = f16_fast(mh);
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48;
        const float* xb = x + b * 256;
        const __m256i qh0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)qh));
        const __m256i qh1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(qh + 16)));
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            const int grp = j / 64;
            __m256i lo0, lo1, hi0, hi1;
            unpack_nibbles_32(ql, lo0, lo1, hi0, hi1);
            const uint8_t u1 = (uint8_t)(1u << (2 * grp));
            const uint8_t u2 = (uint8_t)(2u << (2 * grp));
            const __m256i vlo0 = _mm256_add_epi16(lo0, bit16(qh0, u1));
            const __m256i vlo1 = _mm256_add_epi16(lo1, bit16(qh1, u1));
            const __m256i vhi0 = _mm256_add_epi16(hi0, bit16(qh0, u2));
            const __m256i vhi1 = _mm256_add_epi16(hi1, bit16(qh1, u2));
            for (int half = 0; half < 2; ++half) {
                uint8_t sc, m;
                scale_min_k4(is, scales, sc, m);
                __m256i v0 = half == 0 ? vlo0 : vhi0;
                __m256i v1 = half == 0 ? vlo1 : vhi1;
                __m256 p0, p1, p2, p3;
                epi16_to_ps2(v0, p0, p1);
                epi16_to_ps2(v1, p2, p3);
                const float* xs = xb + j + half * 32;
                __m256 vacc = _mm256_fmadd_ps(p0, _mm256_loadu_ps(xs), _mm256_setzero_ps());
                vacc = _mm256_fmadd_ps(p1, _mm256_loadu_ps(xs + 8), vacc);
                vacc = _mm256_fmadd_ps(p2, _mm256_loadu_ps(xs + 16), vacc);
                vacc = _mm256_fmadd_ps(p3, _mm256_loadu_ps(xs + 24), vacc);
                acc += (d * (float)sc) * hsum_ps(vacc) -
                       (min * (float)m) * seg_sums[(b * 256 + j) / 32 + half];
                ++is;
            }
            ql += 32;
        }
    }
    return acc;
}
#endif

float dot_q8_0_f32act(const uint8_t* w, const float* x, int64_t n) {
#if defined(__AVX2__)
    if (has_avx2() && has_fma()) return dot_q8_0_f32act_avx2(w, x, n);
#endif
    float acc = 0.0f;
    const int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w + (size_t) b * 34;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float d = f16_to_f32(dh);
        const int8_t* qs = (const int8_t*) (blk + 2);
        const float* xb = x + b * 32;
        float s = 0.0f;
        for (int j = 0; j < 32; ++j) s += (float) qs[j] * xb[j];
        acc += d * s;
    }
    return acc;
}
// seg_sums[k] = sum of x over its k-th 32-wide segment (shared by all rows).
float dot_q4_k_f32act(const uint8_t* w, const float* x, int64_t n, const float* seg_sums) {
#if defined(__AVX2__)
    if (has_avx2() && has_fma()) return dot_q4_k_f32act_avx2(w, x, n, seg_sums);
#endif
    float acc = 0.0f;
    const int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w + (size_t) b * 144;
        uint16_t dh, mh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&mh, blk + 2, 2);
        const float d = f16_to_f32(dh);
        const float min = f16_to_f32(mh);
        const uint8_t* scales = blk + 4;
        const uint8_t* q = blk + 16;
        const float* xb = x + b * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            scale_min_k4(is + 0, scales, sc, m);
            const float d1 = d * sc, m1 = min * m;
            float s1 = 0.0f;
            for (int l = 0; l < 32; ++l) s1 += (float) (q[l] & 0xF) * xb[j + l];
            acc += d1 * s1 - m1 * seg_sums[(b * 256 + j) / 32];
            scale_min_k4(is + 1, scales, sc, m);
            const float d2 = d * sc, m2 = min * m;
            float s2 = 0.0f;
            for (int l = 0; l < 32; ++l) s2 += (float) (q[l] >> 4) * xb[j + 32 + l];
            acc += d2 * s2 - m2 * seg_sums[(b * 256 + j + 32) / 32];
            q += 32;
            is += 2;
        }
    }
    return acc;
}
float dot_q5_k_f32act(const uint8_t* w, const float* x, int64_t n, const float* seg_sums) {
#if defined(__AVX2__)
    if (has_avx2() && has_fma()) return dot_q5_k_f32act_avx2(w, x, n, seg_sums);
#endif
    float acc = 0.0f;
    const int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w + (size_t) b * 176;
        uint16_t dh, mh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&mh, blk + 2, 2);
        const float d = f16_to_f32(dh);
        const float min = f16_to_f32(mh);
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48;
        const float* xb = x + b * 256;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            scale_min_k4(is + 0, scales, sc, m);
            const float d1 = d * sc, m1 = min * m;
            float s1 = 0.0f;
            for (int l = 0; l < 32; ++l) s1 += (float) ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) * xb[j + l];
            acc += d1 * s1 - m1 * seg_sums[(b * 256 + j) / 32];
            scale_min_k4(is + 1, scales, sc, m);
            const float d2 = d * sc, m2 = min * m;
            float s2 = 0.0f;
            for (int l = 0; l < 32; ++l) s2 += (float) ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) * xb[j + 32 + l];
            acc += d2 * s2 - m2 * seg_sums[(b * 256 + j + 32) / 32];
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    return acc;
}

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

void parallel_for_chunks(int64_t n, int64_t work_elems,
                         const std::function<void(int64_t, int64_t)>& fn) {
    parallel_for(n, work_elems, fn);
}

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
#if defined(__AVX2__)
    if (has_avx2() && has_fma()) {
        int64_t i = 0;
        const __m256 zero = _mm256_setzero_ps();
        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 c80 = _mm256_set1_ps(80.0f);
        for (; i + 8 <= n; i += 8) {
            __m256 g = _mm256_loadu_ps(gate + i);
            __m256 neg_g = _mm256_max_ps(_mm256_min_ps(_mm256_sub_ps(zero, g), c80),
                                         _mm256_set1_ps(-80.0f));
            __m256 e = exp_ps256(neg_g);
            __m256 silu = _mm256_div_ps(g, _mm256_add_ps(one, e));
            __m256 u = _mm256_loadu_ps(up + i);
            _mm256_storeu_ps(gate + i, _mm256_mul_ps(silu, u));
        }
        for (; i < n; ++i) {
            const double g = (double)gate[i];
            const double silu = g / (1.0 + std::exp(-g));
            gate[i] = (float)(silu * (double)up[i]);
        }
        return;
    }
#endif
    for (int64_t i = 0; i < n; ++i) {
        const double g = (double)gate[i];
        // g very negative: exp(-g) overflows to +inf and g/(1+inf) -> -0, the
        // correct limit; g very positive: exp(-g) -> 0 and the factor -> g.
        const double silu = g / (1.0 + std::exp(-g));
        gate[i] = (float)(silu * (double)up[i]);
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

// Per-input preparation shared by all rows of a matvec: Q8_K-quantized
// activations (integer fast path) and per-32 segment sums (min terms).
struct PreparedInput {
    std::vector<BlockQ8K> acts;
    std::vector<float> seg_sums;
    bool use_q8k = false;
};

void prepare_input(uint32_t type, const float* x, int64_t cols, PreparedInput& prep) {
    prep = PreparedInput{};
    if (type == 12 || type == 13) {
        prep.seg_sums.assign((size_t)(cols / 32), 0.0f);
        for (int64_t s = 0; s < cols / 32; ++s) {
            float acc = 0.0f;
            for (int64_t i = 0; i < 32; ++i) acc += x[s * 32 + i];
            prep.seg_sums[(size_t)s] = acc;
        }
    }
    prep.use_q8k = (type == 8 || type == 12 || type == 13) && cols % 256 == 0;
    if (prep.use_q8k) {
        static const bool float_acts = [] {
            const char* e = std::getenv("SM89_FLOAT_ACTS");
            return e && e[0] == '1';
        }();
        if (float_acts) prep.use_q8k = false;  // parity diagnostic: float-activation dots
    }
    if (prep.use_q8k) quantize_q8k(x, cols, prep.acts);
}

float dot_row_prepared(uint32_t type, const uint8_t* row, const float* x, int64_t cols,
                       const PreparedInput& prep) {
    switch (type) {
        case 0: return dot_f32((const float*)row, x, cols);
        case 1: return dot_f16((const uint16_t*)row, x, cols);
        case 30: return dot_bf16((const uint16_t*)row, x, cols);
        case 8: return prep.use_q8k ? dot_q8_0_q8k(row, prep.acts.data(), cols)
                                     : dot_q8_0_f32act(row, x, cols);
        case 12: return prep.use_q8k ? dot_q4_k_q8k(row, prep.acts.data(), cols)
                                     : dot_q4_k_f32act(row, x, cols, prep.seg_sums.data());
        case 13: return prep.use_q8k ? dot_q5_k_q8k(row, prep.acts.data(), cols)
                                     : dot_q5_k_f32act(row, x, cols, prep.seg_sums.data());
        case 14: return dot_q6_k(row, x, cols);
        case 23: return dot_iq4_xs(row, x, cols);
        default: throw std::runtime_error("kernels: unsupported type in dot");
    }
}

// y[r] = dot(W_row_r, x) with fused quantized dots (no dequantized row is
// materialized), parallelized over rows on the persistent pool. Supported
// types: F32, F16, BF16, Q8_0, Q4_K, Q5_K (see dequant.hpp). W rows are
// contiguous, `cols` elements each, in GGUF layout (dims[0]=cols fastest).
void matvec(const uint8_t* w, uint32_t type, int64_t rows, int64_t cols,
            const float* x, float* y) {
    if (rows <= 0 || cols <= 0 || w == nullptr || x == nullptr || y == nullptr) return;
    uint64_t per_block = 0;
    const uint64_t bytes_per_block = block_bytes(type, &per_block);  // throws on unknown type
    if (per_block == 0 || (uint64_t) cols % per_block != 0)
        throw std::runtime_error("kernels::matvec: cols is not a multiple of the block size");
    const size_t row_bytes = (size_t) bytes_per_block * (size_t) ((uint64_t) cols / per_block);

    // Phase 3 GPU offload: large matvecs run on CUDA with weights resident
    // in VRAM (dense Q8_0/Q6_K always; IQ4_XS/Q5_K/Q4_K experts via the LRU
    // expert cache). Falls through to the CPU kernels on any failure.
    // Disable with SM89_GPU=0; experts only with SM89_GPU_EXPERTS=0.
    {
        static const bool gpu_on = [] {
            const char* e = std::getenv("SM89_GPU");
            return !(e && e[0] == '0');
        }();
        // Per-expert single matvecs on GPU are launch-bound; experts use the
        // grouped experts_matvec path by default. Opt back in with
        // SM89_GPU_EXPERTS_SINGLE=1.
        static const bool gpu_experts_single = [] {
            const char* e = std::getenv("SM89_GPU_EXPERTS_SINGLE");
            return e && e[0] == '1';
        }();
        const bool gpu_type = (type == 8 || type == 14) ||
                              (gpu_experts_single && (type == 12 || type == 13 || type == 23));
        if (gpu_on && gpu_type && rows * cols >= (int64_t(1) << 20)) {
            if (sm89_gpu_matvec(type, w, rows, cols, x, y)) return;
        }
    }

    PreparedInput prep;
    prepare_input(type, x, cols, prep);

    parallel_for(rows, rows * cols, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r)
            y[r] = dot_row_prepared(type, w + (size_t)r * row_bytes, x, cols, prep);
    });
}

void matvec_batch(const uint8_t* w, uint32_t type, int64_t rows, int64_t cols,
                  const float* x_batch, int64_t n_batch, float* y_batch) {
    if (rows <= 0 || cols <= 0 || n_batch <= 0 || w == nullptr || x_batch == nullptr ||
        y_batch == nullptr)
        return;
    if (n_batch == 1) {
        matvec(w, type, rows, cols, x_batch, y_batch);
        return;
    }
    uint64_t per_block = 0;
    const uint64_t bytes_per_block = block_bytes(type, &per_block);
    if (per_block == 0 || (uint64_t)cols % per_block != 0)
        throw std::runtime_error("kernels::matvec_batch: cols is not a multiple of the block size");
    const size_t row_bytes = (size_t)bytes_per_block * (size_t)((uint64_t)cols / per_block);

    // GPU dense batch path (Q8_0/Q6_K resident in VRAM).
    {
        static const bool gpu_on = [] {
            const char* e = std::getenv("SM89_GPU");
            return !(e && e[0] == '0');
        }();
        if (gpu_on && (type == 8 || type == 14 || type == 12 || type == 13 || type == 23) &&
            rows * cols >= (int64_t(1) << 20)) {
            if (sm89_gpu_matvec_batch(type, w, rows, cols, x_batch, n_batch, y_batch)) return;
        }
    }

    std::vector<PreparedInput> preps((size_t)n_batch);
    for (int64_t b = 0; b < n_batch; ++b)
        prepare_input(type, x_batch + (size_t)b * (size_t)cols, cols, preps[(size_t)b]);

    parallel_for(rows, rows * cols * n_batch, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t* row = w + (size_t)r * row_bytes;
            for (int64_t b = 0; b < n_batch; ++b) {
                y_batch[(size_t)b * (size_t)rows + (size_t)r] =
                    dot_row_prepared(type, row, x_batch + (size_t)b * (size_t)cols, cols,
                                     preps[(size_t)b]);
            }
        }
    });
}

bool experts_chain(uint32_t tg, const uint8_t* bg, uint64_t sg, uint32_t tu,
                   const uint8_t* bu, uint64_t su, uint32_t td, const uint8_t* bd,
                   uint64_t sd, const int32_t* ids, int64_t n_exp, int64_t ffn,
                   int64_t N, const float* x, float* y_down) {
    static const bool gpu_on = [] {
        const char* e = std::getenv("SM89_GPU");
        return !(e && e[0] == '0');
    }();
    static const bool gpu_experts = [] {
        const char* e = std::getenv("SM89_GPU_EXPERTS");
        return !(e && e[0] == '0');
    }();
    static const bool gpu_upload = [] {
        const char* e = std::getenv("SM89_GPU_EXPERTS_UPLOAD");
        return e && e[0] == '1';
    }();
    // Default ON (Tier-A verified 140/140 with chain enabled);
    // SM89_GPU_EXPERTS_CHAIN=0 disables.
    static const bool chain_on = [] {
        const char* e = std::getenv("SM89_GPU_EXPERTS_CHAIN");
        return !(e && e[0] == '0');
    }();
    if (!chain_on || !gpu_on || !gpu_experts) return false;
    return sm89_gpu_experts_chain(tg, bg, sg, tu, bu, su, td, bd, sd, ids, n_exp,
                                  ffn, N, x, y_down, gpu_upload);
}

bool experts_chain_batch(uint32_t tg, const uint8_t* bg, uint64_t sg, uint32_t tu,
                         const uint8_t* bu, uint64_t su, uint32_t td, const uint8_t* bd,
                         uint64_t sd, const int32_t* ids, int64_t n_entries,
                         int64_t group_size, int64_t ffn, int64_t N, const float* x,
                         float* y_down) {
    static const bool gpu_on = [] {
        const char* e = std::getenv("SM89_GPU");
        return !(e && e[0] == '0');
    }();
    static const bool gpu_experts = [] {
        const char* e = std::getenv("SM89_GPU_EXPERTS");
        return !(e && e[0] == '0');
    }();
    static const bool gpu_upload = [] {
        const char* e = std::getenv("SM89_GPU_EXPERTS_UPLOAD");
        return e && e[0] == '1';
    }();
    // Batched chain measured SLOWER than flat split path at B=2..9
    // (all-resident requirement + peek overhead, no CPU/GPU overlap):
    // opt-in only via SM89_GPU_EXPERTS_CHAIN_BATCH=1.
    static const bool chain_on = [] {
        const char* e = std::getenv("SM89_GPU_EXPERTS_CHAIN_BATCH");
        return e && e[0] == '1';
    }();
    if (!chain_on || !gpu_on || !gpu_experts) return false;
    return sm89_gpu_experts_chain_batch(tg, bg, sg, tu, bu, su, td, bd, sd, ids,
                                        n_entries, group_size, ffn, N, x, y_down,
                                        gpu_upload);
}

// Grouped prefill experts via vendored MMQ (see src/mmq/). Env-gated
// SM89_MMQ_PREFILL=1; returns false to fall back to the flat path.
bool experts_mmq(uint32_t tg, const uint8_t* bg, uint64_t sg, uint32_t tu,
                 const uint8_t* bu, uint64_t su, uint32_t td, const uint8_t* bd,
                 uint64_t sd, const int32_t* ids, int64_t n_entries,
                 int64_t group_size, int64_t ffn, int64_t N, const float* x,
                 float* y_down) {
    static const bool gpu_on = [] {
        const char* e = std::getenv("SM89_GPU");
        return !(e && e[0] == '0');
    }();
    // Default on (prefill3600: 154s -> 111s, tokens identical);
    // SM89_MMQ_PREFILL=0 falls back to the flat path.
    static const bool mmq_on = [] {
        const char* e = std::getenv("SM89_MMQ_PREFILL");
        return !(e && e[0] == '0');
    }();
    if (!mmq_on || !gpu_on) return false;
    // Large batches only: at verify sizes (B<=9, <=72 entries) the MMQ
    // tile launches + per-group gathers cost seconds per round
    // (measured 1.6-5.1s vs ~0.4s flat path); prefill B>=32 engages.
    static const int64_t mmq_min_entries = [] {
        const char* e = std::getenv("SM89_MMQ_MIN_ENTRIES");
        return e ? (int64_t) std::atoll(e) : (int64_t) 256;
    }();
    if (n_entries < mmq_min_entries) return false;
    return sm89_gpu_mmq_experts(tg, bg, sg, tu, bu, su, td, bd, sd, ids, n_entries,
                                group_size, ffn, N, x, y_down);
}

bool experts_matvec(uint32_t type, const uint8_t* base, uint64_t expert_stride_bytes,
                    const int32_t* ids, int64_t n_exp, int64_t rows_per, int64_t cols,
                    const float* x, int64_t x_stride_elems, float* y) {
    static const bool gpu_on = [] {
        const char* e = std::getenv("SM89_GPU");
        return !(e && e[0] == '0');
    }();
    static const bool gpu_experts = [] {
        const char* e = std::getenv("SM89_GPU_EXPERTS");
        return !(e && e[0] == '0');
    }();
    static const bool gpu_upload = [] {
        const char* e = std::getenv("SM89_GPU_EXPERTS_UPLOAD");
        return e && e[0] == '1';
    }();
    static const bool gpu_promote = [] {
        const char* e = std::getenv("SM89_GPU_EXPERTS_PROMOTE");
        return e && e[0] == '1';  // measured: promotion cost > benefit (rotating sets)
    }();
    if (type != 12 && type != 13 && type != 23) return false;
    if (n_exp <= 0 || rows_per <= 0 || cols <= 0) return false;

    // GPU grouped path: hit-only by default (upload-on-miss measured slower
    // than CPU experts on rotating expert sets); SM89_GPU_EXPERTS_UPLOAD=1
    // restores upload-on-miss.
    if (gpu_on && gpu_experts) {
        if (sm89_gpu_experts_matvec(type, base, expert_stride_bytes, ids, n_exp,
                                    rows_per, cols, x, x_stride_elems, y, gpu_upload))
            return true;
    }

    // Split/GPU-capable flat path (promotion off by default; see below).
    if (!gpu_promote) {
        return experts_matvec_flat(type, base, expert_stride_bytes, ids, n_exp,
                                   x_stride_elems ? 1 : n_exp, rows_per, cols, x,
                                   x_stride_elems, y);
    }

    // CPU grouped path: one pool dispatch for all experts (vs one per
    // expert), with per-expert input preparation when x differs per expert.
    uint64_t per_block = 0;
    const uint64_t bytes_per_block = block_bytes(type, &per_block);
    if (per_block == 0 || (uint64_t)cols % per_block != 0) return false;
    const size_t row_bytes = (size_t)bytes_per_block * (size_t)((uint64_t)cols / per_block);

    std::vector<PreparedInput> preps;
    preps.resize((size_t)n_exp);
    for (int64_t i = 0; i < n_exp; ++i) {
        const float* xi = x + (x_stride_elems ? (size_t)i * (size_t)x_stride_elems : 0);
        prepare_input(type, xi, cols, preps[(size_t)i]);
    }
    const int64_t total_rows = n_exp * rows_per;
    parallel_for(total_rows, total_rows * cols, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t e = r / rows_per;
            const int64_t lr = r - e * rows_per;
            const float* xi = x + (x_stride_elems ? (size_t)e * (size_t)x_stride_elems : 0);
            const uint8_t* row = base + (size_t)ids[e] * (size_t)expert_stride_bytes +
                                 (size_t)lr * row_bytes;
            y[r] = dot_row_prepared(type, row, xi, cols, preps[(size_t)e]);
        }
    });

    // Promotion: slices the CPU just computed are hot in page cache; upload
    // repeat-touch slices to the VRAM expert cache for future tokens.
    if (gpu_on && gpu_experts && gpu_promote) {
        static std::unordered_map<const uint8_t*, int> touches;
        const uint64_t slice_bytes = (uint64_t)rows_per * row_bytes;
        for (int64_t i = 0; i < n_exp; ++i) {
            const uint8_t* slice = base + (size_t)ids[i] * (size_t)expert_stride_bytes;
            if (++touches[slice] >= 2) sm89_gpu_promote_expert(type, slice, slice_bytes);
        }
    }
    return true;
}

bool experts_matvec_flat(uint32_t type, const uint8_t* base, uint64_t expert_stride_bytes,
                         const int32_t* ids, int64_t n_exp, int64_t group_size,
                         int64_t rows_per, int64_t cols, const float* x,
                         int64_t x_group_stride_elems, float* y) {
    static const bool gpu_on = [] {
        const char* e = std::getenv("SM89_GPU");
        return !(e && e[0] == '0');
    }();
    static const bool gpu_experts = [] {
        const char* e = std::getenv("SM89_GPU_EXPERTS");
        return !(e && e[0] == '0');
    }();
    static const bool gpu_upload = [] {
        const char* e = std::getenv("SM89_GPU_EXPERTS_UPLOAD");
        return e && e[0] == '1';
    }();
    if (type != 12 && type != 13 && type != 23) return false;
    if (n_exp <= 0 || rows_per <= 0 || cols <= 0 || group_size <= 0) return false;
    if (gpu_on && gpu_experts) {
        if (sm89_gpu_experts_matvec_flat(type, base, expert_stride_bytes, ids, n_exp,
                                         group_size, rows_per, cols, x,
                                         x_group_stride_elems, y, gpu_upload))
            return true;
        // Split execution: resident entries on GPU (async), cold on CPU.
        // Default gate 8 (single-token calls included): interleaved A/B
        // (PIN1200+GPU_SSM, 3 pairs) showed experts bucket consistently
        // lower at gate 8 in post-warmup pairs (-0.6..-1.8ms/token).
        // SM89_SPLIT_MIN overrides.
        static const int64_t split_min = [] {
            const char* e = std::getenv("SM89_SPLIT_MIN");
            return e ? (int64_t) std::atoll(e) : (int64_t) 8;
        }();
        if (n_exp >= split_min) {
            uint64_t per_block = 0;
            const uint64_t bpb = block_bytes(type, &per_block);
            const size_t rb = (size_t) bpb * (size_t) ((uint64_t) cols / per_block);
            std::vector<int32_t> resident_entries, cold_entries;
            for (int64_t i = 0; i < n_exp; ++i) {
                const uint8_t* slice = base + (size_t) ids[i] * (size_t) expert_stride_bytes;
                if (sm89_gpu_expert_resident(slice, (uint64_t) rows_per * rb, type))
                    resident_entries.push_back((int32_t) i);
                else
                    cold_entries.push_back((int32_t) i);
            }
            if (!resident_entries.empty() && !cold_entries.empty()) {
                std::vector<int32_t> sub_ids(resident_entries.size()), sub_xidx(resident_entries.size());
                for (size_t k = 0; k < resident_entries.size(); ++k) {
                    sub_ids[k] = ids[resident_entries[k]];
                    sub_xidx[k] = x_group_stride_elems == 0
                                      ? 0
                                      : (int32_t) (resident_entries[k] / group_size);
                }
                if (sm89_gpu_experts_launch_resident(type, base, expert_stride_bytes, sub_ids.data(),
                                                     sub_xidx.data(), (int64_t) resident_entries.size(),
                                                     rows_per, cols, x, x_group_stride_elems)) {
                    const int64_t n_groups = x_group_stride_elems == 0
                                                 ? 1
                                                 : (n_exp + group_size - 1) / group_size;
                    std::vector<PreparedInput> preps((size_t) n_groups);
                    for (int64_t g = 0; g < n_groups; ++g)
                        prepare_input(type, x + (size_t) g * (size_t) x_group_stride_elems, cols,
                                      preps[(size_t) g]);
                    const int64_t cold_work = (int64_t) cold_entries.size() * rows_per;
                    parallel_for(cold_work, cold_work * cols, [&](int64_t r0, int64_t r1) {
                        for (int64_t r = r0; r < r1; ++r) {
                            const int64_t ci = r / rows_per;
                            const int64_t entry = cold_entries[(size_t) ci];
                            const int64_t lr = r - ci * rows_per;
                            const int64_t g = x_group_stride_elems == 0 ? 0 : entry / group_size;
                            const float* xi = x + (size_t) g * (size_t) x_group_stride_elems;
                            const uint8_t* row =
                                base + (size_t) ids[entry] * (size_t) expert_stride_bytes +
                                (size_t) lr * rb;
                            y[(size_t) entry * rows_per + (size_t) lr] =
                                dot_row_prepared(type, row, xi, cols, preps[(size_t) g]);
                        }
                    });
                    sm89_gpu_experts_split_finish(y, resident_entries.data(),
                                                  (int64_t) resident_entries.size(), rows_per);
                    return true;
                }
            }
        }
    }
    uint64_t per_block = 0;
    const uint64_t bytes_per_block = block_bytes(type, &per_block);
    if (per_block == 0 || (uint64_t) cols % per_block != 0) return false;
    const size_t row_bytes = (size_t) bytes_per_block * (size_t) ((uint64_t) cols / per_block);
    const int64_t n_groups = x_group_stride_elems == 0
                                 ? 1
                                 : (n_exp + group_size - 1) / group_size;
    std::vector<PreparedInput> preps((size_t) n_groups);
    for (int64_t g = 0; g < n_groups; ++g)
        prepare_input(type, x + (size_t) g * (size_t) x_group_stride_elems, cols, preps[(size_t) g]);
    // Group entries by expert: each (expert,row) weight row is read once and
    // dotted against every entry picking that expert (batch amortization).
    std::vector<int32_t> order((size_t) n_exp);
    for (int64_t i = 0; i < n_exp; ++i) order[(size_t) i] = (int32_t) i;
    std::sort(order.begin(), order.end(),
              [&](int32_t a, int32_t b2) { return ids[a] < ids[b2]; });
    struct ExpertGroup {
        int32_t expert;
        int64_t begin, end;  // slice of `order`
    };
    std::vector<ExpertGroup> groups;
    for (int64_t i = 0; i < n_exp;) {
        int64_t j = i + 1;
        while (j < n_exp && ids[order[(size_t) j]] == ids[order[(size_t) i]]) ++j;
        groups.push_back({ids[order[(size_t) i]], i, j});
        i = j;
    }
    const int64_t total_work = (int64_t) groups.size() * rows_per;
    parallel_for(total_work, total_work * cols, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t gi = r / rows_per;
            const int64_t lr = r - gi * rows_per;
            const ExpertGroup& gr = groups[(size_t) gi];
            const uint8_t* row = base + (size_t) gr.expert * (size_t) expert_stride_bytes +
                                 (size_t) lr * row_bytes;
            for (int64_t oi = gr.begin; oi < gr.end; ++oi) {
                const int64_t e = order[(size_t) oi];
                const int64_t g = x_group_stride_elems == 0 ? 0 : e / group_size;
                const float* xi = x + (size_t) g * (size_t) x_group_stride_elems;
                y[(size_t) e * (size_t) rows_per + (size_t) lr] =
                    dot_row_prepared(type, row, xi, cols, preps[(size_t) g]);
            }
        }
    });
    return true;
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

void rope_apply_mrope(float* q, float* k, const int64_t pos3[3], int64_t n_head_q,
                      int64_t n_head_kv, const RopeSpec& spec) {
    const int64_t dim = spec.dim;
    if (dim < 2 || (dim % 2) != 0) return;
    const int64_t half = dim / 2;
    // Per-stream cos/sin tables; pair i reads stream i%3 with the global
    // pair index in the frequency exponent (Basalt mrope.hpp).
    double cos_tab[3][128];
    double sin_tab[3][128];
    if (half > 128) return;
    for (int s = 0; s < 3; ++s) {
        for (int64_t i = 0; i < half; ++i) {
            const double inv = std::pow(spec.freq_base, -2.0 * (double) i / (double) dim);
            const double ang = (double) pos3[s] * inv;
            cos_tab[s][i] = std::cos(ang);
            sin_tab[s][i] = std::sin(ang);
        }
    }
    auto apply_rows = [&](float* rows, int64_t n_head) {
        if (rows == nullptr) return;
        for (int64_t r = 0; r < n_head; ++r) {
            float* row = rows + (size_t) r * (size_t) dim;
            for (int64_t i = 0; i < half; ++i) {
                const int s = (int) (i % 3);
                const float a = row[i];
                const float b = row[i + half];
                const float c = (float) cos_tab[s][i];
                const float sn = (float) sin_tab[s][i];
                row[i] = a * c - b * sn;
                row[i + half] = a * sn + b * c;
            }
        }
    };
    apply_rows(q, n_head_q);
    apply_rows(k, n_head_kv);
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

    // `decay` is the PRE-exp log-decay per head (Basalt's `gate`):
    // g = exp(decay[h]). `beta` is already sigmoided by the caller, in (0,1).
    // No 1/sqrt(head_dim) scale here: the caller pre-scales q if it wants it
    // (kernels.hpp contract; see docs/KERNEL_SEMANTICS.md).
    // Heads are independent: parallelize over heads when the state is large.
    auto heads_range = [&](int64_t h0, int64_t h1) {
        std::vector<float> delta((size_t) head_dim);
        for (int64_t h = h0; h < h1; ++h) {
            float* S = st.s.data() + (size_t) h * (size_t) state_dim * (size_t) head_dim;
            const float* kh = k + (size_t) h * (size_t) state_dim;
            const float* qh = q + (size_t) h * (size_t) state_dim;
            const float* vh = v + (size_t) h * (size_t) head_dim;
            float* oh = out + (size_t) h * (size_t) head_dim;
            const float g = std::exp(decay[h]);
            const float b = beta[h];

            // 1) Decay the state in place, BEFORE contracting against k
            for (int64_t i = 0; i < state_dim * head_dim; ++i) S[i] *= g;

            // 2) kv_mem[j] = sum_d S[d][j] * k[d];  delta = beta * (v - kv_mem).
            // Row-wise accumulation (d ascending per j, same order as the
            // column-wise form) so the inner loop vectorizes over j.
            std::fill(delta.begin(), delta.end(), 0.0f);
            for (int64_t d = 0; d < state_dim; ++d) {
                const float kd = kh[d];
                const float* row = S + (size_t) d * (size_t) head_dim;
                for (int64_t j = 0; j < head_dim; ++j) delta[(size_t) j] += row[j] * kd;
            }
            for (int64_t j = 0; j < head_dim; ++j) delta[(size_t) j] = b * (vh[j] - delta[(size_t) j]);

            // 3) Rank-1 update: S[d][j] += k[d] * delta[j].
            for (int64_t d = 0; d < state_dim; ++d) {
                const float kd = kh[d];
                float* row = S + (size_t) d * (size_t) head_dim;
                for (int64_t j = 0; j < head_dim; ++j) row[j] += kd * delta[(size_t) j];
            }

            // 4) out[j] = sum_d S_new[d][j] * q[d]. (Row-wise, d ascending:
            // same per-j summation order as the column-wise form.)
            std::fill(oh, oh + head_dim, 0.0f);
            for (int64_t d = 0; d < state_dim; ++d) {
                const float qd = qh[d];
                const float* row = S + (size_t) d * (size_t) head_dim;
                for (int64_t j = 0; j < head_dim; ++j) oh[j] += row[j] * qd;
            }
        }
    };
    parallel_for(heads, heads * state_dim * head_dim, heads_range);
}

void causal_conv1d_step(const float* x, const float* w, const float* bias,
                        float* hist /* [channels][kernel-1], oldest first */, float* out,
                        int64_t channels, int64_t kernel) {
    if (channels <= 0 || kernel <= 0 || x == nullptr || w == nullptr || out == nullptr) return;
    const int64_t hist_len = kernel - 1;
    // Channels are independent (own hist row); parallelize over channels.
    parallel_for(channels, channels * kernel, [&](int64_t c0, int64_t c1) {
        for (int64_t c = c0; c < c1; ++c) {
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
    });
}

}  // namespace sm89::kernels
