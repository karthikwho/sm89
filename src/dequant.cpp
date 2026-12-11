#include "sm89/dequant.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

namespace sm89 {
namespace {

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

// Unpack one (scale, min) pair from a Q4_K/Q5_K scales array (12 bytes, 8 pairs),
// following the ggml get_scale_min_k4 packing.
void scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block must be 34 bytes");
static_assert(sizeof(BlockQ4_K) == 144, "Q4_K block must be 144 bytes");
static_assert(sizeof(BlockQ5_K) == 176, "Q5_K block must be 176 bytes");

}  // namespace

uint64_t block_bytes(uint32_t type, uint64_t* elems_per_block) {
    switch (type) {
        case 0: *elems_per_block = 1; return 4;    // F32
        case 1: *elems_per_block = 1; return 2;    // F16
        case 8: *elems_per_block = 32; return 34;  // Q8_0
        case 12: *elems_per_block = 256; return 144;  // Q4_K
        case 13: *elems_per_block = 256; return 176;  // Q5_K
        case 14: *elems_per_block = 256; return 210;  // Q6_K
        case 20: *elems_per_block = 32; return 18;    // IQ4_NL
        case 23: *elems_per_block = 256; return 136;  // IQ4_XS
        case 30: *elems_per_block = 1; return 2;   // BF16
        default: throw std::runtime_error("dequant: unsupported ggml type " + std::to_string(type));
    }
}

void dequantize_row(const void* src, uint32_t type, int64_t n, float* dst) {
    uint64_t per_block = 0;
    (void) block_bytes(type, &per_block);
    if (n < 0 || (uint64_t) n % per_block != 0)
        throw std::runtime_error("dequant: element count " + std::to_string(n) +
                                 " is not a multiple of the block size");
    const int64_t nb = n / (int64_t) per_block;

    switch (type) {
        case 0:  // F32
            std::memcpy(dst, src, (size_t) n * 4);
            return;
        case 1: {  // F16
            const uint16_t* s = (const uint16_t*) src;
            for (int64_t i = 0; i < n; ++i) dst[i] = f16_to_f32(s[i]);
            return;
        }
        case 30: {  // BF16
            const uint16_t* s = (const uint16_t*) src;
            for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(s[i]);
            return;
        }
        case 8: {  // Q8_0
            const auto* b = (const BlockQ8_0*) src;
            for (int64_t i = 0; i < nb; ++i) {
                const float d = f16_to_f32(b[i].d);
                for (int j = 0; j < 32; ++j) dst[i * 32 + j] = b[i].qs[j] * d;
            }
            return;
        }
        case 12: {  // Q4_K
            const auto* b = (const BlockQ4_K*) src;
            for (int64_t i = 0; i < nb; ++i) {
                const float d = f16_to_f32(b[i].d);
                const float min = f16_to_f32(b[i].dmin);
                const uint8_t* q = b[i].qs;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    scale_min_k4(is + 0, b[i].scales, sc, m);
                    const float d1 = d * sc, m1 = min * m;
                    scale_min_k4(is + 1, b[i].scales, sc, m);
                    const float d2 = d * sc, m2 = min * m;
                    float* y = dst + i * 256 + j;
                    for (int l = 0; l < 32; ++l) y[l] = d1 * (q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; ++l) y[32 + l] = d2 * (q[l] >> 4) - m2;
                    q += 32;
                    is += 2;
                }
            }
            return;
        }
        case 13: {  // Q5_K
            const auto* b = (const BlockQ5_K*) src;
            for (int64_t i = 0; i < nb; ++i) {
                const float d = f16_to_f32(b[i].d);
                const float min = f16_to_f32(b[i].dmin);
                const uint8_t* ql = b[i].qs;
                const uint8_t* qh = b[i].qh;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    scale_min_k4(is + 0, b[i].scales, sc, m);
                    const float d1 = d * sc, m1 = min * m;
                    scale_min_k4(is + 1, b[i].scales, sc, m);
                    const float d2 = d * sc, m2 = min * m;
                    float* y = dst + i * 256 + j;
                    for (int l = 0; l < 32; ++l) y[l] = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
                    for (int l = 0; l < 32; ++l) y[32 + l] = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return;
        }
        case 14: {  // Q6_K
            for (int64_t i = 0; i < nb; ++i) {
                const uint8_t* blk = (const uint8_t*) src + (size_t) i * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* sc = (const int8_t*) (blk + 192);
                uint16_t dbits;
                std::memcpy(&dbits, blk + 208, 2);
                const float d = f16_to_f32(dbits);
                float* y = dst + i * 256;
                for (int p = 0; p < 256; ++p) {
                    const int chunk = p / 32, within = p % 32;
                    const int a = chunk / 4, rem = chunk % 4;
                    const int s = rem / 2, hi = rem % 2;
                    const int qlc = (ql[a * 64 + hi * 32 + within] >> (4 * s)) & 0xF;
                    const int qhc = (qh[a * 32 + within] >> (2 * (chunk % 4))) & 0x3;
                    y[p] = (float) ((qlc | (qhc << 4)) - 32) * (float) sc[p / 16] * d;
                }
            }
            return;
        }
        case 20: {  // IQ4_NL
            static constexpr int kVals[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                              1,    13,   25,   38,   53,   69,   89,   113};
            for (int64_t i = 0; i < nb; ++i) {
                const uint8_t* blk = (const uint8_t*) src + (size_t) i * 18;
                uint16_t dbits;
                std::memcpy(&dbits, blk, 2);
                const float d = f16_to_f32(dbits);
                const uint8_t* qs = blk + 2;
                float* y = dst + i * 32;
                for (int j = 0; j < 16; ++j) {
                    y[j] = d * (float) kVals[qs[j] & 0x0F];
                    y[j + 16] = d * (float) kVals[qs[j] >> 4];
                }
            }
            return;
        }
        case 23: {  // IQ4_XS
            static constexpr int kVals[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                              1,    13,   25,   38,   53,   69,   89,   113};
            for (int64_t i = 0; i < nb; ++i) {
                const uint8_t* blk = (const uint8_t*) src + (size_t) i * 136;
                uint16_t dbits, sh;
                std::memcpy(&dbits, blk, 2);
                std::memcpy(&sh, blk + 2, 2);
                const float d = f16_to_f32(dbits);
                const uint8_t* sl = blk + 4;
                const uint8_t* qs = blk + 8;
                float* y = dst + i * 256;
                for (int p = 0; p < 256; ++p) {
                    const int g = p / 32, within = p % 32;
                    const int sc6 = ((sl[g / 2] >> (4 * (g % 2))) & 0xF) | (((sh >> (2 * g)) & 0x3) << 4);
                    const int j = within % 16;
                    const uint8_t byte = qs[g * 16 + j];
                    const int nib = within < 16 ? (byte & 0xF) : (byte >> 4);
                    y[p] = d * (float) (sc6 - 32) * (float) kVals[nib];
                }
            }
            return;
        }
        default:
            throw std::runtime_error("dequant: unsupported ggml type " + std::to_string(type));
    }
}

}  // namespace sm89
