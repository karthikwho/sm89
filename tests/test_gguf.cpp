// Self-contained tests: builds a synthetic GGUF v3 fixture (F32 + Q8_0 +
// Q4_K + Q5_K tensors with hand-computed expected values), then exercises
// the loader and dequantizers. No model file or network needed (CI-safe).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "sm89/dequant.hpp"
#include "sm89/gguf.hpp"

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

static bool near(float a, float b) { return std::fabs(a - b) < 1e-6f; }

struct Buf {
    std::vector<uint8_t> b;
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back((uint8_t) (v >> (8 * i))); }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back((uint8_t) (v >> (8 * i))); }
    void raw(const void* p, size_t n) { const auto* c = (const uint8_t*) p; b.insert(b.end(), c, c + n); }
    void str(const char* s) {
        u64(std::strlen(s));
        raw(s, std::strlen(s));
    }
    void pad_to(size_t align) { while (b.size() % align) b.push_back(0); }
};

static void write_fixture(const char* path) {
    // Tensor payloads.
    float f32_vals[4] = {1.5f, -2.25f, 3.0f, 4.0f};
    uint8_t q8_block[34] = {};
    uint16_t* q8_d = (uint16_t*) q8_block;
    *q8_d = 0x3800;  // f16 0.5
    for (int i = 0; i < 32; ++i) q8_block[2 + i] = (uint8_t) (int8_t) (i - 16);

    uint8_t q4k[144] = {};
    *(uint16_t*) (q4k + 0) = 0x3c00;  // d = 1.0
    *(uint16_t*) (q4k + 2) = 0x3800;  // dmin = 0.5
    // scales encode sc=2, m=1 for all 8 sub-blocks (ggml packing inverse):
    // j<4: scales[j]=sc, scales[j+4]=m; j>=4 carry high bits in scales[8..11]/top bits.
    uint8_t* qs4 = q4k + 4;
    for (int j = 0; j < 4; ++j) { qs4[j] = 2; qs4[j + 4] = 1; }
    for (int j = 4; j < 8; ++j) qs4[j + 4] = (2 & 0xF) | ((1 & 0xF) << 4);
    std::memset(q4k + 16, 0x88, 128);  // nibbles 8,8 -> value 2*8 - 0.5*1 = 15.5

    uint8_t q5k[176] = {};
    *(uint16_t*) (q5k + 0) = 0x3c00;  // d = 1.0
    *(uint16_t*) (q5k + 2) = 0x0000;  // dmin = 0
    uint8_t* ss5 = q5k + 4;
    for (int j = 0; j < 4; ++j) { ss5[j] = 1; ss5[j + 4] = 0; }
    for (int j = 4; j < 8; ++j) ss5[j + 4] = 1;
    std::memset(q5k + 16, 0xFF, 32);    // qh: all high bits set -> +16 everywhere
    std::memset(q5k + 48, 0x21, 128);   // qs: low nibble 1, high nibble 2

    struct T {
        const char* name;
        uint64_t dim0;
        uint32_t type;
        const uint8_t* data;
        uint64_t bytes;
    };
    const T tensors[4] = {
        {"w_f32", 4, 0, (const uint8_t*) f32_vals, 16},
        {"w_q8", 32, 8, q8_block, 34},
        {"w_q4k", 256, 12, q4k, 144},
        {"w_q5k", 256, 13, q5k, 176},
    };

    Buf head;
    head.raw("GGUF", 4);
    head.u32(3);       // version
    head.u64(4);       // n_tensors
    head.u64(2);       // n_kv
    head.str("general.architecture");
    head.u32(8);  // string
    head.str("testarch");
    head.str("general.alignment");
    head.u32(4);  // u32
    head.u32(32);

    Buf infos;
    uint64_t off = 0;
    for (const auto& t : tensors) {
        infos.str(t.name);
        infos.u32(1);
        infos.u64(t.dim0);
        infos.u32(t.type);
        infos.u64(off);
        off += t.bytes;
    }
    Buf file;
    file.raw(head.b.data(), head.b.size());
    file.raw(infos.b.data(), infos.b.size());
    file.pad_to(32);
    for (const auto& t : tensors) file.raw(t.data, (size_t) t.bytes);

    std::ofstream out(path, std::ios::binary);
    out.write((const char*) file.b.data(), (std::streamsize) file.b.size());
}

int main() {
    const char* path = "/tmp/sm89-test-fixture.gguf";
    write_fixture(path);

    sm89::GgufFile f;
    f.open(path);
    CHECK(f.version() == 3, "version");
    CHECK(f.alignment() == 32, "alignment");
    CHECK(f.tensors().size() == 4, "tensor count");
    const auto* arch = f.find_metadata("general.architecture");
    CHECK(arch != nullptr && arch->is_string() && arch->as_string() == "testarch", "arch metadata");
    CHECK(f.find_tensor("nope") == nullptr, "missing tensor");

    std::vector<float> out(256);

    const auto* t_f32 = f.find_tensor("w_f32");
    CHECK(t_f32 != nullptr && t_f32->num_elements() == 4, "w_f32 info");
    sm89::dequantize_row(f.tensor_data(*t_f32), t_f32->type, 4, out.data());
    CHECK(near(out[0], 1.5f) && near(out[1], -2.25f) && near(out[2], 3.0f) && near(out[3], 4.0f),
          "w_f32 values");

    const auto* t_q8 = f.find_tensor("w_q8");
    CHECK(t_q8 != nullptr && t_q8->num_elements() == 32, "w_q8 info");
    sm89::dequantize_row(f.tensor_data(*t_q8), t_q8->type, 32, out.data());
    bool ok = true;
    for (int i = 0; i < 32; ++i) ok = ok && near(out[i], (i - 16) * 0.5f);
    CHECK(ok, "w_q8 values");

    const auto* t_q4 = f.find_tensor("w_q4k");
    CHECK(t_q4 != nullptr && t_q4->num_elements() == 256, "w_q4k info");
    sm89::dequantize_row(f.tensor_data(*t_q4), t_q4->type, 256, out.data());
    ok = true;
    for (int i = 0; i < 256; ++i) ok = ok && near(out[i], 15.5f);
    CHECK(ok, "w_q4k values (expect d*sc*8 - dmin*m = 15.5)");

    const auto* t_q5 = f.find_tensor("w_q5k");
    CHECK(t_q5 != nullptr && t_q5->num_elements() == 256, "w_q5k info");
    sm89::dequantize_row(f.tensor_data(*t_q5), t_q5->type, 256, out.data());
    ok = true;
    for (int g = 0; g < 4; ++g)
        for (int i = 0; i < 32; ++i) ok = ok && near(out[g * 64 + i], 17.0f) && near(out[g * 64 + 32 + i], 18.0f);
    CHECK(ok, "w_q5k values (expect lows 17, highs 18)");

    bool threw = false;
    try {
        sm89::dequantize_row(out.data(), 2 /* Q4_0 unsupported */, 4, out.data());
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw, "unsupported type throws");

    {
        std::ofstream bad("/tmp/sm89-test-bad.gguf", std::ios::binary);
        bad << "NOPE not a gguf file at all";
    }
    threw = false;
    try {
        sm89::GgufFile bf;
        bf.open("/tmp/sm89-test-bad.gguf");
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw, "bad magic throws");

    std::printf("%d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
