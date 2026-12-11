// Qwen3-VL vision encoder for SM89 (CPU forward).
// Preprocessing follows Basalt-Ada src/vision/preprocess.cpp semantics
// (fit_size arithmetic, Pillow bicubic taps, merge-order patchify);
// encoder follows llama.cpp/Basalt qwen3vl semantics (summed temporal
// patch taps, bilinear-resized learned pos emb (align_corners), 2D RoPE,
// 27 pre-norm blocks, dense attention, 2x2 merger MLP). See
// docs/OPTIMIZATIONS.md / THIRD_PARTY.md for provenance.
#include "sm89/vision.hpp"

#include <algorithm>
#include <cmath>
#include <csetjmp>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>

#include "sm89/dequant.hpp"
#include "sm89/kernels.hpp"

namespace sm89::vision {
namespace {

constexpr int kBits = 22;

double cubic(double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

struct Taps {
    int ksize = 0;
    std::vector<int> start, count;
    std::vector<int32_t> w;
};

Taps make_taps(int in, int out) {
    const double scale = (double) in / out;
    const double fscale = std::max(1.0, scale);
    const double support = 2.0 * fscale;
    Taps t;
    t.ksize = (int) std::ceil(support) * 2 + 1;
    t.start.resize(out);
    t.count.resize(out);
    t.w.assign((size_t) out * t.ksize, 0);
    std::vector<double> tmp(t.ksize);
    for (int o = 0; o < out; ++o) {
        const double center = (o + 0.5) * scale;
        int lo = (int) (center - support + 0.5);
        int hi = (int) (center + support + 0.5);
        lo = std::max(lo, 0);
        hi = std::min(hi, in) - lo;
        const double ss = 1.0 / fscale;
        double sum = 0.0;
        for (int i = 0; i < hi; ++i) {
            tmp[i] = cubic((i + lo - center + 0.5) * ss);
            sum += tmp[i];
        }
        for (int i = 0; i < hi; ++i) {
            const double v = sum != 0.0 ? tmp[i] / sum : tmp[i];
            const double s = v * (double) (1 << kBits);
            t.w[(size_t) o * t.ksize + i] = (int32_t) (s + (v < 0 ? -0.5 : 0.5));
        }
        t.start[o] = lo;
        t.count[o] = hi;
    }
    return t;
}

uint8_t clip8(int v) { return (uint8_t) (v < 0 ? 0 : v > 255 ? 255 : v); }

std::vector<uint8_t> resample_x(const uint8_t* src, int iw, int ih, int ow, const Taps& t) {
    std::vector<uint8_t> dst((size_t) ow * ih * 3);
    for (int y = 0; y < ih; ++y) {
        const uint8_t* row = src + (size_t) y * iw * 3;
        uint8_t* d = dst.data() + (size_t) y * ow * 3;
        for (int x = 0; x < ow; ++x) {
            const int32_t* k = &t.w[(size_t) x * t.ksize];
            const uint8_t* p = row + (size_t) t.start[x] * 3;
            int32_t s0 = 1 << (kBits - 1), s1 = s0, s2 = s0;
            for (int i = 0; i < t.count[x]; ++i, p += 3) {
                s0 += p[0] * k[i];
                s1 += p[1] * k[i];
                s2 += p[2] * k[i];
            }
            d[x * 3] = clip8(s0 >> kBits);
            d[x * 3 + 1] = clip8(s1 >> kBits);
            d[x * 3 + 2] = clip8(s2 >> kBits);
        }
    }
    return dst;
}

std::vector<uint8_t> resample_y(const uint8_t* src, int iw, int oh, const Taps& t) {
    const size_t row = (size_t) iw * 3;
    std::vector<uint8_t> dst(row * oh);
    std::vector<int32_t> acc(row);
    for (int y = 0; y < oh; ++y) {
        std::fill(acc.begin(), acc.end(), 1 << (kBits - 1));
        const int32_t* k = &t.w[(size_t) y * t.ksize];
        for (int i = 0; i < t.count[y]; ++i) {
            const uint8_t* s = src + (size_t) (t.start[y] + i) * row;
            for (size_t j = 0; j < row; ++j) acc[j] += s[j] * k[i];
        }
        for (size_t j = 0; j < row; ++j) dst[(size_t) y * row + j] = clip8(acc[j] >> kBits);
    }
    return dst;
}

Image resize_bicubic(const Image& s, int ow, int oh) {
    Image d;
    d.w = ow;
    d.h = oh;
    const bool hx = ow != s.w, hy = oh != s.h;
    if (hx && hy) {
        const auto mid = resample_x(s.rgb.data(), s.w, s.h, ow, make_taps(s.w, ow));
        d.rgb = resample_y(mid.data(), ow, oh, make_taps(s.h, oh));
    } else if (hx) {
        d.rgb = resample_x(s.rgb.data(), s.w, s.h, ow, make_taps(s.w, ow));
    } else if (hy) {
        d.rgb = resample_y(s.rgb.data(), s.w, oh, make_taps(s.h, oh));
    } else {
        d.rgb = s.rgb;
    }
    return d;
}

// --- PNG decode via zlib inflate (dlopen libz; no link-time dependency) ---
struct ZStream {
    const uint8_t* next_in = nullptr;
    uint32_t avail_in = 0;
    uint64_t total_in = 0;
    uint8_t* next_out = nullptr;
    uint32_t avail_out = 0;
    uint64_t total_out = 0;
    const char* msg = nullptr;
    void* state = nullptr;
    void* zalloc = nullptr;
    void* zfree = nullptr;
    void* opaque = nullptr;
    int data_type = 0;
    uint64_t adler = 0;
    uint64_t reserved = 0;
};

struct ZApi {
    void* handle = nullptr;
    const char* (*zlib_version)() = nullptr;
    int (*inflate_init_)(ZStream*, const char*, int) = nullptr;
    int (*inflate)(ZStream*, int) = nullptr;
    int (*inflate_end)(ZStream*) = nullptr;
    bool ok = false;
};

const ZApi& z_api() {
    static ZApi a = [] {
        ZApi api;
        const char* names[] = {"libz.so.1", "libz.so"};
        for (const char* n : names) {
            api.handle = dlopen(n, RTLD_NOW | RTLD_GLOBAL);
            if (api.handle) break;
        }
        if (!api.handle) return api;
        api.zlib_version = (decltype(api.zlib_version)) dlsym(api.handle, "zlibVersion");
        api.inflate_init_ = (decltype(api.inflate_init_)) dlsym(api.handle, "inflateInit_");
        api.inflate = (decltype(api.inflate)) dlsym(api.handle, "inflate");
        api.inflate_end = (decltype(api.inflate_end)) dlsym(api.handle, "inflateEnd");
        api.ok = api.zlib_version && api.inflate_init_ && api.inflate && api.inflate_end;
        return api;
    }();
    return a;
}

bool zlib_inflate_all(const uint8_t* src, size_t src_len, std::vector<uint8_t>& out) {
    const ZApi& api = z_api();
    if (!api.ok) return false;
    ZStream zs{};
    zs.next_in = src;
    zs.avail_in = (uint32_t) src_len;
    if (api.inflate_init_(&zs, api.zlib_version(), (int) sizeof(ZStream)) != 0) return false;
    out.clear();
    std::vector<uint8_t> chunk(1 << 16);
    int rc = 0;
    do {
        zs.next_out = chunk.data();
        zs.avail_out = (uint32_t) chunk.size();
        rc = api.inflate(&zs, 0);
        const size_t have = chunk.size() - zs.avail_out;
        out.insert(out.end(), chunk.begin(), chunk.begin() + have);
        if (rc != 0 && rc != 1) break;  // Z_OK=0, Z_STREAM_END=1
    } while (rc == 0);
    api.inflate_end(&zs);
    return rc == 1;
}

uint32_t be32(const uint8_t* p) { return ((uint32_t) p[0] << 24) | (p[1] << 16) | (p[2] << 8) | p[3]; }

}  // namespace

bool decode_png(const uint8_t* data, size_t len, Image& out, std::string& err) {
    static const uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (len < 8 || std::memcmp(data, kSig, 8) != 0) {
        err = "not a PNG file";
        return false;
    }
    uint32_t w = 0, h = 0;
    int bit_depth = 0, color_type = -1, interlace = 0;
    std::vector<uint8_t> idat, plte;
    size_t pos = 8;
    bool have_ihdr = false, have_iend = false;
    while (pos + 12 <= len) {
        const uint32_t clen = be32(data + pos);
        const char* ctype = (const char*) (data + pos + 4);
        if (pos + 12 + clen > len) {
            err = "truncated PNG chunk";
            return false;
        }
        const uint8_t* cdata = data + pos + 8;
        if (std::memcmp(ctype, "IHDR", 4) == 0) {
            if (clen < 13) {
                err = "short IHDR";
                return false;
            }
            w = be32(cdata);
            h = be32(cdata + 4);
            bit_depth = cdata[8];
            color_type = cdata[9];
            interlace = cdata[12];
            have_ihdr = true;
        } else if (std::memcmp(ctype, "PLTE", 4) == 0) {
            plte.assign(cdata, cdata + clen);
        } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
            idat.insert(idat.end(), cdata, cdata + clen);
        } else if (std::memcmp(ctype, "IEND", 4) == 0) {
            have_iend = true;
            break;
        }
        pos += 12 + clen;
    }
    if (!have_ihdr || !have_iend) {
        err = "missing IHDR/IEND";
        return false;
    }
    if (interlace != 0) {
        err = "interlaced PNG not supported (v1)";
        return false;
    }
    if ((double) w * (double) h > 64.0 * 1024 * 1024) {
        err = "image exceeds 64MP guard";
        return false;
    }
    int channels = 0;
    switch (color_type) {
        case 0: channels = 1; break;
        case 2: channels = 3; break;
        case 3: channels = 1; break;
        case 4: channels = 2; break;
        case 6: channels = 4; break;
        default:
            err = "unsupported PNG color type";
            return false;
    }
    if (bit_depth != 8 && bit_depth != 16) {
        err = "unsupported PNG bit depth (v1: 8/16)";
        return false;
    }
    const int bps = bit_depth / 8;
    const size_t rowbytes = (size_t) w * channels * bps;
    std::vector<uint8_t> raw;
    if (!zlib_inflate_all(idat.data(), idat.size(), raw)) {
        err = "zlib inflate failed (libz unavailable or corrupt IDAT)";
        return false;
    }
    if (raw.size() < h * (rowbytes + 1)) {
        err = "short inflated data";
        return false;
    }
    out.w = (int) w;
    out.h = (int) h;
    out.rgb.assign((size_t) w * h * 3, 0);
    std::vector<uint8_t> prev(rowbytes, 0), cur(rowbytes);
    const int bpp = channels * bps;
    auto paeth = [](int a, int b, int c) {
        const int p = a + b - c;
        const int pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
        return (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
    };
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* src_row = raw.data() + (size_t) y * (rowbytes + 1) + 1;
        const int filter = raw[(size_t) y * (rowbytes + 1)];
        for (size_t i = 0; i < rowbytes; ++i) {
            const int a = i >= (size_t) bpp ? cur[i - bpp] : 0;
            const int b = prev[i];
            const int c = i >= (size_t) bpp ? prev[i - bpp] : 0;
            int pred = 0;
            switch (filter) {
                case 0: pred = 0; break;
                case 1: pred = a; break;
                case 2: pred = b; break;
                case 3: pred = (a + b) / 2; break;
                case 4: pred = paeth(a, b, c); break;
                default:
                    err = "bad PNG filter";
                    return false;
            }
            cur[i] = (uint8_t) (src_row[i] + pred);
        }
        for (uint32_t x = 0; x < w; ++x) {
            uint8_t* dst = out.rgb.data() + ((size_t) y * w + x) * 3;
            const uint8_t* px = cur.data() + (size_t) x * channels * bps;
            auto sample = [&](int ch) -> uint8_t { return px[ch * bps]; };  // high byte for 16-bit
            if (color_type == 0) {
                dst[0] = dst[1] = dst[2] = sample(0);
            } else if (color_type == 2) {
                dst[0] = sample(0);
                dst[1] = sample(1);
                dst[2] = sample(2);
            } else if (color_type == 3) {
                const size_t pi = (size_t) sample(0) * 3;
                if (pi + 2 >= plte.size()) {
                    err = "palette index out of range";
                    return false;
                }
                dst[0] = plte[pi];
                dst[1] = plte[pi + 1];
                dst[2] = plte[pi + 2];
            } else if (color_type == 4) {
                dst[0] = dst[1] = dst[2] = sample(0);
            } else {
                dst[0] = sample(0);
                dst[1] = sample(1);
                dst[2] = sample(2);
            }
        }
        prev = cur;
    }
    return true;
}

Size fit_size(int w, int h, const Geometry& g) {
    const int f = g.patch * g.merge;
    const int64_t min_px = (int64_t) g.min_tokens * f * f;
    const int64_t max_px = (int64_t) g.max_tokens * f * f;
    auto round_f = [f](double x) { return (int) std::nearbyint(x / (double) f) * f; };
    auto ceil_f = [f](double x) { return (int) std::ceil(x / (double) f) * f; };
    auto floor_f = [f](double x) { return (int) std::floor(x / (double) f) * f; };
    int wb = round_f((double) w), hb = round_f((double) h);
    if ((int64_t) hb * wb > max_px) {
        const double beta = std::sqrt((double) h * (double) w / (double) max_px);
        hb = std::max(f, floor_f((double) h / beta));
        wb = std::max(f, floor_f((double) w / beta));
    } else if ((int64_t) hb * wb < min_px) {
        const double beta = std::sqrt((double) min_px / ((double) h * (double) w));
        hb = ceil_f((double) h * beta);
        wb = ceil_f((double) w * beta);
    }
    return {wb, hb};
}

Image resize_bicubic_to(const Image& src, int w, int h) { return resize_bicubic(src, w, h); }

Image to_canvas(const Image& src, Size target) { return resize_bicubic(src, target.w, target.h); }

void patchify_image(const Image& canvas, const Geometry& g, std::vector<float>& out) {
    const int P = g.patch, gx = canvas.w / P, gy = canvas.h / P, m = g.merge;
    const size_t n = (size_t) canvas.w * canvas.h;
    std::vector<float> planar(n * 3);
    for (size_t i = 0; i < n; ++i)
        for (int ch = 0; ch < 3; ++ch)
            planar[ch * n + i] = ((float) canvas.rgb[i * 3 + ch] / 255.0f - 0.5f) / 0.5f;
    const size_t plane = n, row = (size_t) 3 * P * P;
    out.assign((size_t) gx * gy * row, 0.0f);
    size_t idx = 0;
    for (int yb = 0; yb < gy; yb += m)
        for (int xb = 0; xb < gx; xb += m)
            for (int dy = 0; dy < m; ++dy)
                for (int dx = 0; dx < m; ++dx, ++idx) {
                    float* d = &out[idx * row];
                    for (int c = 0; c < 3; ++c)
                        for (int ky = 0; ky < P; ++ky)
                            std::copy_n(&planar[c * plane + (size_t) ((yb + dy) * P + ky) * canvas.w +
                                                  (xb + dx) * P],
                                        P, d + ((size_t) c * P + ky) * P);
                }
}

// ---------------- encoder ----------------

struct VisionEncoder::Impl {
    GgufFile file;
    bool loaded = false;
    int width = 1152, ffn = 4304, blocks = 27, heads = 16, head_dim = 72, proj = 2048;
    std::vector<float> wpatch_sum;  // [1152][768]
    const float* pos_table = nullptr;  // [2304][1152] F32 in mmap
    // per-block tensor pointers (into mmap)
    struct Block {
        const uint8_t* qkv_w = nullptr;
        uint32_t qkv_type = 1;
        const float *qkv_b = nullptr, *out_w_bias = nullptr, *ln1_w = nullptr, *ln1_b = nullptr,
                    *ln2_w = nullptr, *ln2_b = nullptr, *up_b = nullptr, *down_b = nullptr;
        const uint8_t* out_w = nullptr;
        uint32_t out_type = 1;
        const uint8_t* up_w = nullptr;
        uint32_t up_type = 1;
        const uint8_t* down_w = nullptr;
        uint32_t down_type = 1;
        const float *patch_b_unused = nullptr;
    };
    std::vector<Block> blk;
    const float *post_w = nullptr, *post_b = nullptr, *patch_bias = nullptr;
    const uint8_t *mm0_w = nullptr, *mm2_w = nullptr;
    uint32_t mm0_type = 1, mm2_type = 1;
    const float *mm0_b = nullptr, *mm2_b = nullptr;
};

VisionEncoder::VisionEncoder() : impl_(std::make_unique<Impl>()) {}
VisionEncoder::~VisionEncoder() = default;

namespace {

void layer_norm_rows(float* x, const float* w, const float* b, int64_t n, int64_t dim, float eps) {
    kernels::parallel_for_chunks(n, n * dim, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            float* row = x + (size_t) r * dim;
            double mean = 0.0;
            for (int64_t i = 0; i < dim; ++i) mean += row[i];
            mean /= (double) dim;
            double var = 0.0;
            for (int64_t i = 0; i < dim; ++i) {
                const double d = (double) row[i] - mean;
                var += d * d;
            }
            var /= (double) dim;
            const float inv = (float) (1.0 / std::sqrt(var + (double) eps));
            const float mf = (float) mean;
            for (int64_t i = 0; i < dim; ++i) row[i] = (row[i] - mf) * inv * w[i] + b[i];
        }
    });
}

float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + std::tanh(0.79788456080286535587989211986876f * x *
                                        (1.0f + 0.044715f * x * x)));
}

// Y[n][rows] = X[n][cols] . W[rows][cols]^T (+bias[row]); W is GGUF F16
// [cols, rows]: dequantized once per call, then matvec_batch over tiles.
void gemm_f16(const float* X, int64_t n, int64_t cols, const uint8_t* wgt, uint32_t wtype,
              int64_t rows, const float* bias, float* Y) {
    std::vector<float> Wmat((size_t) rows * cols);
    for (int64_t r = 0; r < rows; ++r)
        dequantize_row(wgt + (size_t) r * (size_t) cols * (wtype == 1 ? 2 : 4), wtype, cols,
                       Wmat.data() + (size_t) r * cols);
    const int64_t tile = 128;
    for (int64_t base = 0; base < n; base += tile) {
        const int64_t tn = std::min(tile, n - base);
        kernels::matvec_batch(reinterpret_cast<const uint8_t*>(Wmat.data()), 0, rows, cols,
                              X + (size_t) base * cols, tn, Y + (size_t) base * rows);
    }
    if (bias) {
        kernels::parallel_for_chunks(n, n * rows, [&](int64_t p0, int64_t p1) {
            for (int64_t p = p0; p < p1; ++p) {
                float* row = Y + (size_t) p * rows;
                for (int64_t i = 0; i < rows; ++i) row[i] += bias[i];
            }
        });
    }
}

}  // namespace

bool VisionEncoder::load(const std::string& mmproj_path, std::string& err) {
    Impl& im = *impl_;
    try {
        im.file.open(mmproj_path);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    auto tensor = [&](const std::string& name) -> const TensorInfo* {
        return im.file.find_tensor(name);
    };
    auto data_of = [&](const TensorInfo* t) -> const uint8_t* { return im.file.tensor_data(*t); };
    const int E = im.width;
    // patch sum (two temporal taps)
    const TensorInfo* p0 = tensor("v.patch_embd.weight");
    const TensorInfo* p1 = tensor("v.patch_embd.weight.1");
    const TensorInfo* pb = tensor("v.patch_embd.bias");
    const TensorInfo* pos = tensor("v.position_embd.weight");
    if (!p0 || !p1 || !pb || !pos) {
        err = "mmproj: missing patch/pos tensors";
        return false;
    }
    im.wpatch_sum.assign((size_t) E * 768, 0.0f);
    {
        std::vector<float> tmp(768);
        for (int r = 0; r < E; ++r) {
            float* dst = im.wpatch_sum.data() + (size_t) r * 768;
            dequantize_row(data_of(p0) + (size_t) r * 768 * 2, p0->type, 768, dst);
            dequantize_row(data_of(p1) + (size_t) r * 768 * 2, p1->type, 768, tmp.data());
            for (int i = 0; i < 768; ++i) dst[i] += tmp[i];
        }
    }
    im.patch_bias = (const float*) data_of(pb);
    im.pos_table = (const float*) data_of(pos);
    auto f32ptr = [&](const std::string& name) -> const float* {
        const TensorInfo* t = tensor(name);
        return t ? (const float*) data_of(t) : nullptr;
    };
    auto wptr = [&](const std::string& name, uint32_t& type) -> const uint8_t* {
        const TensorInfo* t = tensor(name);
        if (!t) return nullptr;
        type = t->type;
        return data_of(t);
    };
    im.post_w = f32ptr("v.post_ln.weight");
    im.post_b = f32ptr("v.post_ln.bias");
    im.mm0_w = wptr("mm.0.weight", im.mm0_type);
    im.mm2_w = wptr("mm.2.weight", im.mm2_type);
    im.mm0_b = f32ptr("mm.0.bias");
    im.mm2_b = f32ptr("mm.2.bias");
    if (!im.post_w || !im.mm0_w || !im.mm2_w) {
        err = "mmproj: missing merger tensors";
        return false;
    }
    im.blk.clear();
    for (int l = 0; l < im.blocks; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        Impl::Block b;
        b.qkv_w = wptr(p + "attn_qkv.weight", b.qkv_type);
        b.qkv_b = f32ptr(p + "attn_qkv.bias");
        b.out_w = wptr(p + "attn_out.weight", b.out_type);
        b.out_w_bias = f32ptr(p + "attn_out.bias");
        b.ln1_w = f32ptr(p + "ln1.weight");
        b.ln1_b = f32ptr(p + "ln1.bias");
        b.ln2_w = f32ptr(p + "ln2.weight");
        b.ln2_b = f32ptr(p + "ln2.bias");
        b.up_w = wptr(p + "ffn_up.weight", b.up_type);
        b.up_b = f32ptr(p + "ffn_up.bias");
        b.down_w = wptr(p + "ffn_down.weight", b.down_type);
        b.down_b = f32ptr(p + "ffn_down.bias");
        if (!b.qkv_w || !b.out_w || !b.up_w || !b.down_w || !b.ln1_w || !b.ln2_w) {
            err = "mmproj: missing block tensors at layer " + std::to_string(l);
            return false;
        }
        im.blk.push_back(b);
    }
    im.loaded = true;
    return true;
}

bool VisionEncoder::encode(const Image& img, std::vector<float>& out_rows, int& nx, int& ny,
                           std::string& err) {
    Impl& im = *impl_;
    if (!im.loaded) {
        err = "vision encoder not loaded";
        return false;
    }
    const Geometry g;
    const Size canvas = fit_size(img.w, img.h, g);
    const Image cv = to_canvas(img, canvas);
    std::vector<float> patches;
    patchify_image(cv, g, patches);
    const int gx = canvas.w / g.patch, gy = canvas.h / g.patch;
    const int64_t n = (int64_t) gx * gy;
    nx = canvas.w / (g.patch * g.merge);
    ny = canvas.h / (g.patch * g.merge);
    const int E = im.width, HD = im.head_dim, NH = im.heads;
    const float eps = 1e-6f;

    // patch embed: X = patches . wpatch_sum^T + bias
    std::vector<float> x((size_t) n * E);
    {
        const int64_t tile = 128;
        for (int64_t base = 0; base < n; base += tile) {
            const int64_t tn = std::min(tile, n - base);
            kernels::matvec_batch(reinterpret_cast<const uint8_t*>(im.wpatch_sum.data()), 0, E, 768,
                                  patches.data() + (size_t) base * 768, tn,
                                  x.data() + (size_t) base * E);
        }
    }
    kernels::parallel_for_chunks(n, n * E, [&](int64_t p0, int64_t p1) {
        for (int64_t p = p0; p < p1; ++p) {
            float* row = x.data() + (size_t) p * E;
            for (int i = 0; i < E; ++i) row[i] += im.patch_bias[i];
        }
    });
    // position embedding: bilinear resize 48x48 -> gx x gy (align_corners), merged-order patches
    {
        const int S = 48;
        auto axis_map = [](int i, int in_n, int out_n, float& frac, int& a0, int& a1) {
            double sf = (double) out_n / (double) in_n;
            if (out_n > 1 && in_n > 1) sf = (double) (out_n - 1) / (double) (in_n - 1);
            const double v = sf == 0.0 ? 0.0 : (double) i / sf;
            a0 = std::min(std::max((int) std::floor(v), 0), in_n - 1);
            a1 = std::min(a0 + 1, in_n - 1);
            frac = (float) std::min(std::max(v - a0, 0.0), 1.0);
        };
        kernels::parallel_for_chunks(n, n * E, [&](int64_t p0, int64_t p1) {
            const int mgx = gx / g.merge;
            for (int64_t t = p0; t < p1; ++t) {
                const int64_t grp = t / 4, r = t % 4;
                const int py = (int) (grp / mgx) * 2 + (int) (r / 2);
                const int px = (int) (grp % mgx) * 2 + (int) (r % 2);
                float fx, fy;
                int x0, x1, y0, y1;
                axis_map(px, S, gx, fx, x0, x1);
                axis_map(py, S, gy, fy, y0, y1);
                float* row = x.data() + (size_t) t * E;
                const float* p00 = im.pos_table + ((size_t) y0 * S + x0) * E;
                const float* p01 = im.pos_table + ((size_t) y0 * S + x1) * E;
                const float* p10 = im.pos_table + ((size_t) y1 * S + x0) * E;
                const float* p11 = im.pos_table + ((size_t) y1 * S + x1) * E;
                const float w00 = (1 - fx) * (1 - fy), w01 = fx * (1 - fy), w10 = (1 - fx) * fy,
                            w11 = fx * fy;
                for (int i = 0; i < E; ++i)
                    row[i] += p00[i] * w00 + p01[i] * w01 + p10[i] * w10 + p11[i] * w11;
            }
        });
    }
    if (std::getenv("SM89_VISION_DEBUG")) {
        std::fprintf(stderr, "vision embed row0: %.6g %.6g %.6g %.6g %.6g %.6g %.6g %.6g\n", x[0], x[1],
                     x[2], x[3], x[4], x[5], x[6], x[7]);
        double s = 0;
        for (size_t i = 0; i < x.size(); ++i) s += (double) x[i] * x[i];
        std::fprintf(stderr, "vision embed |x|=%.4f\n", std::sqrt(s));
    }
    // precompute 2D RoPE cos/sin per patch: pairs 0..17 use py, 18..35 use px
    std::vector<float> rcos((size_t) n * 36), rsin((size_t) n * 36);
    {
        double inv_freq[18];
        for (int j = 0; j < 18; ++j) inv_freq[j] = std::pow(10000.0, -2.0 * j / 36.0);
        const int mgx = gx / g.merge;
        for (int64_t t = 0; t < n; ++t) {
            const int64_t grp = t / 4, r = t % 4;
            const int py = (int) (grp / mgx) * 2 + (int) (r / 2);
            const int px = (int) (grp % mgx) * 2 + (int) (r % 2);
            for (int j = 0; j < 36; ++j) {
                const double coord = j < 18 ? py : px;
                const double ang = coord * inv_freq[j % 18];
                rcos[(size_t) t * 36 + j] = (float) std::cos(ang);
                rsin[(size_t) t * 36 + j] = (float) std::sin(ang);
            }
        }
    }
    auto apply_rope = [&](float* rows_data, int64_t stride_rows) {
        // rows_data[token][head*HD + elem], NEOX pairs (j, j+36)
        kernels::parallel_for_chunks(n * NH, n * NH * HD, [&](int64_t r0, int64_t r1) {
            for (int64_t rr = r0; rr < r1; ++rr) {
                const int64_t tok = rr / NH;
                float* row = rows_data + (size_t) tok * stride_rows + (size_t) (rr - tok * NH) * HD;
                const float* c = &rcos[(size_t) tok * 36];
                const float* s = &rsin[(size_t) tok * 36];
                for (int j = 0; j < 36; ++j) {
                    const float a = row[j], b = row[j + 36];
                    row[j] = a * c[j] - b * s[j];
                    row[j + 36] = a * s[j] + b * c[j];
                }
            }
        });
    };

    std::vector<float> h((size_t) n * E), qkv((size_t) n * 3 * E), attn((size_t) n * E),
        ff((size_t) n * im.ffn);
    const float attn_scale = 1.0f / std::sqrt((float) HD);
    for (int l = 0; l < im.blocks; ++l) {
        const Impl::Block& b = im.blk[(size_t) l];
        h = x;
        layer_norm_rows(h.data(), b.ln1_w, b.ln1_b, n, E, eps);
        if (std::getenv("SM89_VISION_DEBUG") && l == 0)
            std::fprintf(stderr, "blk0 ln1 row0: %.6g %.6g %.6g\n", h[0], h[1], h[2]);
        gemm_f16(h.data(), n, E, b.qkv_w, b.qkv_type, 3 * E, b.qkv_b, qkv.data());
        if (std::getenv("SM89_VISION_DEBUG") && l == 0)
            std::fprintf(stderr, "blk0 qkv row0 Q:%.6g %.6g %.6g %.6g K:%.6g %.6g %.6g %.6g\n", qkv[0],
                         qkv[1], qkv[2], qkv[3], qkv[E], qkv[E + 1], qkv[E + 2], qkv[E + 3]);
        // views: Q = qkv[0..E), K = [E..2E), V = [2E..3E) per token
        // RoPE on Q,K rows (strided views handled by gather into contiguous per-head planes below)
        std::vector<float> Q((size_t) n * E), K((size_t) n * E), V((size_t) n * E);
        for (int64_t t = 0; t < n; ++t) {
            std::memcpy(Q.data() + (size_t) t * E, qkv.data() + (size_t) t * 3 * E, (size_t) E * 4);
            std::memcpy(K.data() + (size_t) t * E, qkv.data() + (size_t) t * 3 * E + E, (size_t) E * 4);
            std::memcpy(V.data() + (size_t) t * E, qkv.data() + (size_t) t * 3 * E + 2 * E, (size_t) E * 4);
        }
        apply_rope(Q.data(), E);
        apply_rope(K.data(), E);
        if (std::getenv("SM89_VISION_DEBUG") && l == 0)
            std::fprintf(stderr, "blk0 rope Q:%.6g %.6g %.6g %.6g %.6g %.6g K:%.6g %.6g %.6g %.6g\n",
                         Q[0], Q[1], Q[2], Q[3], Q[36], Q[37], K[0], K[1], K[2], K[3]);
        // dense attention, query blocks of 64
        std::fill(attn.begin(), attn.end(), 0.0f);
        const int64_t qb = 64;
        for (int64_t base = 0; base < n; base += qb) {
            const int64_t tn = std::min(qb, n - base);
            std::vector<float> scores((size_t) tn * NH * n);
            kernels::parallel_for_chunks(tn * NH, (int64_t) tn * n * HD, [&](int64_t r0, int64_t r1) {
                for (int64_t rr = r0; rr < r1; ++rr) {
                    const int64_t qi = rr / NH, hd = rr - qi * NH;
                    const float* qrow = Q.data() + (size_t) (base + qi) * E + hd * HD;
                    float* srow = scores.data() + (size_t) rr * n;
                    for (int64_t c = 0; c < n; ++c) {
                        const float* krow = K.data() + (size_t) c * E + hd * HD;
                        float d = 0.0f;
                        for (int i = 0; i < HD; ++i) d += qrow[i] * krow[i];
                        srow[c] = d * attn_scale;
                    }
                }
            });
            if (std::getenv("SM89_VISION_DEBUG") && l == 0 && base == 0) {
                std::fprintf(stderr, "blk0 scores q0h0: %.6g %.6g %.6g %.6g %.6g %.6g %.6g %.6g\n", scores[0],
                             scores[1], scores[2], scores[3], scores[4], scores[5], scores[6], scores[7]);
            }
            for (int64_t i = 0; i < tn * NH; ++i)
                kernels::softmax(scores.data() + (size_t) i * n, n);
            kernels::parallel_for_chunks(tn * NH, (int64_t) tn * n * HD, [&](int64_t r0, int64_t r1) {
                for (int64_t rr = r0; rr < r1; ++rr) {
                    const int64_t qi = rr / NH, hd = rr - qi * NH;
                    float* orow = attn.data() + (size_t) (base + qi) * E + hd * HD;
                    const float* srow = scores.data() + (size_t) rr * n;
                    for (int64_t c = 0; c < n; ++c) {
                        const float wgt = srow[c];
                        if (wgt == 0.0f) continue;
                        const float* vrow = V.data() + (size_t) c * E + hd * HD;
                        for (int i = 0; i < HD; ++i) orow[i] += wgt * vrow[i];
                    }
                }
            });
        }
        if (std::getenv("SM89_VISION_DEBUG") && l == 0)
            std::fprintf(stderr, "blk0 attn row0: %.6g %.6g %.6g %.6g\n", attn[0], attn[1], attn[2], attn[3]);
        gemm_f16(attn.data(), n, E, b.out_w, b.out_type, E, b.out_w_bias, h.data());
        for (size_t i = 0; i < x.size(); ++i) x[i] += h[i];
        if (std::getenv("SM89_VISION_DEBUG") && l == 0)
            std::fprintf(stderr, "blk0 attn_res row0: %.6g %.6g %.6g\n", x[0], x[1], x[2]);
        h = x;
        layer_norm_rows(h.data(), b.ln2_w, b.ln2_b, n, E, eps);
        gemm_f16(h.data(), n, E, b.up_w, b.up_type, im.ffn, b.up_b, ff.data());
        kernels::parallel_for_chunks((int64_t) ff.size(), (int64_t) ff.size(), [&](int64_t i0, int64_t i1) {
            for (int64_t i = i0; i < i1; ++i) ff[(size_t) i] = gelu_tanh(ff[(size_t) i]);
        });
        gemm_f16(ff.data(), n, im.ffn, b.down_w, b.down_type, E, b.down_b, h.data());
        for (size_t i = 0; i < x.size(); ++i) x[i] += h[i];
        if (std::getenv("SM89_VISION_DEBUG")) {
            double s = 0;
            for (float v : x) s += (double) v * v;
            std::fprintf(stderr, "vision blk%d |x|=%.3f row0=%.5g %.5g %.5g\n", l, std::sqrt(s), x[0], x[1], x[2]);
        }
    }
    layer_norm_rows(x.data(), im.post_w, im.post_b, n, E, eps);
    const int64_t ntok = n / 4;
    std::vector<float> mid((size_t) ntok * 4 * E);
    gemm_f16(x.data(), ntok, 4 * E, im.mm0_w, im.mm0_type, 4 * E, im.mm0_b, mid.data());
    kernels::parallel_for_chunks((int64_t) mid.size(), (int64_t) mid.size(), [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i) mid[(size_t) i] = gelu_tanh(mid[(size_t) i]);
    });
    out_rows.assign((size_t) ntok * im.proj, 0.0f);
    gemm_f16(mid.data(), ntok, 4 * E, im.mm2_w, im.mm2_type, im.proj, im.mm2_b, out_rows.data());
    return true;
}

}  // namespace sm89::vision
