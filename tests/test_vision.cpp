// Vision preprocessing + encoder smoke tests. fit_size/canvas cases are
// Basalt-Ada's published test vectors (tests/vision/preprocess_test.cpp,
// transformers smart_resize + Pillow bicubic references).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "sm89/vision.hpp"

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

int main() {
    using namespace sm89::vision;
    const Geometry g{16, 2, 8, 4096};
    struct Case {
        int w, h, ow, oh;
    };
    const Case cases[] = {
        {1280, 720, 1280, 704},   {720, 1280, 704, 1280}, {784, 784, 768, 768},
        {752, 752, 768, 768},     {400, 400, 384, 384},   {1920, 1080, 1920, 1088},
        {3840, 2160, 2720, 1536}, {67, 47, 128, 96},      {1000, 10, 928, 32},
        {2872, 16, 1216, 32},     {2721, 1595, 2656, 1536}, {90, 5, 384, 32},
    };
    for (const Case& c : cases) {
        const Size got = fit_size(c.w, c.h, g);
        if (got.w != c.ow || got.h != c.oh)
            std::printf("fit_size %dx%d -> %dx%d want %dx%d\n", c.w, c.h, got.w, got.h, c.ow, c.oh);
        CHECK(got.w == c.ow && got.h == c.oh, "fit_size case");
    }

    // to_canvas 13x7 -> 6x10 must reproduce Pillow bicubic bytes exactly.
    Image src{13, 7, std::vector<uint8_t>(13 * 7 * 3)};
    for (int y = 0; y < src.h; ++y)
        for (int x = 0; x < src.w; ++x)
            for (int ch = 0; ch < 3; ++ch)
                src.rgb[((size_t) y * src.w + x) * 3 + ch] =
                    (uint8_t) ((x * 7 + y * 13 + ch * 50 + (x * y) % 31) & 255);
    const std::vector<uint8_t> want = {
        3,  53, 103,  18,  68, 118,  33,  83, 133,  49,  99, 149,  64, 114, 164,  79, 129, 179,
        11,  61, 111,  27,  77, 127,  42,  92, 142,  59, 109, 159,  75, 125, 175,  91, 141, 191,
        22,  72, 122,  39,  89, 139,  57, 107, 157,  75, 125, 175,  93, 143, 193, 111, 161, 211,
        31,  81, 131,  49,  99, 149,  69, 119, 169,  89, 139, 189, 109, 159, 209, 127, 177, 227,
        40,  90, 140,  60, 110, 160,  82, 132, 182, 104, 154, 204, 126, 176, 226, 126, 176, 226,
        50, 100, 150,  72, 122, 172,  95, 145, 195, 114, 164, 214, 129, 179, 229, 131, 181, 240,
        60, 110, 160,  83, 133, 183, 108, 158, 208, 120, 170, 220, 122, 172, 222, 147, 197, 241,
        70, 120, 170,  94, 144, 194, 121, 171, 221, 124, 174, 226, 139, 189, 244, 166, 216,  91,
        80, 130, 180, 107, 157, 207, 131, 181, 231, 132, 182, 234, 157, 207, 151, 171, 221,  15,
        87, 137, 187, 115, 165, 215, 136, 186, 236, 139, 189, 240, 168, 218,  43, 168, 218,   2,
    };
    const Image got = to_canvas(src, {6, 10});
    CHECK(got.w == 6 && got.h == 10 && got.rgb == want, "to_canvas 13x7 -> 6x10 Pillow bytes");

    // Encoder smoke on a small solid image (skipped without mmproj).
    const char* mmproj = std::getenv("SM89_MMPROJ");
    std::string path = mmproj ? mmproj
                              : std::string(std::getenv("HOME") ? std::getenv("HOME") : "") +
                                    "/models/Qwen4-35B-A3B/UD-Q4_K_S/mmproj-F16.gguf";
    VisionEncoder enc;
    std::string err;
    if (!enc.load(path, err)) {
        std::printf("SKIP encoder smoke (mmproj unavailable: %s)\n", err.c_str());
    } else {
        Image img{64, 64, std::vector<uint8_t>((size_t) 64 * 64 * 3)};
        for (size_t i = 0; i < img.rgb.size(); i += 3) {
            img.rgb[i] = 200;
            img.rgb[i + 1] = 40;
            img.rgb[i + 2] = 40;
        }
        std::vector<float> rows;
        int nx = 0, ny = 0;
        const bool ok = enc.encode(img, rows, nx, ny, err);
        CHECK(ok, "encoder smoke encode");
        if (ok) {
            std::printf("encoder smoke: nx=%d ny=%d rows=%zu\n", nx, ny, rows.size());
            // fit_size upscales 64x64 to 96x96 (min_tokens=8): 3x3 grid.
            CHECK(nx == 3 && ny == 3 && rows.size() == (size_t) 9 * 2048, "encoder output shape");
            bool finite = true;
            for (float v : rows)
                if (!std::isfinite(v)) finite = false;
            CHECK(finite, "encoder output finite");
        }
    }

    std::printf("%d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
