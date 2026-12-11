#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "sm89/gguf.hpp"

namespace sm89::vision {

struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;  // interleaved RGB8, row-major
};

struct Geometry {
    int patch = 16;
    int merge = 2;
    int min_tokens = 8;
    int max_tokens = 4096;
};

struct Size {
    int w = 0, h = 0;
};

// Basalt fit_size (smart_resize): canvas multiple of patch*merge within
// [min_tokens, max_tokens] merged-token area bounds. Exact arithmetic port.
Size fit_size(int w, int h, const Geometry& g);

// Pillow-style separable bicubic (Catmull-Rom a=-0.5) direct resize.
Image resize_bicubic_to(const Image& src, int w, int h);
Image to_canvas(const Image& src, Size target);

// Normalize to planar [3][H][W] with (v/255 - 0.5)/0.5, then patchify in
// 2x2 merge-group raster order: out is [n_patches][3*patch*patch].
void patchify_image(const Image& canvas, const Geometry& g, std::vector<float>& out);

// Decode a PNG from memory (libpng16 via dlopen; RGB8 out). JPEG and other
// formats are rejected in v1. Returns false with err set on failure.
bool decode_png(const uint8_t* data, size_t len, Image& out, std::string& err);

// Qwen3-VL vision encoder (27 blocks, width 1152, patch 16, merge 2).
// CPU forward; output rows are [n_tokens][2048] F32 (nx*ny merged tokens).
class VisionEncoder {
  public:
    VisionEncoder();
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    bool load(const std::string& mmproj_path, std::string& err);
    bool loaded() const { return impl_ != nullptr; }

    // Full pipeline: fit_size -> resize -> normalize -> patchify -> ViT ->
    // merger. On success out_rows has nx*ny rows of 2048 floats.
    bool encode(const Image& img, std::vector<float>& out_rows, int& nx, int& ny,
                std::string& err);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace sm89::vision
