// Minimal ggml type-size shim for the vendored Basalt-Ada MMQ framework
// (MIT; llama.cpp ggml lineage). Implements only the size/name queries
// moe_mmq.cu links against; block sizes from ggml_common.h structs.
#include "basalt/ggml/ggml.h"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <cstddef>
#include <cstdint>

namespace {
struct Tbl {
    int64_t blck;
    size_t sz;
    const char* name;
};
const Tbl* traits_of(enum ggml_type type) {
    switch (type) {
#define CASE(id, blk, blkstruct, nm) \
    case id: { static const Tbl t{blk, sizeof(blkstruct), nm}; return &t; }
        CASE(GGML_TYPE_Q5_0, 32, block_q5_0, "q5_0")
        CASE(GGML_TYPE_Q5_1, 32, block_q5_1, "q5_1")
        CASE(GGML_TYPE_Q8_0, 32, block_q8_0, "q8_0")
        CASE(GGML_TYPE_Q8_1, 32, block_q8_1, "q8_1")
        CASE(GGML_TYPE_Q2_K, QK_K, block_q2_K, "q2_K")
        CASE(GGML_TYPE_Q3_K, QK_K, block_q3_K, "q3_K")
        CASE(GGML_TYPE_Q4_K, QK_K, block_q4_K, "q4_K")
        CASE(GGML_TYPE_Q5_K, QK_K, block_q5_K, "q5_K")
        CASE(GGML_TYPE_Q6_K, QK_K, block_q6_K, "q6_K")
        CASE(GGML_TYPE_Q8_K, QK_K, block_q8_K, "q8_K")
        CASE(GGML_TYPE_IQ2_XXS, QK_K, block_iq2_xxs, "iq2_xxs")
        CASE(GGML_TYPE_IQ2_XS, QK_K, block_iq2_xs, "iq2_xs")
        CASE(GGML_TYPE_IQ3_XXS, QK_K, block_iq3_xxs, "iq3_xxs")
        CASE(GGML_TYPE_IQ1_S, QK_K, block_iq1_s, "iq1_s")
        CASE(GGML_TYPE_IQ4_NL, QK4_NL, block_iq4_nl, "iq4_nl")
        CASE(GGML_TYPE_IQ3_S, QK_K, block_iq3_s, "iq3_s")
        CASE(GGML_TYPE_IQ2_S, QK_K, block_iq2_s, "iq2_s")
        CASE(GGML_TYPE_IQ4_XS, QK_K, block_iq4_xs, "iq4_xs")
        CASE(GGML_TYPE_IQ1_M, QK_K, block_iq1_m, "iq1_m")
        CASE(GGML_TYPE_MXFP4, QK_MXFP4, block_mxfp4, "mxfp4")
        CASE(GGML_TYPE_NVFP4, QK_NVFP4, block_nvfp4, "nvfp4")
        CASE(GGML_TYPE_Q2_0, QK2_0, block_q2_0, "q2_0")
        CASE(GGML_TYPE_MXFP8, QK_MXFP8, block_mxfp8, "mxfp8")
#undef CASE
        default: return nullptr;
    }
}
}  // namespace

extern "C" {

int64_t ggml_blck_size(enum ggml_type type) {
    const Tbl* t = traits_of(type);
    return t ? t->blck : 0;
}
size_t ggml_type_size(enum ggml_type type) {
    const Tbl* t = traits_of(type);
    return t ? t->sz : 0;
}
size_t ggml_row_size(enum ggml_type type, int64_t ne) {
    const Tbl* t = traits_of(type);
    return t ? t->sz * (size_t) (ne / t->blck) : 0;
}
const char* ggml_type_name(enum ggml_type type) {
    const Tbl* t = traits_of(type);
    return t ? t->name : nullptr;
}

}  // extern "C"
