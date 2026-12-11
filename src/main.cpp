// sm89-inspect: dump GGUF metadata/tensor directory, optionally dequantize
// the first values of one tensor. Development/verification tool (Phase 1).
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "sm89/dequant.hpp"
#include "sm89/gguf.hpp"

static void print_value(const sm89::MetaValue& v) {
    if (v.is_string()) {
        std::printf("%s", v.as_string().c_str());
    } else if (v.is_array()) {
        std::printf("[%zu elems]", v.as_array().size());
    } else if (v.is_number()) {
        std::printf("%g", v.as_double());
    } else {
        std::printf("(other)");
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: sm89-inspect <file.gguf> [--tensor NAME --print N]\n");
        return 2;
    }
    const char* path = argv[1];
    const char* tensor_name = nullptr;
    long print_n = 0;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--tensor") == 0 && i + 1 < argc) {
            tensor_name = argv[++i];
        } else if (std::strcmp(argv[i], "--print") == 0 && i + 1 < argc) {
            print_n = std::atol(argv[++i]);
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    sm89::GgufFile f;
    try {
        f.open(path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sm89-inspect: %s\n", e.what());
        return 1;
    }
    std::printf("file: %s\n", path);
    std::printf("gguf_version=%u tensors=%zu metadata_kv=%zu alignment=%llu\n", f.version(),
                f.tensors().size(), f.metadata().size(), (unsigned long long) f.alignment());
    for (const char* key : {"general.architecture", "general.name", "general.file_type"}) {
        if (const auto* v = f.find_metadata(key)) {
            std::printf("%s = ", key);
            print_value(*v);
            std::printf("\n");
        }
    }

    std::map<std::string, int> hist;
    for (const auto& t : f.tensors()) hist[t.type_name()]++;
    std::printf("tensor type histogram:");
    for (auto& [name, count] : hist) std::printf(" %s=%d", name.c_str(), count);
    std::printf("\n");

    if (tensor_name == nullptr) {
        const size_t show = f.tensors().size() < 15 ? f.tensors().size() : 15;
        for (size_t i = 0; i < show; ++i) {
            const auto& t = f.tensors()[i];
            std::printf("  tensor[%zu] %s dims=", i, t.name.c_str());
            for (uint64_t d : t.dims) std::printf("%llu,", (unsigned long long) d);
            std::printf(" type=%s off=%llu\n", t.type_name(), (unsigned long long) t.offset);
        }
        if (f.tensors().size() > show) std::printf("  ... (%zu more)\n", f.tensors().size() - show);
        return 0;
    }

    const sm89::TensorInfo* t = f.find_tensor(tensor_name);
    if (t == nullptr) {
        std::fprintf(stderr, "sm89-inspect: tensor not found: %s\n", tensor_name);
        return 1;
    }
    std::printf("tensor %s dims=", t->name.c_str());
    for (uint64_t d : t->dims) std::printf("%llu,", (unsigned long long) d);
    std::printf(" type=%s elements=%llu\n", t->type_name(), (unsigned long long) t->num_elements());
    if (print_n > 0) {
        const int64_t n = (int64_t) t->num_elements();
        std::vector<float> out((size_t) n);
        try {
            sm89::dequantize_row(f.tensor_data(*t), t->type, n, out.data());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "sm89-inspect: %s\n", e.what());
            return 1;
        }
        const int64_t show = print_n < n ? print_n : n;
        for (int64_t i = 0; i < show; ++i) std::printf("%.9g ", out[(size_t) i]);
        std::printf("\n");
    }
    return 0;
}
