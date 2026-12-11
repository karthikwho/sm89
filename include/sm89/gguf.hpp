#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace sm89 {

// GGML tensor data types (numeric ids as stored in GGUF tensor infos).
enum class GgmlType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    BF16 = 30,
};

inline const char* ggml_type_name(uint32_t t) {
    switch (t) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 6: return "Q5_0";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 9: return "Q8_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 15: return "Q8_K";
        case 30: return "BF16";
        default: return "UNKNOWN";
    }
}

// A GGUF metadata value (GGUF v3 metadata types).
struct MetaValue {
    using Array = std::vector<MetaValue>;
    std::variant<std::monostate, uint64_t, int64_t, double, bool, std::string, Array> v;

    bool is_string() const { return std::holds_alternative<std::string>(v); }
    const std::string& as_string() const { return std::get<std::string>(v); }
    bool is_number() const {
        return std::holds_alternative<uint64_t>(v) || std::holds_alternative<int64_t>(v) ||
               std::holds_alternative<double>(v);
    }
    double as_double() const {
        if (auto* p = std::get_if<uint64_t>(&v)) return (double) *p;
        if (auto* p = std::get_if<int64_t>(&v)) return (double) *p;
        return std::get<double>(v);
    }
    uint64_t as_u64() const { return (uint64_t) as_double(); }
    bool is_array() const { return std::holds_alternative<Array>(v); }
    const Array& as_array() const { return std::get<Array>(v); }
};

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;  // GGUF order: dims[0] is the innermost (contiguous) dimension
    uint32_t type = 0;
    uint64_t offset = 0;  // bytes from the start of the tensor data region

    uint64_t num_elements() const {
        uint64_t n = 1;
        for (uint64_t d : dims) n *= d;
        return dims.empty() ? 1 : n;
    }
    const char* type_name() const { return ggml_type_name(type); }
};

// A memory-mapped GGUF file: header, metadata, tensor directory, and a view of
// each tensor's raw bytes. No tensor data is copied or converted here.
class GgufFile {
  public:
    GgufFile() = default;
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;
    ~GgufFile();

    // Throws std::runtime_error on any format error.
    void open(const std::string& path);

    uint32_t version() const { return version_; }
    uint64_t alignment() const { return alignment_; }
    const std::unordered_map<std::string, MetaValue>& metadata() const { return metadata_; }
    const MetaValue* find_metadata(const std::string& key) const {
        auto it = metadata_.find(key);
        return it == metadata_.end() ? nullptr : &it->second;
    }
    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const TensorInfo* find_tensor(const std::string& name) const {
        auto it = tensor_index_.find(name);
        return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
    }
    // Raw bytes of a tensor (still quantized), or nullptr if absent.
    const uint8_t* tensor_data(const TensorInfo& t) const {
        return data_ + data_start_ + t.offset;
    }
    const uint8_t* tensor_data(const std::string& name) const {
        const TensorInfo* t = find_tensor(name);
        return t ? tensor_data(*t) : nullptr;
    }

  private:
    int fd_ = -1;
    void* mapping_ = nullptr;
    uint64_t mapping_size_ = 0;
    const uint8_t* data_ = nullptr;
    uint64_t data_start_ = 0;
    uint32_t version_ = 0;
    uint64_t alignment_ = 32;
    std::unordered_map<std::string, MetaValue> metadata_;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
};

}  // namespace sm89
