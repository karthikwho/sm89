#include "sm89/gguf.hpp"

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <system_error>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sm89 {
namespace {

struct Cursor {
    const uint8_t* p = nullptr;
    const uint8_t* end = nullptr;

    void need(size_t n) const {
        if ((size_t) (end - p) < n) throw std::runtime_error("gguf: truncated file");
    }
    template <typename T>
    T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str(bool u64_len) {
        const uint64_t n = u64_len ? read<uint64_t>() : read<uint32_t>();
        need((size_t) n);
        std::string s((const char*) p, (size_t) n);
        p += n;
        return s;
    }
};

MetaValue read_value(Cursor& c, uint32_t type, bool u64_len, int depth = 0) {
    MetaValue out;
    switch (type) {
        case 0: out.v = (uint64_t) c.read<uint8_t>(); break;
        case 1: out.v = (int64_t) c.read<int8_t>(); break;
        case 2: out.v = (uint64_t) c.read<uint16_t>(); break;
        case 3: out.v = (int64_t) c.read<int16_t>(); break;
        case 4: out.v = (uint64_t) c.read<uint32_t>(); break;
        case 5: out.v = (int64_t) c.read<int32_t>(); break;
        case 6: out.v = (double) c.read<float>(); break;
        case 7: out.v = c.read<uint8_t>() != 0; break;
        case 8: out.v = c.str(u64_len); break;
        case 9: {
            if (depth > 4) throw std::runtime_error("gguf: metadata array nested too deep");
            const uint32_t et = c.read<uint32_t>();
            const uint64_t n = u64_len ? c.read<uint64_t>() : c.read<uint32_t>();
            MetaValue::Array arr;
            arr.reserve((size_t) n);
            for (uint64_t i = 0; i < n; ++i) arr.push_back(read_value(c, et, u64_len, depth + 1));
            out.v = std::move(arr);
            break;
        }
        case 10: out.v = c.read<uint64_t>(); break;
        case 11: out.v = c.read<int64_t>(); break;
        case 12: out.v = c.read<double>(); break;
        default: throw std::runtime_error("gguf: unknown metadata type " + std::to_string(type));
    }
    return out;
}

uint64_t align_up(uint64_t x, uint64_t a) { return a <= 1 ? x : (x + a - 1) / a * a; }

}  // namespace

GgufFile::~GgufFile() {
    if (mapping_ != nullptr) munmap(mapping_, (size_t) mapping_size_);
    if (fd_ >= 0) close(fd_);
}

void GgufFile::open(const std::string& path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0)
        throw std::system_error(errno, std::generic_category(), "gguf: cannot open " + path);
    struct stat st {};
    if (fstat(fd_, &st) != 0 || st.st_size <= 0)
        throw std::system_error(errno, std::generic_category(), "gguf: stat failed for " + path);
    mapping_size_ = (uint64_t) st.st_size;
    void* m = mmap(nullptr, (size_t) mapping_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (m == MAP_FAILED)
        throw std::system_error(errno, std::generic_category(), "gguf: mmap failed for " + path);
    mapping_ = m;
    data_ = (const uint8_t*) m;

    Cursor c{data_, data_ + mapping_size_};
    char magic[4];
    c.need(4);
    std::memcpy(magic, c.p, 4);
    c.p += 4;
    if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("gguf: bad magic (not a GGUF file)");
    version_ = c.read<uint32_t>();
    if (version_ != 2 && version_ != 3)
        throw std::runtime_error("gguf: unsupported version " + std::to_string(version_));
    const bool u64_counts = version_ == 3;
    const uint64_t n_tensors = u64_counts ? c.read<uint64_t>() : c.read<uint32_t>();
    const uint64_t n_kv = u64_counts ? c.read<uint64_t>() : c.read<uint32_t>();

    metadata_.clear();
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = c.str(u64_counts);
        const uint32_t t = c.read<uint32_t>();
        metadata_[key] = read_value(c, t, u64_counts);
    }
    if (const MetaValue* a = find_metadata("general.alignment")) alignment_ = a->as_u64();

    tensors_.clear();
    tensor_index_.clear();
    tensors_.reserve((size_t) n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo t;
        t.name = c.str(u64_counts);
        const uint32_t nd = c.read<uint32_t>();
        if (nd > 4) throw std::runtime_error("gguf: tensor " + t.name + " has bad rank");
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) t.dims[d] = c.read<uint64_t>();
        t.type = c.read<uint32_t>();
        t.offset = c.read<uint64_t>();
        tensor_index_[t.name] = tensors_.size();
        tensors_.push_back(std::move(t));
    }
    data_start_ = align_up((uint64_t) (c.p - data_), alignment_);
    if (data_start_ > mapping_size_) throw std::runtime_error("gguf: truncated tensor directory");
}

}  // namespace sm89
