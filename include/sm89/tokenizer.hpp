#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "sm89/gguf.hpp"

namespace sm89 {

// GPT-2-style byte-level BPE tokenizer, loaded from GGUF metadata
// (tokenizer.ggml.tokens / merges / token_type, pre-tokenizer "qwen4").
// No BOS/EOS is added by encode() (metadata add_bos_token=false).
class Tokenizer {
  public:
    void load(const GgufFile& gguf);

    std::vector<uint32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<uint32_t>& ids) const;

    uint32_t eos_id() const { return eos_id_; }
    uint32_t pad_id() const { return pad_id_; }
    uint32_t vocab_size() const { return (uint32_t) tokens_.size(); }

  private:
    std::vector<std::string> tokens_;                 // id -> piece (unicode-mapped)
    // id -> ggml token_type (1=normal, 2=unknown, 3=control, 4=user-defined, 5=unused)
    std::vector<uint8_t> token_types_;
    std::vector<std::pair<std::string, std::string>> merges_;
    // merge priority: (left + '\0' + right) -> rank (byte-encoded pieces never
    // contain a NUL byte, so this key encoding is unambiguous)
    std::unordered_map<std::string, int> merge_rank_;
    std::unordered_map<std::string, uint32_t> token_to_id_;
    // (special/control piece, id), longest piece first
    std::vector<std::pair<std::string, uint32_t>> special_tokens_;
    uint32_t eos_id_ = 0;
    uint32_t pad_id_ = 0;
};

}  // namespace sm89
