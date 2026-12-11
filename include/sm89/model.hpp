#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "sm89/gguf.hpp"

namespace sm89 {

struct ModelConfig {
    int64_t block_count = 0;
    int64_t hidden = 0;               // embedding_length
    int64_t expert_count = 0;
    int64_t expert_used = 0;          // top-k
    int64_t expert_ffn = 0;
    int64_t shared_expert_ffn = 0;
    int64_t head_count = 0;
    int64_t head_count_kv = 0;
    int64_t head_dim = 0;             // attention.key_length
    int64_t hc_count = 0;             // hyper_connection.count streams
    int64_t hc_low_rank = 0;
    int64_t context_length = 0;
    std::vector<int> recurrent_layers;   // per block: 1 = SSM, 0 = full attention
    std::vector<int> compress_ratios;    // per block (0 = dense attention)
    double rope_freq_base = 1e7;
    int32_t rope_dim = 64;
    int32_t rope_sections[4] = {11, 11, 10, 0};
    uint32_t eos_id = 0;
    uint32_t pad_id = 0;
    uint32_t image_id = 0;
    // Basalt --route-tail-skip parity (docs/precision/quality.md:21-33):
    // R=0 off. In decode (last prompt token onward), routed-expert entries
    // ranked >= R whose (layer,expert) is held by no GPU are dropped
    // (weight zeroed, no renorm). route_held is the [block_count x
    // expert_count] GPU-residency table; empty means nothing held.
    int64_t route_tail_skip = 0;
    std::vector<char> route_held;
};

// Qwen4-35B-A3B (qwen4exp) forward model: hybrid SSM/full-attention blocks with
// hyper-connections, MoE FFNs, PLE n-gram embeddings, MTP head (unused by
// greedy generation in v1). Single-sequence state: call reset() between
// independent generations or rely on generate() resetting at entry.
// Vision embedding rows fed into the trunk in place of token_embd for
// image-pad cells (one run per image, in prompt order).
struct VisionRun {
    int64_t offset = 0;  // first row index into `rows`
    int64_t nx = 0, ny = 0;
};
struct VisionTokens {
    const float* rows = nullptr;  // [total_tokens][hidden] F32
    std::vector<VisionRun> runs;
};

class Model {
  public:
    Model() = default;
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    // Load all shards (split GGUF set) and build config from metadata.
    // Throws std::runtime_error on missing/unsupported tensors.
    void load(const std::vector<std::string>& gguf_paths);

    const ModelConfig& config() const { return cfg_; }
    uint32_t vocab_size() const;
    // Chat template text from GGUF metadata (tokenizer.chat_template), "" if absent.
    const std::string& chat_template() const { return chat_template_; }

    void reset();

    // Greedy generation (temperature 0). Returns generated ids (excluding the
    // prompt). Stops at EOS or max_new tokens. on_token, if set, is called
    // with each generated id as it is produced.
    std::vector<uint32_t> generate(const std::vector<uint32_t>& prompt, int max_new,
                                   const std::function<void(uint32_t)>& on_token = {},
                                   const VisionTokens* vision = nullptr);

  private:
    ModelConfig cfg_;
    std::string chat_template_;
    // State is owned by the implementation (shards, tensor index, KV caches,
    // SSM states, HC streams). GgufFile is non-copyable, so shards live in
    // vector<unique_ptr<GgufFile>> inside State (see src/model.cpp).
    struct State;
    State* state_ = nullptr;
};

}  // namespace sm89
