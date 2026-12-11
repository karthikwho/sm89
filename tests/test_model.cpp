// test_model: end-to-end greedy generation smoke test against the real GGUF.
//
// Usage: test_model <shard1.gguf> <shard2.gguf> <prompt_id...> <max_new>
// Prints generated ids, one per line. With no arguments it skips (returns 0)
// so `make test` stays green without model files present.
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "sm89/model.hpp"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("test_model: SKIP (usage: test_model shard1 shard2 prompt_ids... max_new)\n");
        return 0;
    }
    const char* shard1 = argv[1];
    const char* shard2 = argv[2];
    const int max_new = std::atoi(argv[argc - 1]);
    std::vector<uint32_t> prompt;
    for (int i = 3; i + 1 < argc; ++i) prompt.push_back((uint32_t) std::strtoul(argv[i], nullptr, 10));
    if (prompt.empty() || max_new <= 0) {
        std::fprintf(stderr, "test_model: need at least one prompt id and max_new > 0\n");
        return 2;
    }

    sm89::Model model;
    try {
        model.load({shard1, shard2});
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_model: load failed: %s\n", e.what());
        return 1;
    }
    std::fprintf(stderr, "config: blocks=%" PRId64 " hidden=%" PRId64 " vocab=%u eos=%u\n",
                 model.config().block_count, model.config().hidden, model.vocab_size(), model.config().eos_id);
    std::fflush(stderr);

    std::vector<uint32_t> ids;
    try {
        ids = model.generate(prompt, max_new, [](uint32_t id) {
            std::printf("%u\n", id);
            std::fflush(stdout);
        });
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_model: generate failed: %s\n", e.what());
        return 1;
    }
    std::fprintf(stderr, "test_model: generated %zu ids\n", ids.size());
    return 0;
}
