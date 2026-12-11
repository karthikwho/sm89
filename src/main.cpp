// sm89 entry point (binary name kept as sm89-inspect for Makefile/legacy use):
//
//   sm89-inspect inspect <file.gguf> [--tensor NAME --print N]   (dump GGUF)
//   sm89-inspect gen <shard1> [shard2...] --prompt "..." [--max-new N]
//   sm89-inspect serve <shard1> [shard2...] [--port 8092]        (HTTP server)
//
// Legacy form (argv[1] ends in .gguf) is inspect, exactly as before.
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "sm89/dequant.hpp"
#include "sm89/gguf.hpp"
#include "sm89/model.hpp"
#include "sm89/server.hpp"
#include "sm89/tokenizer.hpp"

namespace {

void print_usage(std::FILE* out) {
    std::fprintf(out,
                 "usage:\n"
                 "  sm89 inspect <file.gguf> [--tensor NAME --print N]\n"
                 "  sm89 gen <shard1> [shard2...] --prompt \"...\" [--max-new N]\n"
                 "  sm89 serve <shard1> [shard2...] [--port N]\n"
                 "  sm89-inspect <file.gguf> [--tensor NAME --print N]   (legacy inspect)\n");
}

void print_value(const sm89::MetaValue& v) {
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

int cmd_inspect(int argc, char** argv, int first) {
    if (first >= argc) {
        std::fprintf(stderr, "usage: sm89 inspect <file.gguf> [--tensor NAME --print N]\n");
        return 2;
    }
    const char* path = argv[first];
    const char* tensor_name = nullptr;
    long print_n = 0;
    for (int i = first + 1; i < argc; ++i) {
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

bool ends_with(const char* s, const char* suffix) {
    size_t a = std::strlen(s), b = std::strlen(suffix);
    return a >= b && std::strcmp(s + a - b, suffix) == 0;
}

// Loads in place: Model holds non-movable GgufFiles, so it is never returned by value.
void load_model_and_tokenizer(const std::vector<std::string>& shards, sm89::Model& model,
                              sm89::Tokenizer& tok) {
    {
        sm89::GgufFile f;
        f.open(shards.front());  // tokenizer metadata lives in the first shard
        tok.load(f);
    }
    std::fprintf(stderr, "sm89: loading model (%zu shard%s)...\n", shards.size(),
                 shards.size() == 1 ? "" : "s");
    model.load(shards);
    std::fprintf(stderr, "sm89: model loaded (vocab %u, context %lld)\n", tok.vocab_size(),
                 (long long) model.config().context_length);
}

struct ShardArgs {
    std::vector<std::string> shards;
    std::string prompt;
    bool have_prompt = false;
    long max_new = 128;
    long port = 8092;
};

bool parse_shard_args(int argc, char** argv, int first, const char* sub, ShardArgs& out) {
    for (int i = first; i < argc; ++i) {
        std::string arg = argv[i];
        auto value_after = [&](const char* flag, std::string& value) -> bool {
            if (arg == flag) {
                if (i + 1 >= argc) {
                    std::fprintf(stderr, "sm89 %s: %s needs a value\n", sub, flag);
                    return false;
                }
                value = argv[++i];
                return true;
            }
            std::string prefix = std::string(flag) + "=";
            if (arg.compare(0, prefix.size(), prefix) == 0) {
                value = arg.substr(prefix.size());
                return true;
            }
            return false;
        };
        std::string value;
        if (value_after("--prompt", value)) {
            out.prompt = value;
            out.have_prompt = true;
        } else if (value_after("--max-new", value)) {
            out.max_new = std::atol(value.c_str());
        } else if (value_after("--port", value)) {
            out.port = std::atol(value.c_str());
        } else if (arg.rfind("--", 0) == 0) {
            std::fprintf(stderr, "sm89 %s: unknown argument: %s\n", sub, arg.c_str());
            return false;
        } else {
            out.shards.push_back(arg);
        }
    }
    if (out.shards.empty()) {
        std::fprintf(stderr, "sm89 %s: at least one GGUF shard is required\n", sub);
        return false;
    }
    return true;
}

int cmd_gen(int argc, char** argv, int first) {
    ShardArgs args;
    if (!parse_shard_args(argc, argv, first, "gen", args)) return 2;
    if (!args.have_prompt) {
        std::fprintf(stderr, "sm89 gen: --prompt \"...\" is required\n");
        return 2;
    }
    if (args.max_new < 0) {
        std::fprintf(stderr, "sm89 gen: --max-new must not be negative\n");
        return 2;
    }
    try {
        sm89::Model model;
        sm89::Tokenizer tok;
        load_model_and_tokenizer(args.shards, model, tok);
        std::vector<uint32_t> prompt_ids = tok.encode(args.prompt);
        std::vector<uint32_t> ids = model.generate(prompt_ids, (int) args.max_new);
        const sm89::ModelConfig& cfg = model.config();
        std::vector<uint32_t> kept;
        for (uint32_t id : ids) {
            if (id != cfg.eos_id && id != cfg.pad_id && id != tok.eos_id() && id != tok.pad_id()) {
                kept.push_back(id);
            }
        }
        std::string text = tok.decode(kept);
        std::fprintf(stderr, "sm89 gen: %zu prompt tokens, %zu generated tokens\n", prompt_ids.size(),
                     kept.size());
        std::fwrite(text.data(), 1, text.size(), stdout);  // decoded text only, nothing else
        std::fflush(stdout);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sm89 gen: %s\n", e.what());
        return 1;
    }
}

int cmd_serve(int argc, char** argv, int first) {
    ShardArgs args;
    if (!parse_shard_args(argc, argv, first, "serve", args)) return 2;
    if (args.port <= 0 || args.port > 65535) {
        std::fprintf(stderr, "sm89 serve: --port must be 1..65535\n");
        return 2;
    }
    try {
        sm89::Model model;
        sm89::Tokenizer tok;
        load_model_and_tokenizer(args.shards, model, tok);
        return sm89::run_server(model, tok, (int) args.port);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sm89 serve: %s\n", e.what());
        return 1;
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(stderr);
        return 2;
    }
    const char* cmd = argv[1];
    if (std::strcmp(cmd, "--help") == 0 || std::strcmp(cmd, "-h") == 0 || std::strcmp(cmd, "help") == 0) {
        print_usage(stdout);
        return 0;
    }
    if (ends_with(cmd, ".gguf")) {
        return cmd_inspect(argc, argv, 1);  // legacy sm89-inspect <file.gguf> ...
    }
    if (std::strcmp(cmd, "inspect") == 0) return cmd_inspect(argc, argv, 2);
    if (std::strcmp(cmd, "gen") == 0) return cmd_gen(argc, argv, 2);
    if (std::strcmp(cmd, "serve") == 0) return cmd_serve(argc, argv, 2);
    std::fprintf(stderr, "sm89: unknown subcommand: %s\n", cmd);
    print_usage(stderr);
    return 2;
}
