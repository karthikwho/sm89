// Tokenizer tests against the real Qwen4 GGUF (shard 1, metadata only).
// Expected ids were obtained from the Basalt oracle server
// (POST http://127.0.0.1:8090/tokenize {"content": ...} -> {"tokens": [...]})
// and are hardcoded below.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <string>
#include <vector>

#include "sm89/gguf.hpp"
#include "sm89/tokenizer.hpp"

static int failures = 0;
static int checks = 0;

#define CHECK(cond, msg)                                       \
    do {                                                       \
        ++checks;                                              \
        if (!(cond)) {                                         \
            ++failures;                                        \
            std::printf("FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); \
        }                                                      \
    } while (0)

static void print_ids(const char* label, const std::vector<uint32_t>& ids) {
    std::printf("%s [", label);
    for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%u", i ? ", " : "", ids[i]);
    std::printf("]\n");
}

static void check_encode(const sm89::Tokenizer& tok, const std::string& text,
                         const std::vector<uint32_t>& expected, const char* msg, bool roundtrip) {
    const std::vector<uint32_t> got = tok.encode(text);
    ++checks;
    if (got != expected) {
        ++failures;
        std::printf("FAIL: %s\n  text=%s\n", msg, text.c_str());
        print_ids("  got     ", got);
        print_ids("  expected", expected);
        return;
    }
    std::printf("ok: %s\n", msg);
    if (roundtrip) {
        ++checks;
        const std::string back = tok.decode(got);
        if (back != text) {
            ++failures;
            std::printf("FAIL: roundtrip %s\n  got=%s\n", msg, back.c_str());
        }
    }
}

int main() {
    const char* env_path = std::getenv("SM89_TEST_GGUF");
    const std::string path =
        env_path != nullptr
            ? env_path
            : "/home/atomic/models/Qwen4-35B-A3B/UD-Q4_K_S/"
              "Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf";
    if (::access(path.c_str(), F_OK) != 0) {
        std::printf("SKIP: model file not found (%s); set SM89_TEST_GGUF to run\n", path.c_str());
        return 0;
    }

    sm89::GgufFile gguf;
    try {
        gguf.open(path);
    } catch (const std::exception& e) {
        std::printf("FAIL: open %s: %s\n", path.c_str(), e.what());
        return 1;
    }

    sm89::Tokenizer tok;
    tok.load(gguf);

    CHECK(tok.vocab_size() == 248320, "vocab_size == 248320");
    CHECK(tok.eos_id() == 248046, "eos_id == 248046 (<|im_end|>)");
    CHECK(tok.pad_id() == 248044, "pad_id == 248044 (<|endoftext|>)");

    // Oracle: POST /tokenize {"content":"Hello world"} -> [9419, 1814]
    check_encode(tok, "Hello world", {9419, 1814}, "Hello world", true);

    // Oracle code snippet -> [727, 281, 2007, 1590, 198, 262, 460, 830, 478, 220, 16, 198]
    const std::string code = "def f(x):\n    return x + 1\n";
    check_encode(tok, code, {727, 281, 2007, 1590, 198, 262, 460, 830, 478, 220, 16, 198},
                 "code snippet with indentation/newlines", true);

    // Oracle: "1234567" -> [16, 17, 18, 19, 20, 21, 22] (one token per digit)
    check_encode(tok, "1234567", {16, 17, 18, 19, 20, 21, 22}, "1234567 digit splitting", true);

    // Oracle: "don't" -> [14572, 914] (contraction "'t" split out)
    check_encode(tok, "don't", {14572, 914}, "don't contraction", true);

    // Oracle: "cafe with acute, em dash, naive" -> [895, 56868, 1892, 91603, 571]
    // UTF-8 literals: café — naïve
    check_encode(tok, "café — naïve", {895, 56868, 1892, 91603, 571}, "café — naïve unicode", true);

    // Oracle: "<|im_start|>user\nHi<|im_end|>" -> [248045, 846, 198, 12675, 248046]
    const std::string chat = "<|im_start|>user\nHi<|im_end|>";
    check_encode(tok, chat, {248045, 846, 198, 12675, 248046}, "special tokens <|im_start|>/<|im_end|>", true);

    // Extra oracle cases covering whitespace runs and contractions.
    // Oracle: "  Hello  world  " -> [220, 21251, 220, 1814, 256]
    check_encode(tok, "  Hello  world  ", {220, 21251, 220, 1814, 256}, "leading/trailing/multiple spaces", true);

    // Oracle: "can't won't" -> [4660, 914, 2677, 914]
    check_encode(tok, "can't won't", {4660, 914, 2677, 914}, "can't won't contractions", true);

    // Oracle: "\n\nHello\n" -> [271, 9419, 198]
    check_encode(tok, "\n\nHello\n", {271, 9419, 198}, "blank lines", true);

    // Empty input.
    CHECK(tok.encode("").empty(), "encode empty string");
    CHECK(tok.decode({}).empty(), "decode empty list");

    // Decode of known ids (inverse of the oracle vectors above).
    CHECK(tok.decode({9419, 1814}) == "Hello world", "decode Hello world");
    CHECK(tok.decode({248045, 846, 198, 12675, 248046}) == chat, "decode special-token sequence");

    // Invalid UTF-8: documented choice is lossy U+FFFD replacement, one per
    // invalid byte, and encode() must not crash. 0xFF 0xFE are both invalid
    // lead bytes here, so the decoded output contains two U+FFFD (EF BF BD).
    {
        const std::string bad = std::string("\xFF\xFE abc", 7);
        const std::vector<uint32_t> ids = tok.encode(bad);
        CHECK(!ids.empty(), "invalid UTF-8 encodes without crashing");
        const std::string back = tok.decode(ids);
        CHECK(back.find("\xEF\xBF\xBD") != std::string::npos,
              "invalid UTF-8 replaced by U+FFFD on decode(encode())");
    }

    std::printf("%d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
