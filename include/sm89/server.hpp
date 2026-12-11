#pragma once

#include "sm89/model.hpp"
#include "sm89/tokenizer.hpp"

namespace sm89 {

// Minimal HTTP/1.1 server (no external deps): 
//   GET  /v1/models            -> OpenAI model list (id "sm89-qwen4")
//   POST /v1/chat/completions  -> OpenAI chat completions (stream + non-stream)
//   POST /v1/messages          -> Anthropic Messages (stream + non-stream)
//   GET  /health               -> {"status":"ok"}
// Blocks until killed. Returns process exit code.
int run_server(Model& model, const Tokenizer& tok, int port);

}  // namespace sm89
