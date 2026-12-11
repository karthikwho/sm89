# Third-party references

SM89 contains no copied code. The projects below were studied as references
for formats, algorithms, and optimization techniques; every line of SM89 is
original work written for this codebase. All are MIT-licensed, so even
adaptation would be permitted with attribution, which is recorded here for
completeness.

| Project | License | What was referenced |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) (incl. ggml) | MIT | GGUF format semantics, Q4_K/Q5_K/Q8_0 block layouts and scale packing, Qwen pre-tokenizer regex, vec_dot fusion design, thread-pool partitioning |
| [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (local fork used as daily driver) | MIT | qwen4exp architecture semantics: gated-delta recurrence, compressed-attention indexer, hyper-connection mixing, MoE routing, PLE lookup; adaptive tier concepts |
| gguf-py (part of llama.cpp) | MIT | Independent dequantization reference used to cross-check SM89 dequantizers bit-for-bit in tests |

## Papers / literature consulted

- PagedMoE and related MoE expert-caching/offloading literature — expert
  prefetch and placement strategies (design references only; not yet
  implemented, see `docs/OPTIMIZATIONS.md` §3).
- GGUF specification (ggml-org/gguf) — file format, metadata types, tensor
  storage rules implemented in `src/gguf.cpp`.

## Model weights

SM89 ships no weights. It reads GGUF files supplied by the user (e.g.
Unsloth's Qwen4-35B-A3B UD-Q4_K_S, Apache-2.0 per the file's own metadata).
