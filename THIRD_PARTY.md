# Third-party references

SM89 is original work except for the adapted components listed below,
recorded with their licenses. Everything else was studied as a reference
for formats, algorithms, and optimization techniques.

Adapted code:

| File(s) | Origin | License |
|---|---|---|
| Multi-column Q8_0 matvec section (q8_1 quantizer + `small_q80_body`) in `src/gpu.cu` | Basalt-Ada `src/kernels/cuda/native_mmvq.cu`, itself adapted from llama.cpp ggml-cuda | MIT (Copyright (c) 2026 Jesús Gulfo; Copyright (c) 2023-2026 The ggml authors) |
| MMQ prefill framework in `src/mmq/` (headers, kernels, instances, host glue, `moe_mmq.cu` grouped dispatch) | Basalt-Ada `src/prefill/mmq/` + `src/prefill/moe_mmq.cu`, itself llama.cpp ggml-cuda MMQ (commit 3cf03257) | MIT. SM89 adaptations: `ck()` records a sticky failure flag instead of `exit(1)`, `GGML_ABORT`/`ggml_cuda_error` throw instead of `abort()` (dispatch wrapper catches and falls back); minimal shims for `basalt/log.hpp` and `basalt/core/device.hpp`; `ggml_shim.cpp` type-size queries. See file headers. |

References:

| Project | License | What was referenced |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) (incl. ggml) | MIT | GGUF format semantics, Q4_K/Q5_K/Q8_0 block layouts and scale packing, Qwen pre-tokenizer regex, vec_dot fusion design, thread-pool partitioning |
| [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (local fork used as daily driver) | MIT | qwen4exp architecture semantics: gated-delta recurrence, compressed-attention indexer, hyper-connection mixing, MoE routing, PLE lookup; adaptive tier concepts; speculative cost-model controller design |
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
