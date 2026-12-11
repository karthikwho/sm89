# Changelog

All notable changes to SM89 are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) once it
reaches 1.0.0. Until then, breaking changes may occur between minor versions.

## [Unreleased]

### Added

- Phase 0: project specification (`docs/SPEC.md`), hardware byte-budget model,
  and the phased plan with parity gates.
- Phase 1 (in progress): GGUF v3 reader (mmap) and dequantizers for F32, F16,
  BF16, Q8_0, Q4_K and Q5_K, with a `sm89-inspect` CLI and unit tests.
- Byte-level BPE tokenizer (Qwen4 pre-tokenizer, special-token splitting),
  verified token-exact against the reference tokenizer on a broad corpus.
- CPU kernels: RMSNorm, quantized matvec, MRoPE, gated-delta SSM step and
  causal conv1d, with semantics documented in `docs/KERNEL_SEMANTICS.md`.
- Full CPU model forward (SSM + compressed-attention blocks, hyper-connections,
  MoE with shared expert, PLE embeddings) with greedy generation; token-identical
  to the llama.cpp reference on the spec prompt, near-tie divergence only on
  the France probe (FP32 activations vs reference Q8 activations).
- HTTP server (`serve` subcommand): OpenAI chat completions and Anthropic
  messages endpoints, streaming and non-streaming, on port 8092.
- `tools/gguf_dump.py`: dependency-free GGUF header/metadata/tensor inspector
  used to map the target model's architecture (`docs/ARCHITECTURE.md`).

### Notes

- SM89 is pre-1.0 experiment-grade software. Basalt-Ada remains the reference
  engine until SM89 passes the beats-Basalt gate in `docs/SPEC.md`.
