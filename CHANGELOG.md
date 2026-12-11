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
- `tools/gguf_dump.py`: dependency-free GGUF header/metadata/tensor inspector
  used to map the target model's architecture (`docs/ARCHITECTURE.md`).

### Notes

- SM89 is pre-1.0 experiment-grade software. Basalt-Ada remains the reference
  engine until SM89 passes the beats-Basalt gate in `docs/SPEC.md`.
