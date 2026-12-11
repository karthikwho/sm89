# SM89

[![CI](https://github.com/karthikwho/sm89/actions/workflows/ci.yml/badge.svg)](https://github.com/karthikwho/sm89/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A from-scratch inference engine for one specific machine and one specific model:

- **GPU:** NVIDIA GeForce RTX 4050 Laptop, 6141 MiB, compute capability 8.9 (`sm_89`) — the name is the architecture
- **CPU:** Intel i7-13650HX (6P + 8E cores, AVX2 only, no AVX-512)
- **RAM:** 23 GiB DDR5 · **Storage:** NVMe (cold expert tier)
- **Model:** Qwen4-35B-A3B UD-Q4_K_S GGUF (MoE, ~3B active params/token)

Generic engines pay a generality tax this machine can't afford (foreign-architecture
kernels, multi-GPU paths, other models). SM89 spends that budget on the three
contested resources — VRAM, RAM, NVMe — fitted to one workload: Claude-style coding
sessions against Qwen4 on a 6 GB card. See [`docs/SPEC.md`](docs/SPEC.md) for the
byte-budget model, design commitments, and phased plan, and
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the target model's block map.

## Status

**Phase 1 in progress** — GGUF reader (mmap) + dequantizers + unit tests.
Basalt-Ada remains the daily driver until SM89 passes the beats-Basalt gate in
the spec; experiments run on port 8092, never in production's way.

## Build

```sh
make            # builds sm89-inspect + test binary (CPU-only phases)
make test       # unit tests — self-contained, no model file needed
make clean
```

Requirements: g++ with C++20 support, GNU make. CUDA (`sm_89`) arrives in Phase 3.

## Quickstart — inspect a model file

```sh
make
./build/sm89-inspect ~/models/Qwen4-35B-A3B/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf
# --tensor blk.0.ffn_gate_inp.weight --print 8   dequantized first values
```

A dependency-free Python inspector lives at `tools/gguf_dump.py`.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Short version: parity before speed,
numbers in the PR, one change per PR, sign off your commits (DCO).

## License

MIT — see [`LICENSE`](LICENSE). Model weights are *not* part of this project;
SM89 reads GGUF files you supply locally.
