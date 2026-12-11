# SM89

A from-scratch inference engine for one specific machine and one specific model:

- **GPU:** NVIDIA GeForce RTX 4050 Laptop, 6141 MiB, compute capability 8.9 (`sm_89`) — the name is the architecture
- **CPU:** Intel i7-13650HX (6P + 8E cores, AVX2 only, no AVX-512)
- **RAM:** 23 GiB DDR5 | **Storage:** NVMe (cold expert tier)
- **Model:** Qwen4-35B-A3B UD-Q4_K_S GGUF (MoE, ~3B active params/token)

SM89 exists because generic engines pay a generality tax this machine can't afford
(foreign-architecture kernels, multi-GPU paths, other models). Every design choice
below is bought with that saved complexity.

## Rules

1. **Basalt-Ada on :8090 is the daily driver and stays untouched** until SM89 beats it
   on the parity + speed gates in `docs/SPEC.md`. SM89 experiments run on :8092.
2. **One model, one rig.** No other architectures, no other GPUs, no portability layer.
3. **Parity before speed.** Token-for-token agreement with the reference (Basalt,
   greedy, temp 0) on the test suite must hold before any kernel is optimized.
4. **Measure, then keep.** A change lands only if a bench or parity test says so.

## Status

Phase 0 (spec + GGUF inspector). See `docs/SPEC.md` for the full plan.
