# Optimization notes (Phase 1.5)

Techniques adopted into SM89's CPU kernels, their sources, and measured effect.
SM89 code is original; the references below are the published designs each
technique follows. All referenced projects are MIT-licensed (see
`THIRD_PARTY.md`); no code was copied — algorithms were reimplemented from
their documentation and reference behavior, which is also how the GGUF
quantization formats themselves are defined.

## 1. Persistent thread pool for row/head-parallel kernels

- **What:** `matvec` splits output rows across a persistent hybrid
  spin/sleep pool with dynamic work stealing (`SM89_THREADS` env override;
  default 12 = this rig's 6 P-cores × HT — measured 9.0 tok/s vs 2.4 tok/s
  at 19 threads including E-cores). `gated_delta_step` splits over heads.
  Row chunks keep per-output summation order identical to serial.
- **Sources:** llama.cpp's ggml-cpu spin barrier (`ggml/src/ggml-cpu/`
  `ggml_barrier`) for the spin-then-sleep pool; Basalt's CPU kernels use
  the same row/head partitioning.
- **Effect:** serial 0.43 → ~9.0 tok/s decode (spec prompt, 48-token walls
  and 140-token diffs, 2026-12-11). Stealing a lost-wakeup race in the
  first spin-pool version cost a hang at T19; publishing the generation
  counter under the pool mutex fixed it.

## 1b. AVX2 quantized dots (runtime-dispatched, scalar fallback)

- **What:** Q8_0×Q8_K, Q4_K×Q8_K, Q5_K×Q8_K integer dots via epi16 unpack +
  `madd_epi16` (llama.cpp `vec_dot` design: Q8_K activations with per-16
  `bsums` for the K-quant min correction); Q6_K and IQ4_XS float-activation
  dots via nibble/codebook unpack + vector FMA; F16C for block scales;
  epi32 integer-weighted accumulation across the eight 32-segments of a
  256-block (one horizontal sum per block instead of eight).
- **Effect:** 3.3 → 9.0 tok/s at T12; serial 1.7 → 2.5 tok/s. The remaining
  CPU wall is memory bandwidth: ~2.9 GB of active weights per token at
  9 tok/s ≈ 26 GB/s effective read rate. Reaching 50 tok/s therefore
  needs the Phase 3 GPU offload (weights resident in VRAM), not more CPU
  ALU work — tracked in `docs/ARCHITECTURE.md`.

## 2. Fused quantized dot products (no dequant materialization)

- **What:** `matvec` computes quantized-weight × float-vector dots directly
  from packed blocks (Q8_0: block scale × Σ int8·x; Q4_K/Q5_K: per-sub-block
  `d·Σ(nib·x) − min·Σx` with the `Σx` segment sums precomputed once per call
  and shared by all rows). The previous implementation dequantized every row
  into a float scratch buffer and re-read it for the dot.
- **Sources:** the ggml `vec_dot` design (`ggml_vec_dot_q4_K_q8_K`,
  `ggml_vec_dot_q8_0_q8_0` in `ggml/src/ggml-cpu/quants.c`) — quantized
  weights dotted without materializing floats is the format's intended fast
  path; Basalt's CPU expert kernels follow the same pattern.
- **Note:** fused accumulation order differs from dequantize-then-dot
  (grouped by sub-block scale), giving ~1e-6 relative differences — the same
  class as the documented FP32-activation deviation in `docs/SPEC.md`.

## 3. MoE expert prefetching (design adopted, implementation staged)

- Router decisions are known before the FFN runs: the next token's expert
  pages can be `madvise(WILLNEED)`-prefetched while attention computes.
  Sources: PagedMoE / MoE offloading literature (expert-packed layouts and
  router-driven prefetch overlapping I/O with resident compute), llama.cpp
  discussion #24528 (expert cache design), Basalt's adaptive tier
  (`docs/configuration/adaptive.md`).
- Status: **not yet implemented** — current engine relies on OS page cache
  after first-touch. Tracked for Phase 3 alongside GPU offload, where
  prefetch becomes VRAM placement instead of page faults.

## 4. Not adopted (measured)

- `--pool-affinity all` style affinity pinning: no reliable gain over the
  default pool on this topology once placement variance is controlled
  (measured in the Basalt tuning matrix, 2026-12-11).
- E-core-only or P-core-only pools: measured neutral-to-negative; the
  work-stealing row split already balances across the hybrid topology.
