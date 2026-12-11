# SM89 specification

## Why a custom engine

Basalt-Ada (the current daily driver) is generic: Blackwell-first kernels, peer-GPU
tiers, many models. On this 6 GB card that generality shows up as:

- a vision encoder whose fixed weight arena (~500 expert-cache slots) exceeds the
  lendable tail in aged/slim cache states → intermittent 400s that poison sessions
- elastic KV that walls at ~174K-token prompts (VRAM arbitration KV vs expert cache)
- tier placement decided by generic policy, not by this workload's actual routing

SM89 removes the generality tax and designs the three contested resources
(VRAM, RAM, NVMe) around one workload: Claude-style coding sessions against
Qwen4-35B-A3B on an RTX 4050 6 GB + 13650HX.

## Hardware budget (the whole game is bytes/token)

Active params/token ~3B at Q4_K_S (~4.5–5 bits/param with scales) ≈ **1.8 GB read
per generated token**. Decode rate is therefore placement-bound:

| Tier | Bandwidth (effective) | Ceiling at 1.8 GB/token |
|---|---|---|
| VRAM resident experts | ~400–500 GB/s | ~250 tok/s (compute-capped in practice) |
| RAM resident experts | ~60–80 GB/s | ~35–45 tok/s for the RAM fraction |
| NVMe experts | ~5–7 GB/s | few tok/s — prefetch or die |

Basalt anchors on this machine (measured): short-context decode 47–66 tok/s
placement-dependent, prefill ~1000 tok/s at 16K, expert-profile learning on.
SM89's job is placement + kernels that beat those numbers on identical placement.

## Design commitments (where SM89 differs)

1. **Pooled vision encoder.** Stream tower layers through a small device arena
   (head + 2 layer slots, re-uploaded per layer from pinned host staging) instead of
   uploading all ~1.15 GB of encoder weights per image. Arena target: <100 slots,
   fits any lendable state. CPU path kept as fallback (no borrowing at all).
2. **Paged KV with RAM spill.** KV cache is a paged pool spanning VRAM→RAM; a long
   prompt degrades to slower attention reads instead of a 500 admission failure.
   Foreground session pages are pinned; background/subagent pages evict first.
3. **Workload-fitted placement.** Static expert placement precomputed from this
   machine's real Claude routing history (the learned profile Basalt saves), plus
   prefetch of next-token experts from RAM during embed/attention compute.
4. **sm_89-only kernels.** No Blackwell code paths. Fused RMSNorm+QKV, fused
   gate/up MoE GEMM for resident experts, AVX2+FMA CPU kernels (no AVX-512 exists
   on the 13650HX — design for it, don't fall back to scalar for it).
5. **Lossy decode is a dial, not a default.** Route-tail-style skipping only behind
   an explicit flag with its perplexity/agreement cost measured and recorded.

## Correctness gates (Basalt as oracle)

- Greedy (temp 0) token agreement vs Basalt on the parity suite (coding, prose,
  reasoning prompts): Phase 2/3 exit requires ≥99% position agreement with
  `adapt-swaps 0` pinned placement on both sides.
- Perplexity spot-checks on held-out text/code for any lossy flag before adoption.
- Vision: image descriptions (color/shape/classification probes) must match the
  dynamic-GPU reference answers.

## Phases

| Phase | Deliverable | Exit test |
|---|---|---|
| 0 | Spec (this file) + GGUF inspector | Inspector dumps arch/tensors of the real shard |
| 1 | GGUF loader (mmap) + one-layer CPU forward | Layer output matches reference dump |
| 2 | Full CPU model + KV cache + greedy gen | ≥99% token agreement vs Basalt (temp 0) |
| 3 | CUDA offload (dense + attention + resident experts) | ≥ Basalt decode at equal placement |
| 4 | HTTP server on :8092 (OpenAI/Anthropic shapes) | Full Claude session runs on SM89 |
| 5 | Pooled vision + paged KV spill + MTP drafter | Vision at aged-cache state; 250K prompt serves |
| 6 | Beats-Basalt gate | Decode + prefill + reliability all ≥ Basalt → may take :8090 |

## Non-goals

- Other models, other GPUs, multi-GPU, Windows, packaging/distribution.
- Training/fine-tuning. SM89 is inference only.
- Beating Basalt on someone else's hardware — unmeasurable and irrelevant here.
