# Pivot: SM89 archived; Basalt-Ada fork is the product engine

Decision (2026-12-12, project owner): stop building the from-scratch
SM89 inference engine. Fork Basalt-Ada instead.

## Why

SM89 proved the concepts (GGUF/tokenizer parity, CPU+GPU forward,
server, vision, MTP infrastructure) and reached ~17 tok/s decode /
~32 tok/s prefill on this rig. Basalt-Ada does the same job at
~59-66 tok/s with 182K-class context and fast vision because its
speed is systemic: device-resident state, whole-token CUDA graphs,
doorbell serving, specular windows, tiered experts, GPU selection.
Those properties cannot be reached by incremental tuning of SM89's
host-staged architecture (measured repeatedly: segment graphs
neutral, MMQ verify slower than flat split, upload-mode
catastrophic, zero-copy registration unavailable on this driver).

Basalt-Ada is MIT (with Apache-2.0-derived islands to keep notices
for). Lineage: Strata/Maya/Infernix/ggml foundations -> upstream
Basalt (jesdga95, sm_120) -> Basalt-Ada fork (sm_89 port). We fork
the fork, locally, with attribution preserved. No push to any
Basalt remote without explicit approval.

## End state

- `~/engines/basalt-ada` on local branch `fork-sm89` is the product
  engine and daily driver (already is, via systemd user unit).
- Lean it down for this rig: qwen4exp-focused build, 6GB VRAM
  budgets, the vision fixes already on this branch, config in the
  systemd unit (unchanged daily flags unless re-benchmarked).
- This SM89 repo stays as: (a) parity harness
  (`tests/parity_vs_basalt`) for validating fork configs against
  goldens, (b) research notes. No further engine feature work.

## First fork steps

1. Basalt daily driver verified healthy after SM89 probe abort
   (2026-12-12 20:07 IST: active, in_flight=0).
2. Local branch `fork-sm89` created in basalt-ada at 7cec12a
   (includes stack's vision fixes). Daily binary untouched.
3. Next: trial-build the fork (qwen4exp only) to a *separate*
   output path, smoke-test off-line, then decide on promotion to
   the daily binary path. Re-run parity harness against goldens.
