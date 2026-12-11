# SM89 vs Basalt-Ada parity harness (75% milestone gate)

Goal: SM89 must completely match Basalt-Ada's current daily-driver behavior
on this rig — same speed, token-identical output at temp=0. This directory
is the re-runnable evidence harness. Basalt daily config (2026-12-11):
`--max-context 262144 --kv q4_0 --spec 8 --vision dynamic
--route-tail-skip 3 --prefill 4096 --prompt-cache-every 16384
--expert-profile-save …/qwen4-coding.prof --vram-reserve-mib 128
--ram-reserve-mib 512`, sampling defaults temp 1.0/top_p 0.95/top_k 20
(probes always send temperature=0 explicitly).

## Tier A — raw token ids (the true parity check)

Basalt HTTP has no `/v1/completions`. Its stdin oracle
(`bin/basalt --serve …`, then `GEN 140 temperature=0 <ids>` → `T <id>`)
is the like-for-like greedy raw-id path, mirrored by SM89's `test_model`.

**Route-tail-skip replication (implemented in SM89):** `--route-tail-skip R`
is a weight-rank threshold, not a layer count: in decode windows, routed
entries ranked ≥ R whose `(layer, expert)` is held by no GPU are dropped
(weight zeroed, survivors NOT renormalized, shared expert untouched).
SM89 implements the T=1 form (`SM89_ROUTE_TAIL_SKIP=R`,
`SM89_ROUTE_HELD_FILE=<layer expert pairs>`, active from the last prompt
token onward). Token-identity vs the oracle additionally requires
(a) the oracle's exact held table at capture time (placement snapshot),
and (b) T=1 windows — the harness therefore captures with a **pinned
oracle** (`--spec 0 --adapt-swaps 0 --peer-adapt-swaps 0`). Matching the
daily `--spec 8` + adaptive realization token-for-token also requires
reproducing its draft windows and swap history; that frozen realization
is recorded as the closest-equivalence gap if it proves unreachable.

```sh
# Derive the held table offline (CPU-only, read-only): first n_sized pairs
# of the frozen profile ranking fit budget = N * align256(max blob).
# Verified: N=1129 -> 1134 slots, 2143879168 B, per-layer 5..46.
python3 tests/parity_vs_basalt/run_parity.py derive-held --expert-cache 1129

# Capture Basalt golden (GPU test window only — oracle needs the dGPU;
# stop the daily basalt-server service first). Pinned recipe: frozen
# profile copy, --expert-cache 1129, adapt off, --spec 0, ctx 16384.
# The capture verifies predicted n_sized against the startup slot log.
python3 tests/parity_vs_basalt/run_parity.py tier-a-capture-basalt

# SM89 side with the same held table + R3 (CPU binary shown;
# build-gpu/test_model for the GPU build):
python3 tests/parity_vs_basalt/run_parity.py tier-a-sm89 --speed \
    --route-tail-skip 3 --held-file tests/parity_vs_basalt/golden/held_cache1129.txt
```

Exit 0 = token-identical over all 140 ids (route-tail-skip R3 must be
replicated in SM89 for this to pass; without it expect a first-diff
within a few tokens from accumulation-order + R3 divergence).

## First Tier-A measurement (2026-12-11, pinned oracle)

Golden captured (`golden/spec140.txt`, prof sha256 `7d8fd00e…`, logged
slots 1135 = predicted 1135 ✓, oracle decode hit rate 54.7%):

| SM89 config | Agreement | First diff |
|---|---|---|
| exact (R=0) | 0/140 | idx 0: golden 13 vs SM89 198 |
| R3 + derived held (Q8_K activations) | 4/140 | idx 0: golden 13 vs SM89 11 |
| R3 + held + **float activations, tail-skip from pos 0** | **140/140** | — (two consecutive runs ✓) |
| same, **GPU build** (float CUDA kernels + CPU float experts) | **140/140** | spec decode 8.8 tok/s in the identity config |

Key findings: the GEN oracle applies tail-skip from position 0 (all
prompt positions go through verify windows), unlike the HTTP prefill
path. Q8_K integer activations were the main numerics divergence —
float activations match Basalt's CUDA numerics closely enough for
token identity here (routing agreement 1453/1920 ids, pos0 298/320;
remaining diffs are rank-order swaps among near-tie weights that do
not change the argmax trajectory on this prompt). Command:
`run_parity.py tier-a-sm89 --route-tail-skip 3 --held-file
golden/held_cache1129.txt --float-acts` (route-from-pos defaults to 0).

R3 replication moves toward Basalt but is not yet token-identical; the
remaining gap is under investigation (router numerics double-vs-float,
KV q4_0-vs-F32, kernel accumulation order on a flat gibberish prompt).
Note the France Tier-B probe *is* token-identical (strong attractor);
the spec prompt is the worst case. Daily-Basalt token identity
(spec=8 windows + adaptive swaps + elastic KV) additionally requires
reproducing draft windows and placement history — see pitfalls.

Measured 2026-12-11 (SM89 float-acts server vs live daily Basalt):
france-off PASS token-identical; coding differs by exactly one
character (`'` vs `"` quote style, identical length/output otherwise);
trap wording differs, answer $0.05 correct in both. Basalt's own trap
answer also changed between two captures minutes apart — daily
placement/spec-window drift makes live Basalt non-deterministic
run-to-run, so token-identity vs *daily* is not a well-defined target;
the pinned Tier-A oracle above is the achievable equivalence.

SM89 1080p result (2026-12-12): prompt_tokens=2095 (exact match),
correct description (white bg, red rectangle upper-left, blue circle
center-right, text "SM89 1080P" verbatim) in 2290s wall (CPU encode
under pagecache pressure; Basalt golden took 102.7s via CPU fallback
after GPU slot refusal + watchdog restart). Wording differs from
Basalt's (both correct); SM89 has no slot-lending failure mode.
Golden: `golden/vision1080_sm89.json` vs `golden/vision1080_basalt.json`.

## Tier B — HTTP chat probes

```sh
# Basalt on :8090 (daily), SM89 serve on :8092:
build-gpu/sm89-inspect serve <shard1> <shard2> --port 8092 &
python3 tests/parity_vs_basalt/run_parity.py tier-b --vision --longctx
```

Compares `reasoning_content + content` exactly at temp=0. Expected to
FAIL until SM89's server replicates Basalt's chat-template behavior
(effort sentence, thinking on/off endings, vision preprocessing) —
the harness reports per-probe PASS/FAIL honestly.

## Speed

```sh
python3 tests/parity_vs_basalt/run_parity.py speed
```

Basalt: `timings.predicted_per_second` median ×3 (idle server only,
`cache_n` recorded). SM89: spec-prompt 1-vs-140 wall-time diff.
Anchors to beat: Basalt short-context weighted decode 59.0 tok/s,
live Claude instantaneous ~66 tok/s (snapshot values — re-derive both
anchors in the same session as any comparison).

## Pitfalls (from Basalt docs + journal, 2026-12-11)

- Daily Basalt is stateful: adaptive tier moves experts during decode,
  prompt-cache checkpoints change prefill chunking/rounding, and the
  expert profile is rewritten while serving. "Token-identical vs daily"
  is a frozen realization — always record cache state (`cache_n`,
  `/props` template hash, profile mtime) with a capture.
- `--route-tail-skip 3` drops experts ranked ≤3 in decode windows only
  (prefill/drafter unaffected), zeroing weights without renormalization.
- Vision token counts depend on lendable expert slots (dynamic mode) —
  record `usage.prompt_tokens` and `[vision]` journal lines per capture.
- Single-slot server: any timing run overlapping Claude traffic is void
  (TTFT absorbs prior generations; `decode_ms` is wall clock).
- Fresh elastic KV ceiling was 219392 (`/v1/status`); aged states wall
  at ~174K. A longctx refusal can be environment state, not divergence.
