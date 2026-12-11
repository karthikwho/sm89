# Kernel semantics (src/kernels.cpp)

Contract for the CPU primitives in `include/sm89/kernels.hpp`, transcribed
from the Basalt reference implementation of the same model family
(`~/engines/basalt-ada`, pinned llama.cpp `3cf03257…` lineage). Basalt file
paths below are relative to that repo. Where SM89's frozen signatures force
a deviation, it is called out explicitly.

## Gated delta-rule SSM step (`gated_delta_step`)

Reference recurrence (`include/basalt/models/qwen4exp/kernels/gdn.hpp:21-27`):

```
dec      = exp(gate)                          (per v-head)
st       = state * dec
sk[h,j]  = sum_i st[i,j,h] * k[idx[h]][i]
d[h,j]   = (v[h,j] - sk[h,j]) * beta[h]
st[i,j,h] += k[idx[h]][i] * d[h,j]
o[h,j]   = sum_i st[i,j,h] * q[idx[h]][i]
```

SM89 implementation, per head `h`, with state `S[d][j]`
(`d` = state_dim axis contracted against k/q, `j` = head_dim axis of v/out;
storage `s[(h*state_dim + d)*head_dim + j]`, zero-initialized by the kernel
if `st.s` is empty, `std::runtime_error` if its size disagrees with
`heads*state_dim*head_dim`):

1. `g = exp(decay[h])`
2. `S[d][j] *= g` for all d,j — **decay is applied to the state BEFORE the
   contraction against k** ("Decay BEFORE the update",
   `src/models/qwen4exp/kernels/gdn.cu:77-83`; the fused/native variants
   compute `kv` on the undecayed state and fold `g` into the delta instead,
   `native_gdn.cu:60-65`, `fused_gdn.cu:39-46` — algebraically identical).
   Note `kernels.hpp`'s comment lists `kv_mem = S^T k` before the update;
   read it as equations, not execution order: the contraction uses the
   already-decayed state.
3. `kv_mem[j] = sum_d S[d][j] * k[h][d]`
4. `delta[j] = beta[h] * (v[h][j] - kv_mem[j])`
5. `S[d][j] += k[h][d] * delta[j]`
6. `out[h][j] = sum_d S[d][j] * q[h][d]`

Inputs are the caller's responsibility (the kernel applies none of this):

- **`decay[h]` is the pre-exp log-decay** (Basalt calls it `gate`):
  `gate = softplus(alpha + dt) * ssm_a` with `ssm_a` the (negative) log-A
  vector (`native_gdn_preprocess.cu:90-97`, `fused_gdn.cu:119-123`);
  the step then forms `exp(gate)` (`gdn.cu:64`). SM89's parameter is named
  `decay` but its header comment defines it as `g_t = exp(log_decay)`, so
  the kernel exponentiates it. **Callers must pass log-decay values
  (≤ 0), not a decay factor in (0,1).**
- **`beta[h]` is already sigmoided**, in (0,1) (`native_gdn_preprocess.cu:86-89`,
  `fused_gdn.cu:117-118`). The kernel does not apply the sigmoid.
- **q,k are already L2-normalized** after conv+SiLU, v is not
  (`decode/layer.cpp:202-214`; `gdn_l2_norm` is `x/sqrt(sum(x^2)+eps)`,
  unit-L2, `gdn.cu:112-129` / `native_gdn_preprocess.cu:70-84`).
- **No 1/sqrt(head_dim) scale in the kernel.** Basalt's two paths differ in
  where the scale lives — `gdn_step` expects q pre-scaled by the caller
  (`gdn.hpp:47-48`), `native_gdn_step` scales the output
  (`native_gdn.cu:73,112`) — SM89 follows the `kernels.hpp` contract: the
  caller pre-scales q if desired. (The scale is linear, so pre-scaling q
  and post-scaling out agree up to rounding; a downstream RMS norm would
  mostly cancel it anyway.)
- **No head modulo pairing.** Basalt pairs v-heads to k/q-heads by
  `h % h_k` (`gdn.cu:58`, `gdn.hpp:54`) because its artifact has
  h_v ≠ h_k. SM89's frozen signature has a single `heads` count: q, k, v
  are all `[heads][…]` and head h uses its own row. If the SM89 artifact's
  SSM turns out to have h_v ≠ h_k (ARCHITECTURE.md lists inner 4096,
  groups 16, state 128), the caller must expand q/k rows (or this API must
  grow a second head count) before calling.
- Basalt's state layout is `(S, h_v, S)` for coalescing (`gdn.hpp:13-17`);
  SM89's is `[heads][state_dim][head_dim]` per its header. The state is a
  private runtime buffer, so either layout is internally consistent — but
  they are not interchangeable across engines.

## Causal depthwise conv1d step (`causal_conv1d_step`)

Reference: `ggml_ssm_conv` (`gdn.cu:96-110`, `native_gdn_preprocess.cu:53-68`):
`out[c] = sum_i inp[i][c] * w[c][i]`, `inp = [conv_state | x]`, tap 0 reads
the OLDEST history entry, the new input lands in the LAST tap, then the
history shifts left and appends x.

SM89: `hist` is `[channels][kernel-1]`, oldest entry first per channel;
`w` is `[channels][kernel]`, tap i = column i. Output includes
`bias[c]` when `bias != nullptr` (Basalt's GGUF conv has no bias tensor —
its kernel explicitly adds 0.0, `native_gdn_preprocess.cu:62-63` — but
SM89's signature carries one, so it is applied when present).
**No activation in the kernel**: the reference applies SiLU immediately
after the conv (`native_gdn_preprocess.cu:65`, fused at `fused_gdn.cu:84`);
in SM89 the caller applies SiLU to `out` (e.g. via `silu_mul` against a
ones vector, or its own code). `kernel == 1` works (empty history, `hist`
may be any pointer and is not touched).

## RoPE (`rope_apply`, text path)

Reference pairing is **NEOX (half-split), partial**: pair `i` couples
elements `i` and `i + n_rot/2`, not adjacent elements
(`include/basalt/models/qwen4exp/kernels/rope.hpp:3-4,42-45`;
`src/models/qwen4exp/kernels/rope.cu:5-9`). Rotation:
`(a,b) -> (a*c - b*s, a*s + b*c)`. Only the first `n_rot=64` of the
256-wide heads rotate in the artifact; the tail passes through untouched
(`native_rope.cu:52-58`).

Frequencies are NOT restarted per MRoPE section. Pair `i` (0..31) uses the
global exponent: `inv[i] = freq_base^(-2i/n_rot)`, `ang = pos * inv[i]`
(`rope.cu:53-56` table builder; `native_rope.cu:61-62,115` computes
`pos * powf(freq_base^(-2/n_rot), pair)` identically). SM89 computes the
angles in double and casts cos/sin to float, matching Basalt's float64
host table (`rope.cu:16-21`).

Sections `[11,11,10,0]` under interleaved M-RoPE (IMRoPE): pair `i` takes
its position from stream `i % 3` (t/h/w)
(`include/basalt/models/qwen4exp/kernels/mrope.hpp:46-49`). The section
numbers are just the resulting pair counts over 32 pairs — t: pairs
0,3,…,30 (11), h: 1,4,…,31 (11), w: 2,5,…,29 (10) — not contiguous
dimension blocks (mrope.hpp:3-7). For a **text** position t = h = w = pos
for every pair, so the routing collapses: every pair rotates by the single
`pos` argument. SM89's text path therefore does not consult
`spec.sections` numerically (it would matter only for the future vision
path, where the per-stream positions differ but the frequency exponent
stays the global pair index).

Deviation forced by the frozen signature: `rope_apply` has no head_dim /
stride parameter, so rows are `[n_head][spec.dim]` packed — the kernel
rotates all `dim` elements of each row. A caller holding 256-wide heads
must compact the first 64 dims (or this API needs a stride) — the
untouched tail of the reference's partial rotation has nowhere to live in
this signature.

## Remaining primitives

- `rms_norm`: `out = x / sqrt(mean(x^2) + eps) * w` (`w` optional),
  sum accumulated in double. (Contrast the GDN q/k L2 norm above, which
  divides by `sqrt(sum(x^2)+eps)` with no mean — that is the caller's
  preprocessing, not this kernel.)
- `add_inplace`, `silu_mul` (`gate = silu(gate)*up` in place), `softmax`
  (max-subtracted, double sum): straightforward elementwise forms.
- `matvec`: `y[r] = dot(dequantize_row(W_row_r), x)`; W rows are
  contiguous `cols`-element GGUF rows (dims[0]=cols fastest). One scratch
  row buffer is reused for all rows; supported types are exactly
  `dequant.hpp`'s (F32/F16/BF16/Q8_0/Q4_K/Q5_K), and an unsupported type
  or a `cols` that is not a block multiple throws.
