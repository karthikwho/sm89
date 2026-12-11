# Target model architecture map

Source: GGUF metadata of `Qwen4-35B-A3B-UD-Q4_K_S` (Unsloth), dumped with
`tools/gguf_dump.py` / `sm89-inspect`. This is the *data* for Phase 1–2 kernel
work: block structure, recurrence pattern, and tensor roles. Exact algorithm
semantics (SSM recurrence, compressed-attention indexer, hyper-connection
mixing, PLE lookup) are to be confirmed against the reference implementation
as each block type is implemented — tensor names/shapes below bound the work.

## Shape of the model

`general.architecture = qwen4exp`, 41 blocks, hidden size 2048, trained
context 1,048,576 (metadata; SM89 serves up to its 262,144 cap — see SPEC).

### Layer pattern (the big surprise: mostly linear attention)

`recurrent_layers` is `[1,1,1,0]` repeated, ending in `0`:

- **30 SSM (recurrent) layers** — gated linear attention. Per layer:
  `ssm_conv1d` (kernel 4), `ssm_beta_alpha`, `ssm_dt.bias`, `ssm_norm`,
  group count 16, inner size 4096, state size 128, time-step rank 32.
- **11 full-attention layers** (indices 3, 7, 11, …, 39, 40) —
  `full_attention_interval = 4`, `compress_ratios = 4` on exactly those layers:
  compressed/sparse attention with an indexer (4 indexer heads, key length 128,
  top-k 2048). Base attention: 16 heads, 2 KV heads (GQA), head dim 256,
  RoPE dim 64 with sections `[11, 11, 10, 0]` (MRoPE-style), freq base 1e7,
  RMS norm eps 1e-6.

### Every block also carries

- **MoE FFN:** 256 experts, top-8 routing (`ffn_gate_inp` router, 2048×256 F32),
  expert FFN 512, plus a shared expert (FFN 512, `ffn_gate_inp_shexp` scalar gate).
  This is the placement-sensitive part: ~1.8 GB read/token lives here.
- **Hyper-connections:** `hyper_connection.count = 4` residual streams
  (4 × 2048 = 8192 wide `hc_*` tensors; low-rank 256 inject projections stored
  Q8_0 as `hc_*_inject.weight` with F32 norms). Every sub-block reads/writes the
  4-stream state — Phase 2 must implement HC mixing exactly (it changes the
  effective residual math everywhere).
- **PLE (per-layer embeddings):** `embedding_length_per_layer_input = 128`.
  N-gram hashing: `ngram_size = 3`, `heads_per_ngram = 8`, per-head vocab sizes
  ~10M per head (`ple.head_vocab_sizes`), head offsets table, active on
  `ple.layers = [1]` (semantics TBD against reference). Token-id-driven lookup
  added per layer — affects embedding stage, not the core loop.

### Head / sampling / tokenizer

- `nextn_predict_layers = 1` — one MTP head (the draft model for speculation).
- Output: vocab embedding + norm + classifier (per-layer-input embeddings also
  feed the head per PLE offsets, TBD).
- Tokenizer: GPT-2-style BPE stored in metadata (`tokenizer.ggml.tokens/merges`,
  model `gpt2`, pre-tokenizer `qwen4`); eos 248046, pad 248044, image 248056.
  Chat template also stored in metadata.
- Sampling defaults in file: temp 1.0, top-k 20, top-p 0.95.

### Quantization by role (UD-Q4_K_S mixed quant, shard 1 sample)

| Role | Storage type |
|---|---|
| MoE expert weights | Q4_K / Q5_K mix |
| Router (`ffn_gate_inp`) | F32 |
| Norms, biases, conv1d | F32 |
| Hyper-connection inject | Q8_0 |
| SSM beta/alpha projection | Q8_0 |
| Some projections | BF16 |

Full per-tensor map: `sm89-inspect` on both shards (Phase 1 exit artifact).

## Implementation order implied by this map

1. SSM block (30 of 41 layers — the common case)
2. Compressed full-attention block (indexer + sparse KV selection)
3. Hyper-connection wrapper (applies to both block types)
4. MoE FFN + shared expert (placement-critical, Phase 3+)
5. PLE lookup at embedding stage; MTP head last (Phase 5)
