# GGUF in the fork: what serving Unsloth's Qwen3.5-4B files takes

Status 2026-11-28: built on branch `qbench` and measured ([RESULTS.md](RESULTS.md), "GGUF served by
the fork"): all three files run in the fork at llama.cpp's KL. This note is the design as built;
the first design (int8 activations and the int8 WMMA) is at the end with why it was not taken.

## The files

| file | block types (tensors) | tied embedding / head |
|---|---|---|
| IQ4_XS | IQ4_XS 168, Q5_K 32, Q8_0 48, Q6_K 1, F32 177 | Q6_K |
| Q4_K_M | Q4_K 131, Q5_K 48, Q6_K 22, Q8_0 48, F32 177 | Q6_K |
| UD-Q4_K_XL | Q4_K 74, Q5_K 69, Q6_K 24, Q8_0 24, IQ4_XS 10, F16 48, F32 177 | Q6_K |

Tensor names (llama.cpp's `qwen35`), against the fork's (`qwen35_fp8` / `qwen35_w8a8`):

| GGUF | shape (out x in) | fork | note |
|---|---|---|---|
| `blk.N.attn_qkv` + `blk.N.attn_gate` | 8192 + 4096 x 2560 | `ssm_inz` (fused) | Q4_K_M: Q5_K + Q4_K: a mixed-type fusion the loader refuses -> two GEMMs into adjacent output columns |
| `blk.N.ssm_alpha`, `ssm_beta` | 32 x 2560 each, Q8_0 | `ssm_ab` (bf16, fused) | |
| `blk.N.ssm_a` | 32, F32 | `ssm_a_log` | GGUF holds -exp(A_log): take log(-a) at load |
| `blk.N.ssm_conv1d` | 4 x 8192, F32 | `ssm_conv1d` (bf16) | transposed against the HF layout |
| `blk.N.ssm_dt.bias`, `ssm_norm` | F32 | same | |
| `blk.N.ssm_out` | 2560 x 4096 | `ssm_out` | |
| `blk.N.attn_q` | 8192 x 2560 | `attn_qg` | q and gate per head, as HF's q_proj |
| `blk.N.attn_k`, `attn_v`, `attn_output` | | same | |
| `blk.N.attn_q_norm`, `attn_k_norm`, `attn_norm`, `post_attention_norm`, `output_norm` | F32 | norms | llama.cpp's converter adds 1 to Qwen3.5's zero-centred gains: serve with wadd 0, not the HF path's 1 |
| `blk.N.ffn_gate` + `ffn_up` | 9216 x 2560 each | `ffn_gate_up` | same type in Q4_K_M (joins by rows); may differ in other mixes |
| `blk.N.ffn_down` | 2560 x 9216 | `ffn_down` | |
| `token_embd` | 248320 x 2560, Q6_K | `token_embd` and `output` | tied: one tensor read by the gather and the head |

No MTP block and no vision tower in these files (mmproj ships separately).

## What was built

1. **The adapter, `gguf_to_fork.py`** (offline, about 90 s a file): llama.cpp's Qwen3.5 converter
   changed more than names, and this undoes what can be undone without touching a quantised value.
   Checked by dequantising every tensor on both sides (426 of 426 equal under the map, each file).
   - llama.cpp reorders the delta net's value heads from grouped-by-key-head to tiled. Whole rows
     of `in_proj_qkv`'s V part, `in_proj_z`, `in_proj_a/b`, `A_log`, `dt_bias` and the conv's V
     channels are moved back. `out_proj`'s input *columns* were reordered too, 128 at a time inside
     256-wide blocks, so they cannot be: `out_proj` stays tiled and its GEMM reads the activation
     through the permutation (`gemm_nt_gguf`'s `a_heads_*`).
   - `ssm_a` holds -exp(A_log): log(-a), rounded to bf16, is the checkpoint's value.
   - `attn_gate` at Q4_K beside `attn_qkv` at Q5_K (Q4_K_M): the Q4_K blocks are rewritten as Q5_K
     with the fifth bit 0, the same values, so the two join into the fork's fused `ssm_inz`. In
     Unsloth's three files no other fused pair mixes types.
   - llama.cpp adds 1 to the zero-centred norm gains; the plugin serves such a file's gains as they
     are (meta `radiance.gguf.vhead_order`).
2. **The container**: `rad-convert` with `data/recipes/q35-4b-gguf.recipe` imports every block
   weight as its exact planes (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS: `core/format/ggml_planes.h`). Two
   casts: the conv back to bf16 (exact) and the 64-row `ssm_ab` to bf16 (2^-9 relative).
3. **The stored form**: libr4d's layout hook (`r4d_gguf_layout.cpp`) rebuilds llama.cpp's own
   blocks from the planes at load, byte for byte. The kernels read that layout as it is.
4. **The kernels** (`r4d_gemm_gguf.hip`), all with bf16 activations and no activation quantiser:
   - *1-2 rows, dot2*: a code v becomes bf16(128 + v) by one `v_perm` (0x43 as the high byte), and
     `v_dot2_f32_bf16` takes it against x and, for the offset and the K-quants' min, against ones.
     About 1.75 instructions a weight; a 212 MB q4_K stream runs at 609 GB/s.
   - *3-64 rows, skinny WMMA*: the same exact codes as the B fragment of a 16x16x16 bf16 WMMA, one
     wave per 16 weight rows and K slice; the scale is applied per scale group to that group's own
     accumulator, and a second WMMA against ones gives the group's sum of x. K is permuted inside a
     super-block so a lane reads contiguous code bytes; the A fragment reads x in the same order.
   - *65+ rows, tiled WMMA*: the weight tile decoded to bf16 into LDS a K step ahead (word-wise:
     four codes masked at once, a byte convert and one FMA a value), in 128 x 128 blocks, 256 x 128
     blocks of 4 x 4 tiles once the grid fills the card, or 64 x 64 for small grids.
   - q8_0 and iq4_xs carry the code itself as bf16 (|v| < 256), so they need no offset; iq4_xs's
     16 levels are read from two 16-byte tables by `v_perm`.
   - `embed_lookup_gguf` decodes a token's row of the tied table; the head is `gemm_nt_gguf` with
     f32 logits.
5. **The plugin**: `LinearFP8` takes a GGUF block weight (`linear_gguf_type`) to `gemm_nt_gguf`;
   `qwen35_fp8` does the same for the embedding and the head.

## What bounds it

- **Decode: the file.** The GEMMs stream at 450-630 GB/s, the fork's own kernels' level per byte.
  The tied Q6_K table is 521 MB, read whole for every token's logits (0.83 ms of a 6.6 ms step).
- **Prefill: the bf16 matrix op.** A K-quant has a scale and a min for every 32 weights. The fork's
  own formats use the 8-bit WMMAs (8 clocks; fp8 with one scale a 128 x 128 block). For K-quants
  that means an integer accumulator rescaled every two WMMA steps; worked through for int8 codes
  with int8 activations, the multiply-adds cost what the faster op saves (about 118 TFLOP/s ideal
  with the min term, against the bf16 body's 170). So the weights are decoded to bf16: 103 TFLOP/s
  at 2048 rows, 130 with the decode removed (timing only).

## Not built

- **Serving a `.gguf` directly.** The adapter is a Python script and the container a separate
  step. Both could move into `rad-convert` (or the loader) so that `--model file.gguf` is enough.
- **Fusing the gate stage** into `gate_up`'s GEMM (0.2 ms a decode step), and skipping the fp8
  activation codes that nothing in this path reads.
- **A cheaper head for sampled decode**: with top-k sampling only the largest logits matter; a
  small low-precision copy of the table could pick candidates and the exact rows settle them. It
  changes what "exact" means for the tail of the distribution, so it is a decision, not a kernel.

## The first design (not taken)

1. **Kernels** (the performance question, first): libr4d rows reading the exact planes, with the
   load-time layout hook rearranging them into fragment order and pre-folding the scale levels
   (Q4_K: scale_g = d * sc, min_g = dmin * m per 32 of K, exact in f32; Q6_K: d * sc per 16).
   - decode (M <= 16): int8 activations, int8 WMMA, the per-group fold every 32 (Q4/Q5/Q8) or 16
     (Q6) of K, Q4_K/Q5_K's min term from per-group activation sums;
   - prefill: the tiled int8 body with the same fold;
   - Q6_K embedding gather and Q6_K logits head (the tied table, read by both).
   Validated against llama.cpp's dequantisation, timed against our M2XFP4 rows at Qwen3.5-4B's
   shapes before anything else is built on them.
2. **Loader**: exact planes for Q5_K, IQ4_XS and F16 beside Q8_0/Q4_K/Q6_K; serve them in place
   (no recipe) once a row reads them.
3. **Plugin**: a `qwen35_gguf` variant (as `hyv3_gguf` is for HYV3): llama.cpp's names and metadata
   keys, the split ssm_inz, log(-a), the conv transpose, wadd 0.
4. **Measure**: the Unsloth files in the fork, KL against the fork's BF16 reference and speed with
   `run_speed.sh`, beside llama.cpp's numbers for the same files.
