# Kernels: radium against upstream Radiance 2.3.0

2026-11-29. A read-only inventory of `libr4d` on both sides (rows extracted by preprocessing each
`r4d_rows.cpp`), for the plan to bring radium's kernels level with upstream's and list what still
differs. Measurements and the running notes are in `experiments/kernel-convergence/`. Gains quoted
"upstream's figure" are from upstream's comments and commit messages, not reproduced here.

## Where the measured gap is

Qwen3.5-4B, the same container in both engines (`experiments/qwen35-quant/RESULTS.md`):

| | radium | upstream | what it is |
|---|---|---|---|
| int8 decode, one stream | 8.26 ms a step | 7.62 ms | launch path: about 2 us on each of about 320 launches |
| IQR-V4 decode | 5.49 ms | 5.04 ms | the same, plus IQR kernel changes |
| int8 prefill, per token | 54.5 us | 54.5 us | **no difference** |
| IQR-V4 prefill, per token | 48.7 us | 48.4 us | **no difference** |
| prefill, fixed per request | 15.0 / 19.0 ms | 5.6 / 10.2 ms | **about 9.5 ms in radium, outside the GEMMs** |
| IQ8R-256 prefill, per token | not served | 50.0 us | the one prefill kernel gain (8.5% under int8) |

So upstream's "25-28% faster at 512 tokens, 8% at 2048" is a constant per request, and porting
prefill kernels will not recover it.

## Rows

| | rows |
|---|---|
| radium | 618 |
| upstream | 674 |
| in both | 447 |
| upstream only | 227: int8-KV attention 85, generators 29, DeepSeek-V4.1 25, GGUF 14, Inkling 2 13, IQ8R and other int8 producers 7, int8 / IQR MoE 6, int8 KV store 5, int8 GEMM 4 (`gemm_iq8r_nt_m16`, `gemm_iq8r_tiled`, `gemm_i8a8_multi_m16`, `gemm_i8a8_row`), ... |
| radium only | 171: fp8 / packed-KV attention 109, Inkling (v1) 16, fp8 GEMM 8, fp8 KV store 7, LoRA and generators 7, fp8 producers 6, fp8 / FP4 MoE 5, FP4 GEMM 4, GGUF 3, tree GDN 2, ... |

No int8 or IQR GEMM row exists only on radium's side. Of the 156 kernel source files on both
sides, 59 are unchanged, 68 changed upstream only (adoption candidates), 27 on both (conflicts;
the heavy ones are `r4d_rows.cpp`, `r4d_plugin.h`, `r4d_layout.cpp`, the GDN recurrent update,
`r4d_model_bf16.hip`). Upstream renamed the fp8 files it turned into int8 ones
(`r4d_gemm_fp8a8.hip` -> `r4d_gemm_i8a8.hip`, `r4d_fused_quant_fp8.hip` -> `r4d_fused_quant.hip`,
`r4d_fp8_args.h` -> `r4d_quant_args.h`); radium keeps the fp8 halves.

## Upstream's improvements, and what each needs

| | what | where it pays | needs |
|---|---|---|---|
| A | **Chained launches for plain decode, without the packet acquire**: kernels take the queue's acquire themselves (`rad_kernel_chain` answering 2), a plugin asks with `RAD_CHAIN_ALWAYS` | every decode step; upstream's figure 2.1 -> 1.2 us a launch | interface meaning, core (`core/device/aql.cpp`, `dispatch.cpp`, `loader.cpp`, `engine_bringup.cpp`), the Qwen3.5 plugin's probe, and every decode row with a chained form |
| B | `r4d_chain.h`: the scalar-cache invalidate in the chained wait (**a correctness fix**: a stale read in about 1 launch in 1800 without it), `r4d_chain_wait_vec`, adaptive polling | radium chains under its drafters today | drop-in; prerequisite of A, C, D |
| C | **K-parallel int8 tile** inside `gemm_i8a8_nt_m16`: no split-K scratch, counters or barrier; 1-4 token tiles a block | int8 decode at 1-64 rows, most on small projections; upstream's figures 768 x 2560 at 16 tokens 8.5 -> 6.1 us | drop-in kernel change; output bits change |
| D | IQR: the 16-row reduction (`red16`), `Dec::mids`, chained forms, 2-4 token tiles to 64 rows, the trellis aux shrunk to 8 bytes | IQR decode; 17-64 rows for the token tiles (upstream's figure 6144 x 2560 at 64 tokens 53.8 -> 34.6 us) | drop-in; pick one compile split (upstream 4 parts, radium 7) |
| E | **IQ8R-256**: one u8 scale a 256 with a bf16 scale a row | prefill 8.5% a token under int8; decode level | rows `gemm_iq8r_nt_m16`, `gemm_iq8r_tiled`, four `*_had_quant_iq8r` producers, the layout hook, libref's `rot_cap`, the arch's group plumbing (`rad_fp8.h`, the GDN / MLP / attention blocks), `group` on `gdn_conv_recurrent_update_had` |
| F | `gemm_nt_q_multi` (five int8 linears a launch), int8 / IQR MoE GEMMs, `gemm_i8a8_row` | Inkling 2, routed models, vision on the RAM tier; nothing for dense Qwen3.5 | new ops and arch changes |

One hazard for E: radium's `gdn_conv_recurrent_update_had` never reads a group, so a 256-wide
container must be refused or served, never run silently at 128.

## Order

0. Find radium's 9.5 ms fixed per-request cost (not in libr4d).
1. B, the chained-wait fix: small, and a correctness fix on its own.
2. C, the K-parallel int8 tile.
3. D, the IQR kernel changes.
4. A, chain always: the largest decode lever, and the only one that touches the core and the
   interface.
5. E, IQ8R-256.
6. F, if a routed or Inkling 2 model wants it.

## Functional differences that remain after 1-5

**Upstream serves, radium would not:** the int8 KV cache (85 attention rows, the int8 KV-store
rows); `attn_paged_gate_had_quant`; `attn_paged_tree` and the fused tree GDN ops (radium does the
same work as two ops); `attn_paged_rel`; int8 producers for image models and MoE; int8 / IQR MoE
GEMMs; `gemm_nt_q_multi`; `logits_gemm_bf16_wmma`, `logit_rerank_bf16`, `rowtopk_f32`; bf16x12
GEMMs; its ggml kernels; DeepSeek-V4.1, Inkling 2 and Wan / UMT5 ops.

**Radium serves, upstream does not:** fp8, MXFP4 and M2XFP4 GEMMs, producers and MoE (kept on
purpose); the fp8 and packed KV caches (113 rows); GGUF q4_K / q5_K / q6_K / q8_0 / iq4_xs served
as stored; `gemm_int4`; ParoQuant; Inkling v1 ops; LoRA and LoKr kernels; the two-op tree GDN.

**Same op, different parameters:** `gdn_conv_recurrent_update_had` (+`group` upstream),
`moe_gemm_q` (+`a_group`, a `split` operand), `gated_had_quant_i8` (+`gate_cap`, `up_cap`), and
four smaller ones.
