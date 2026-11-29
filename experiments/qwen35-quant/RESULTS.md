# Qwen3.5-4B: quantisation formats, quality and speed

**Names.** *radium* is this repository's engine (the hard fork, `main`). *Upstream Radiance* is the
project it forked from (`origin`, 2.x). *llama.cpp* is llama.cpp. Every row names its engine; a
format's kernels are that engine's own.

Plan: [PLAN.md](PLAN.md). Sources and hashes: [SOURCES.md](SOURCES.md). Started 2026-11-27.

## Method

- **Model**: `Qwen/Qwen3.5-4B` (BF16), 4.206 B text-model weights (tied embedding counted once).
- **KL corpus**: wikitext-2-raw test, the first 64 chunks of 512 tokens, scoring the second half of
  each chunk (16,320 positions), as `llama-perplexity --kl-divergence` does. Tokens identical in
  Hugging Face's tokenizer, radium's and llama.cpp's (all 297,193 ids of the test file).
- **Reference**: each engine against its own BF16 run, full vocabulary (no top-k truncation):
  llama.cpp's `--kl-divergence-base` on Unsloth's BF16 GGUF; radium's `--kld-record` on the BF16
  checkpoint. The two references agree: PPL 9.3842 (llama.cpp) and 9.3858 (radium).
- **Calibration** (GPTQ / IQR formats): C4 en validation shard 0, 128 samples of 2048 tokens,
  disjoint from the KL corpus.
- **Size**: bits per weight over the text model, every byte of the file's text tensors (a separate
  head copy included) over 4.206 B unique weights; vision tower and MTP block excluded, as the GGUF
  files exclude them (`gguf_types.py`, `rad_bpw.py`).
- **Fork engine**: the `qbench` worktree's build (main + the fixes below), hand-started, no
  radiance.conf (`run_kld.sh`).

## Quality (mean KL against BF16, lower is better)

| format | engine | bits/weight | mean KL | KL p99 | top-1 | PPL ratio |
|---|---|---|---|---|---|---|
| Unsloth UD-Q4_K_XL (Dynamic 2.0) | llama.cpp | 5.52 | 0.0156 | 0.117 | 93.6% | 1.017 |
| Unsloth Q4_K_M | llama.cpp | 5.19 | 0.0199 | 0.143 | 93.2% | 1.014 |
| Unsloth IQ4_XS | llama.cpp | 4.69 | 0.0297 | 0.232 | 91.7% | 1.019 |
| **Unsloth UD-Q4_K_XL, served by radium** (`gemm_nt_gguf`) | radium | 5.52 | 0.0153 | 0.111 | 93.6% | 1.016 |
| **Unsloth Q4_K_M, served by radium** | radium | 5.19 | 0.0197 | 0.142 | 93.2% | 1.013 |
| **Unsloth IQ4_XS, served by radium** | radium | 4.69 | 0.0298 | 0.234 | 91.6% | 1.018 |
| IQR-V4 (IQ4R trunk, 4.5-bit vocabulary head, 3-bit embedding), calibrated | radium | 5.04 | 0.0222 | - | 93.3% | 1.001 |
| M2XFP4 (27B recipe: bf16 embedding, fp8 head copy) | radium | 7.45 | 0.0512 | 0.382 | 89.4% | 1.027 |
| MXFP4 round to nearest (same edges) | radium | 7.24 | 0.0902 | 0.708 | 86.2% | 1.067 |
| int8 rotated, round to nearest, bf16 embedding | radium | 10.54 | 0.00101 | 0.0072 | 98.3% | 1.000 |
| int8 rotated, round to nearest, 6-bit embedding, int8 head* | radium | 9.07 | 0.00146 | 0.0085 | 98.3% | 1.000 |

\* Meant as IQ8R by GPTQ; every weight fell back to round to nearest (see "Radium defects found").
Re-run pending (plain GPTQ has no GPU path yet; conversions run on the card).

## Speed

llama.cpp `llama-bench` (pp = prompt processing, tg = decode, tokens/s):

| file | pp512 | pp2048 | tg128 |
|---|---|---|---|
| IQ4_XS | 7,563 | 7,678 | 141.9 |
| Q4_K_M | 6,645 | 6,645 | 135.1 |
| UD-Q4_K_XL | 6,718 | 6,775 | 131.9 |

Fork and llama-server through one client (`bench_client.py`, `run_speed.sh`): tokens/s; prefill is
one request of 512 or 2048 prompt tokens, decode is 128 tokens a stream at 1, 4 and 8 concurrent
streams, distinct prompts (no prefix-cache hits), 8 sequences and a 4096-token context on both
engines, card otherwise idle.

| format, engine | prefill 512 | prefill 2048 | decode x1 | x4 a stream | x8 a stream | x8 total |
|---|---|---|---|---|---|---|
| **Unsloth Q4_K_M, radium** (now) | 7,610 | 10,265 | 152.5 | 134.6 | 119.8 | 913 |
| **Unsloth IQ4_XS, radium** | 8,198 | 10,702 | 169.0 | 144.2 | 127.0 | 969 |
| **Unsloth UD-Q4_K_XL, radium** | 7,730 | 10,394 | 146.8 | 131.7 | 117.7 | 901 |
| Unsloth Q4_K_M, radium (first cut of the GGUF rows) | 5,843 | 7,765 | 135.1 | 85.3 | 54.7 | 425 |
| Unsloth Q4_K_M, llama-server | 3,827 | 4,965 | 127.3 | 45.9 | 52.6 | 420 |
| Unsloth IQ4_XS, llama-server | 4,446 | 5,788 | 134.3 | 48.8 | 62.7 | 500 |
| Unsloth UD-Q4_K_XL, llama-server | 3,909 | 5,064 | 123.3 | 45.4 | 54.2 | 433 |
| IQR-V4, radium | 11,564 | 17,250 | 181.8 | 156.1 | 136.9 | 1057 |
| M2XFP4, radium | 12,975 | 17,587 | 170.1 | 149.5 | 131.0 | 1017 |
| MXFP4 rtn, radium | 13,951 | 19,209 | 177.2 | 157.4 | 137.7 | 1068 |
| int8 rotated rtn, radium | 11,920 | 16,167 | 121.0 | 112.4 | 101.6 | 792 |
| BF16, radium | 6,297 | 9,942 | 61.4 | 58.1 | 51.1 | 401 |

llama-server's x4 figures are low against its x1 and x8 on all three files (its slot scheduling at
four streams; not investigated).

## Upstream Radiance 2.3.0 on the same card (2026-11-29)

Upstream's release 2.3.0 (`3b13fd32`), built in its own tree (`.claude/worktrees/upstream`), run by
`run_upstream.sh` with the same corpus, limits and client. Its BF16 reference gives the same
perplexity as radium's (9.3858), and it loads radium's containers as they are, so each pair of rows
below is **the same file in both engines**: the KL is identical to the last digit and the difference
is the kernels.

| format (same file in both) | engine | mean KL | prefill 512 | prefill 2048 | decode x1 | x4 a stream | x8 a stream |
|---|---|---|---|---|---|---|---|
| IQR-V4 (IQ4R trunk, 5.04 bpw), calibrated | **upstream Radiance** | 0.0212 | 14,631 | 18,719 | 198.4 | 162.4 | 142.3 |
| | radium | 0.0212 | 11,661 | 17,257 | 182.1 | 156.2 | 136.9 |
| int8 rotated, one scale a 128, round to nearest | **upstream Radiance** | 0.00146 | 15,293 | 17,465 | 131.3 | 120.3 | 108.3 |
| | radium | 0.00146 | 11,920 | 16,167 | 121.0 | 112.4 | 101.6 |
| IQ8R (upstream's form: one u8 scale a 256), round to nearest | **upstream Radiance** | 0.00166 | 17,234 | 19,230 | 131.7 | 120.7 | 108.4 |
| | radium | not served (no kernel for the 256-wide group) | | | | | |

- **Upstream's integer kernels are ahead of radium's**: IQR-V4 decode 198.4 against 182.1 tok/s at
  one stream (+9%), prefill +25% at 512 tokens and +8% at 2048; int8 +8% decode, +28% and +8%
  prefill. Its IQ8R-256 form adds another 10% of prefill over the 128-wide int8 for 0.0002 of KL.
- The IQR-V4 container was converted again for this run, with Hessians recorded by upstream's
  engine (KL 0.0212; the earlier conversion scored 0.0222).
- Both int8 rows are round to nearest. The calibrated (GPTQ) IQ8R was not run: plain GPTQ has no
  GPU path in either converter.

**The picture across engines, Qwen3.5-4B** (decode at one stream / a stream at eight / prefill at
2048 tokens; KL against BF16):

| what | engine | KL | decode x1 | x8 a stream | prefill 2048 |
|---|---|---|---|---|---|
| IQR-V4, 5.04 bpw | upstream Radiance | 0.0212 | 198.4 | 142.3 | 18,719 |
| IQR-V4, 5.04 bpw | radium | 0.0212 | 182.1 | 136.9 | 17,257 |
| Unsloth IQ4_XS GGUF, 4.69 bpw | radium | 0.0298 | 169.0 | 127.0 | 10,702 |
| Unsloth Q4_K_M GGUF, 5.19 bpw | radium | 0.0197 | 152.5 | 119.8 | 10,266 |
| Unsloth UD-Q4_K_XL GGUF, 5.52 bpw | radium | 0.0153 | 146.8 | 117.7 | 10,395 |
| Unsloth IQ4_XS GGUF | llama.cpp | 0.0297 | 134.3 | 62.7 | 5,788 |
| Unsloth Q4_K_M GGUF | llama.cpp | 0.0199 | 127.3 | 52.6 | 4,965 |
| IQ8R-256, int8 | upstream Radiance | 0.00166 | 131.7 | 108.4 | 19,230 |

### Upstream's own GGUF kernels

Upstream 2.3.0 serves llama.cpp blocks on the card too (`gemm_nt_ggml`, `libr4d/r4d_ds41_ggml.hip`,
`r4d_ggml_wmma.hip`): q8_0, q5_K, q6_K, iq4_nl, iq2_xxs, iq1_s and iq3_xxs, for DeepSeek-V4.1,
Nemotron, Bailing and HYV3. It has no q4_K and no iq4_xs, and its Qwen3.5 plugins do not use it, so
it cannot run Unsloth's Qwen3.5 files; the comparison is kernel against kernel
(`kernels/bench_gguf.cpp --up`), microseconds at Qwen3.5-4B's shapes:

| weight | rows | radium | upstream |
|---|---|---|---|
| ffn_down q6_K, 2560 x 9216 | 1 / 8 / 16 | 38 / 42 / 42 | 57 / 96 / 180 |
| | 64 / 512 / 2048 | 95 / 308 / 917 | 125 / 399 / 1378 |
| ssm_inz q5_K, 12288 x 2560 | 1 / 8 / 16 | 48 / 50 / 51 | 65 / 150 / 280 |
| | 64 / 512 / 2048 | 117 / 325 / 1279 | 95 / 470 / 1802 |
| ssm_out q8_0, 2560 x 4096 | 1 / 8 / 16 | 26 / 29 / 30 | 28 / 25 / 26 |
| | 64 / 512 / 2048 | 45 / 137 / 408 | 66 / 157 / 560 |
| head q6_K, 248320 x 2560 | 1 / 8 | 829 / 896 | 902 / 2589 |

Radium's are faster nearly everywhere (upstream wins q8_0 at 8-16 rows and q5_K at 64). Upstream's
decode kernel keeps a row's bits the same at every row count; radium's do not (see "A property to
know").

## GGUF served by radium

The same files llama.cpp runs (Unsloth's Q4_K_M, IQ4_XS and UD-Q4_K_XL), their quantised values
untouched: `gguf_to_fork.py` moves a file to radium's conventions (names, the delta net's
value-head order, A_log; 426 of 426 tensors equal to their source under the map, for each file),
`rad-convert` wraps it with every block weight as its exact planes, and libr4d's `gemm_nt_gguf` /
`embed_lookup_gguf` rows (branch `qbench`) read llama.cpp's own block layout: q4_K, q5_K, q6_K,
q8_0 and iq4_xs. Design and the list of what the adapter changes: [GGUF.md](GGUF.md).

| Unsloth file | KL, radium | KL, llama.cpp | decode x1 | x8 a stream | prefill 2048 |
|---|---|---|---|---|---|
| UD-Q4_K_XL (5.52 bpw) | 0.0153 | 0.0156 | 146.8 (llama-server 123.3) | 117.7 (54.2) | 10,395 (5,064) |
| Q4_K_M (5.19 bpw) | 0.0197 | 0.0199 | 152.5 (127.3) | 119.8 (52.6) | 10,266 (4,965) |
| IQ4_XS (4.69 bpw) | 0.0298 | 0.0297 | 169.0 (134.3) | 127.0 (62.7) | 10,702 (5,788) |

- **Quality is llama.cpp's** on all three (radium's 1 to 2 rows and 3 to 64 rows kernels are
  exact to 1e-6 of ggml's dequantisation; prefill rounds the dequantised weight to bf16).
- **Against llama-server on the same file**: decode 1.2 to 1.26x at one stream, 2.0 to 2.3x a
  stream at eight, prefill 1.85 to 2.1x at 2048 tokens.
- **Against radium's own formats**: IQ4_XS is at 93% of IQR-V4's decode at one stream (169.0
  against 181.8) and 62% of its prefill at 2048 (10,702 against 17,250); Q4_K_M at 84% and 60%.

**Decode checked end to end** (`check_decode.sh`; the KL mode only runs prefill): greedy, 96 tokens,
radium against llama-server on Q4_K_M. Two of three prompts give character-identical text. The
third forks at its third token, a near-tie (" the invention of the Newcomen..." against " the
Newcomen engine..."): radium at one stream takes one branch, llama-server the other, and of the
same prompt on eight concurrent radium streams five take the first and three the second.

**A property to know**: the result depends on the row band a step runs in. One to 64 rows use the
exact codes (1e-6 of ggml's dequantisation, but the 1-2 row and 3-64 row kernels sum in different
orders); above 64 rows the weights are rounded to bf16 (2e-3). So a near-tie can fall either way
with batch composition, as it does in llama.cpp. Radium's bf16 GEMMs promise byte identity
across row counts; these kernels do not.

Where the remaining gap is (measured, `kernels/bench_gguf.cpp`, `profile_ops.sh`):

- *Decode* is at parity with radium's own kernels per byte: the q4_K / q5_K / q6_K GEMMs stream
  at 450-630 GB/s (the card's ceiling is about 600; a 212 MB q4_K stream does 609). What is left is
  the file: its Q6_K head is 521 MB, 0.83 ms of a 6.6 ms step (IQR-V4's 4.5-bit head: 0.65 ms); its
  delta-net input projection is Q5_K and half its down projections Q6_K; and the gate stage is not
  fused into gate_up (0.2 ms).
- *Prefill* is bound by the matrix op. K-quants carry a scale and a min for every 32 weights, which
  rules out the 8-bit WMMAs radium's formats use (fp8 / int8: 8 clocks an instruction, 330
  TFLOP/s sustained): rescaling an integer accumulator every two WMMA steps costs more than the
  WMMAs. The weights are decoded to bf16 and take the bf16 WMMA (16 clocks, 170 TFLOP/s sustained);
  the kernel does 100-105 at 2048 rows, 117 with the decode removed.

Kernels (all in `libr4d/r4d_gemm_gguf.hip`):

| rows | kernel | how |
|---|---|---|
| 1-2 | dot2 GEMV | codes exactly as bf16(128+v) by one `v_perm`, `v_dot2_f32_bf16` against x and against ones; 1e-6 of ggml's dequantisation |
| 3-64 | skinny WMMA | the same exact codes as the B fragment, the scale applied per scale group to its own accumulator, a second WMMA against ones for the sum of x; 5e-7 |
| 65+ | tiled WMMA | weight tile decoded to bf16 into LDS a step ahead, 128 x 128 blocks or 256 x 128 blocks of 4 x 4 tiles; 2e-3 (bf16-rounded weights, as before) |

All five types take all three kernels. q8_0 and iq4_xs carry the code itself as bf16 (no offset,
no second op); iq4_xs's level table is read by `v_perm`. The first-cut lane-per-group GEMV remains
only for a K that is not a multiple of 256.


## Findings so far

- **Radium's 27B recipes are the wrong shape for a small model.** A 248,320-token vocabulary at
  hidden 2560 is 636 M weights, 15% of the 4B. The 27B recipes keep the embedding in bf16 and store
  a separate fp8 head, so the "4-bit" containers are 7.2–7.5 bits/weight and still lose to Q4_K_M
  at 5.19. Compact vocabulary edges are needed before the trunk formats can be compared at equal
  size.
- **Uncalibrated FP4 is far behind calibrated GGUF quants**: M2XFP4 2.6x Q4_K_M's KL, MXFP4 4.5x.

## Radium defects found (fixed on branch `qbench` unless noted)

1. **A partly-resolved optional op stopped the engine** (`core`, commit 2f8bc53f). The gated
   gate_up fold at MXFP4 has no kernel for 9..16 rows at K < 2688 (Qwen3.5-4B's K is 2560). The
   plugin's fallback to 1..8 rows worked, but the unresolved declaration still counted as a fatal
   hole, and once skipped, the planner read its weights as host-only and put whole layers in the
   container's mapping.
2. **The bf16 trunk's calibration files are unreadable by libquant** (open). `--calib-corpus` on
   qwen35_bf16 writes one safetensors file per input (`hessian_upper`); libquant's GPTQ reads only
   RADGRAM2 `gram.r<rank>.<stem>.bin`. Nothing bridges them, so every calibrated recipe silently
   rounds to nearest. Bridged here by `calib_to_gram.py`.
3. **Recipe portability**: the 4B checkpoint stores the delta net's A_log, dt bias and gated norm in
   bf16 where the plugin declares f32 (needs casts the 27B recipes lack); IQR trellis runs of 1024
   rows do not divide a 2560-wide output (512 used); `tools/vhead.py` required an untied head
   (patched to use the tied embedding).
