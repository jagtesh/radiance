# Krea 2 on rotated int8 (IQ8R, 256-group), 2026-11-30

`models/krea2/krea2-edit-iq8r256.rad` (14.06 GB), converted from Comfy-Org/Krea-2's
`krea2_turbo_bf16.safetensors` with `data/recipes/krea-2-turbo-comfy-iq8r256.recipe` (staging and
commands in docs/GUIDE.md), against the served MXFP4 container `krea2-edit-vae1x.rad` (8.23 GB).
One engine by hand, the card otherwise idle, 1024x1024, 8 steps, seed 7, the second request of
each kind.

| | MXFP4 (served) | IQ8R-256 |
|---|---|---|
| denoise, no LoRA | 5.38 s | 6.00 s |
| denoise, openkrea2 at 0.9 (plain LoRA) | 6.97 s | 8.01 s |
| VRAM with the engine up, idle | 13.6 GiB | 18.9 GiB |

`grid.png`: MXFP4 left, IQ8R-256 right; no LoRA above, openkrea2 below. Both are sound pictures of
the same composition with different detail (19.9 and 17.0 dB apart); neither was compared with the
bf16 model, so which is closer to it is not measured.

- LoRA on rotated weights works for plain LoRA: the adapter's A is rotated once at load.
- The stacks' `realism` adapter (a full LoKr) loads since `e3fd7fc2`: four of its 256 modules
  have a W2 factor 1728 columns wide, which the 128-column rotation blocks do not tile; two such
  blocks together (3456 columns) do, so those modules run as half as many shrinks against a
  factor twice as wide and tall. The served default stack (openkrea2 0.9 + realism 0.9):
  **19.7 s denoise against the MXFP4 container's 9.4 s**; `grid-default-stack.png` (MXFP4 left)
  shows the stack's effect in both. All 288 full-factor sites and all 256 low-rank ones take
  the exact ops here; MXFP4 takes `krea2_lora_gemm` and `krea2_lokr_mx`. VRAM with the stack
  was not read on this run.
- Adapters on this container ran on the exact ops when this was written; the fast paths now fit
  it too (below, 2026-12-01).
- Attention scores stay bf16: upstream's Krea 2 does the same (its int8 scores are Qwen-Image's,
  at one query head a KV head; Krea 2 has four).
- The conversion's rounding quantiser has no GPU path (nor upstream's); it took 9.5 minutes on
  the CPU.

## Where the stack's time goes (`--profile-ops`, default stack, device time a DiT block a step)

| | MXFP4 | IQ8R-256 |
|---|---|---|
| the block's own GEMMs | 21.6 ms (`gemm_nt_q` mxfp4a8, the LoRA and LoKr fast paths' GEMMs included) | 18.0 ms (`gemm_nt_q` i8a8h) |
| LoKr factor multiply | inside the row above, plus `gemm_nt` bf16 3.5 ms | **43.3 ms** (`lora_shrink_offset` i8, about 500 launches) |
| `lokr_mix` | 6.0 ms | 6.0 ms |
| LoRA shrink and expand | inside the first row | 8.3 ms (`lora_shrink` i8, `lora_expand_mm`) |
| attention | 4.2 ms | 3.8 ms |
| everything | 41.6 ms | 82 ms |

The int8 base model is not the slow part: its GEMMs take less device time than MXFP4's. Over half
of the int8 step is one op, the full LoKr's W2 multiply on the exact path: the same 4096 x 1536
product MXFP4 does as one tuned GEMM launch a K slice (W2 stored as MXFP4, `krea2_lokr_mx`) is
issued here as about eight times as many launches of the generic shrink.

## The fast adapter paths on the int8 container (2026-12-01)

`krea2_lora_gemm` and the full LoKr's fast path now run on rotated int8 sites through the layer's
own int8 GEMM rows (`gemm_nt_q` i8a8h): the LoRA's A and the LoKr's W2, in the weight's Hadamard
basis, are encoded to int8 at the weight's grid when the stack loads (`krea2_lokr_i8`,
core/lora/int8.h). Same setup as above, default stack, second request:

| | MXFP4 | IQ8R-256 before | IQ8R-256 now |
|---|---|---|---|
| denoise, no LoRA | | 5.97 s | 5.97 s (byte-identical picture) |
| denoise, default stack | 9.38 s (byte-identical picture) | 19.76 s | 10.17 s |
| default stack with `--lora-fast off` | 26.6 s | 19.76 s | 19.76 s (byte-identical to before) |
| fast against exact picture, PSNR | 25.7 dB | | 31.5 dB |

Log: 150 of 167 LoRA weights take the int8 shrink and 256 of 288 LoKr sites `krea2_lokr_i8`
(W2 as int8: 813 MiB a slot, against 1.52 GiB bf16 for all 288 before); the other 17 and 32 are
bf16 GEMMs, kept exact. Device time a DiT block a step (`--profile-ops`, all ops of the step over
28 blocks): 45.9 ms, of which `gemm_nt_q` i8a8h 26.9 ms (19.9 the base, 7.0 the adapters, 55
launches), `lokr_mix` 6.1, `gemm_nt` bf16 3.6 and `add` 2.7 (the low-rank expand and its add),
attention 4.3; no `lora_shrink_offset` remains. On the host (tests/lora_int8_test.cpp, libref)
int8 W2 or A holds 4 to 5e-5 of the matrix's energy as error, and the adapter's delta is within
0.7 to 0.9% (relative rms) of the exact path's.

## Against the bf16 model (2026-12-01)

`site/` is the comparison page (published as an artifact): five prompts, 1024x1024, 8 steps, one
seed each; bf16 reference, MXFP4 and IQ8R-256 without adapters, and MXFP4 against IQ8R-256 with
the default stack. The bf16 container (`krea-2-bf16.recipe`, 23.9 GiB) fits the card only with
generate-only modes, a 1024x1024 arena and no adapter pools, so the stack has no bf16 reference.

PSNR against the bf16 picture, no adapters (dB): lighthouse 20.7 MXFP4 / 24.6 IQ8R, fisherman
20.4 / 29.2, cafe 14.9 / 17.7, sign 17.1 / 29.3, market 16.4 / 23.9; mean 17.9 / 24.9. With the
stack, MXFP4 against IQ8R: 18.1, 20.3, 14.2, 16.2, 15.2.
