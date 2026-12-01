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
- Adapters on this container run on the exact ops; the fast LoRA kernels fit only MXFP4.
- Attention scores stay bf16: upstream's Krea 2 does the same (its int8 scores are Qwen-Image's,
  at one query head a KV head; Krea 2 has four).
- The conversion's rounding quantiser has no GPU path (nor upstream's); it took 9.5 minutes on
  the CPU.
