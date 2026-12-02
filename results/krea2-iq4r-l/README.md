# Krea 2 Turbo at IQ4R-L (IQR-V4), against MXFP4, IQ8R-256 and bf16 (2026-12-01)

`models/krea2/krea2-edit-iq4r-l.rad`: the DiT's 28 blocks and the text fusion's two layer-wise
blocks as IQR-V4 (a computed 2^16-state trellis fitted by GPTQ against Grams recorded from the bf16
model), read at i8a8h over rotated int8 activations by `arch/krea2`, with the served adapter stacks
on the int8 fast paths. One engine by hand from one build (branch `krea2-iq4r-l`), the card
otherwise idle, 1024x1024, 8 steps, a warm-up request of each kind first; the served
`radiance.conf` for the three quantised containers, a trimmed copy for bf16 (below).

| format | container | VRAM, engine up and idle | denoise, no adapters | denoise, default stack | mean PSNR against bf16 |
|---|---|---|---|---|---|
| MXFP4 (`krea2-edit-vae1x.rad`, served) | 8.23 GB | 14.83 GB | 5.42 s | 9.44 s | 17.9 dB |
| IQ4R-L (`krea2-edit-iq4r-l.rad`) | 9.22 GB | 15.87 GB | 5.94 s | 10.24 s | 22.0 dB |
| IQ8R-256 (`krea2-edit-iq8r256.rad`) | 14.06 GB | 20.65 GB | 6.09 s | 10.24 s | 25.0 dB |
| bf16 (temporary, deleted) | 25.69 GB | 26.76 GB (trimmed config) | 9.57 s | -- | reference |

Container sizes include the appended VAE decoder (48 MiB). VRAM is the card's `mem_info_vram_used`
with the engine up and idle (0.06 GB before it started): for the quantised containers that includes
the served config's 2.88 GiB adapter slot (`max-loras 1`, rank 320) and the 4 MP arena; the bf16
engine ran with no adapter pool and a 1 MP arena, so its figure is not comparable. Denoise is the
mean of the five prompts' `denoise_ms` (each within 0.1 s of the mean). The default stack is
`lora.conf` `[krea2:default]`, openkrea2 0.9 (LoRA, rank 32) + realism 0.9 (full LoKr).

**IQ4R-L is closer to the bf16 model than MXFP4 on every one of the five prompts** (+4.1 dB mean),
at 0.99 GB more container and 1.04 GB more VRAM, 0.52 s (10%) slower without adapters and 0.80 s
(8%) slower with the default stack. IQ8R-256 is closer still (+3.0 dB over IQ4R-L) at 4.84 GB more
container and the same stack time.

## Per prompt

PSNR (dB) of each picture without adapters against bf16's (prompt, seed):

| prompt | seed | MXFP4 | IQ4R-L | IQ8R-256 |
|---|---|---|---|---|
| lighthouse | 7 | 20.7 | 24.5 | 24.6 |
| fisherman | 11 | 20.4 | 24.5 | 29.2 |
| cafe | 23 | 14.9 | 18.5 | 17.7 |
| sign | 31 | 17.1 | 22.8 | 29.3 |
| market | 42 | 16.4 | 19.6 | 23.9 |
| mean | | 17.9 | 22.0 | 25.0 |

With the default stack there is no bf16 reference (the bf16 model does not fit with an adapter
pool); pairwise PSNR (dB):

| prompt | MXFP4 vs IQ4R-L | MXFP4 vs IQ8R | IQ4R-L vs IQ8R |
|---|---|---|---|
| lighthouse | 17.5 | 18.1 | 24.8 |
| fisherman | 19.9 | 20.3 | 27.5 |
| cafe | 13.7 | 14.2 | 16.2 |
| sign | 15.7 | 16.2 | 20.9 |
| market | 15.7 | 15.2 | 17.0 |
| mean | 16.5 | 16.8 | 21.3 |

With the stack IQ4R-L stays near IQ8R (21.3 dB) and both stay as far from MXFP4 as they are
without it. Every picture is sound; all four render "FRESH BREAD DAILY" legibly. The MXFP4 and IQ8R
pictures and PSNRs reproduce `results/krea2-iq8r` (same numbers to 0.1 dB) from this build as PNG.
`img/` (not in git) holds the 35 pictures, `<format>-<tag>-<kind>.png`, and the identity edit
`iq4rl-fisherman-edit.png`.

## How the container was made

1. bf16 source: Comfy-Org/Krea-2 `diffusion_models/krea2_turbo_bf16.safetensors` at
   1171f4dc (SHA256 78bbf8f4...ffb3, checked), staged with `tools/stage_krea2_quark.py
   krea2-turbo-bf16`, converted with `data/recipes/krea-2-bf16.recipe` (host, 69 s) and the VAE
   decoder appended.
2. Calibration (`arch/krea2`'s taps, commit 3d2d360d): the bf16 container served with
   `RADIANCE_CALIB_DIR`, a copy of `radiance.conf` whose `[model:krea2]` serves `generate` only,
   `image-gen-max-pixels 1048576`, `max-loras 0`, no adapter keys (27.6 GB on the card). No
   adapters, 1024x1024, 8 steps, twelve prompts other than the test five (a picnic group, a bilingual
   street sign and chalkboard, an alpine valley, a living room, a stadium crowd, a portrait, a
   bookshop, a Tokyo platform, a desert road, a chef plating, a grandfather and granddaughter, a
   neon diner), 36 to 79 words each. Every linear's bf16 input Gram summed over every step's text
   and image rows: 395,380 DiT rows (`RADIANCE_CALIB_TOKENS=393216`); the layer-wise fusion blocks
   over the conditioning passes, 9,492 rows (12 taps a token). The 28 blocks' Grams are 43 GB, so the
   taps sum on the host (a transient card scratch copied back each pass, packed upper triangles)
   and ran in two passes over the twelve prompts, blocks 0-13 with the fusion and 14-27
   (`RADIANCE_CALIB_LAYERS`), about 6.5 min each (32.5 s a picture against 9.5 s untapped). 150
   files, 45 GB (the attention gate's is q|k|v's input under its own name); every one finite and
   exactly symmetric.
3. Conversion: `data/recipes/krea-2-turbo-comfy-iq4r-l.recipe` with `rad-convert --gpus 0`, on the
   card, 31 min. q|k|v at 4 bits, the gate, attention output and feed-forward at 5 (about 4.87 bits
   a quantised weight by widths, scales excluded); one f32 scale a row, the attention output a bf16
   scale per [1 x 128]; trellis runs 512 for q|k|v (1024 would cross the DiT's 1536-row k and v
   parts) and 256 for the fusion's gate|up (each half 6912 rows). The fusion's 6912-column down
   projection needs nothing special here: every IQR layout reads its activation at 128, the group
   IQ8R-256 kept it at. **No damping exception**: all 150 Grams factored on the card at 1%.
   Relative weight error (Frobenius): 0.04-0.06 for the 5-bit linears, 0.09-0.10 for 4-bit q|k|v,
   and one outlier, `dit.blk.27.ffn_down` at 0.72. Its input is extremely anisotropic (diagonal
   1.9e3 to 2.5e11, five channels 77% of the energy). Refitting it alone at 10% damping
   (`--reuse`) gave 0.66 and the same pictures (mean 22.02 dB against 21.99), so the 1% fit was kept.

## What serves it

The plugin needed no new path: it already read the narrower rotated forms through LinearFP8
(`linear_is_wnh`), and every IQR linear is `gemm_nt_q` at i8a8h, group 128, over the activations its
producers write (`rms_mod_had_quant_i8g`, `gate_had_quant_i8g`, `gated_had_quant_i8g`,
`had_quant_act_i8g`). The resolved rows, read from the engine's `/graph`: every DiT and fusion IQR
weight is **`gemm_iqr_tiled`** at M > 64 (all denoising passes, 4,096 image + text rows) and
`gemm_iqr_nt_m64` at M <= 64.

Profile (`--profile-ops`, two requests without adapters and two with the stack, 32 steps; the
profile adds synchronisations): the base IQR GEMMs take 19.4 ms of device time a DiT block a step
(IQ8R-256's base: 19.9 ms): `ffn_gate_up` 8.72 ms a call (N 32768, K 6144), `ffn_down` 4.92 ms,
`attn_qkv` 2.32 ms, `attn_output` 1.85 ms, `attn_gate` 1.56 ms. With the stack the adapters add, a
block a step, 7.6 ms of `gemm_nt_q` i8a8h on the plain int8 rows, 6.2 ms `lokr_mix`, 3.6 ms bf16
`gemm_nt` and 2.7 ms `add` (the low-rank expand and its add): the int8 container's breakdown (7.0,
6.1, 3.6, 2.7). Attention 4.5 ms.

## Adapters

At an IQR site the base weight is trellis-coded, so an adapter's matrix cannot take "the weight's
grid" as at the int8 container. `lora::i8_form` (commit 52ea5d3a) gives it plain rotated int8
instead, codes in -127..127 with a bf16 scale per (row, 128), the LoRA's A and the full LoKr's W2
in the weight's fwht128 basis encoded once when the stack loads; they run through the site's GEMM
declared again (`gemm_nt_q` i8a8h, group 128), which resolves to the plain int8 rows
(`gemm_i8a8_tiled`, `gemm_i8a8_nt_m16`) over the site's own int8 activation. `krea2_lokr_i8` also
takes the next multiple of the smallest G when no row serves G C rows: at the 128 grid the fusion's
1728-row W2 at G 1, which the 128-row tile does not cut, runs at G 2. Sites at the int8 grids keep
their weight's own encoding and MXFP4 sites are untouched: from this build MXFP4 logs 252 LoKr sites
on `krea2_lokr_mx` and 36 exact, IQ8R-256 256 on `krea2_lokr_i8` (812.81 MiB) and 32 exact, as
before, and both reproduce their earlier pictures' PSNRs.

On IQ4R-L: 150 of 167 LoRA weights take the int8 shrink and 256 of 288 LoKr sites
`krea2_lokr_i8` (W2 as int8, 795 MiB a slot); the other 17 and 32 are the refiner blocks' bf16
GEMMs, kept exact, as on IQ8R. Default stack: **10.24 s, against 20.11 s with `--lora-fast off`**
(the exact path, every adapter op on the reference ops) and MXFP4's 9.44 s.

Fast against exact pictures (PSNR, dB): lighthouse 31.9, fisherman 33.8, cafe 20.5, sign 20.5,
market 23.7. The three low ones keep the composition and differ in placement and detail (the cafe's
table and the woman shift a little), the sampler amplifying a small difference on the prompts where
the quantised formats also stray most from bf16. On the host (`tests/lora_int8_test.cpp`, libref)
the int8 A or W2 holds 4.2e-5 of the matrix's energy as error at the 128 grid, and the adapter's
delta is within 0.68 to 0.72% (relative rms) of the exact path's, including the identity edit's
rank 256 over the 6144-wide q|k|v and the fusion's W2 at G 2.

## Identity edit

One identity edit on IQ4R-L (`POST /v1/images/edits`, `"mode": "identity_edit"`, as `routes.toml`
`[krea2-edit]` sets it), source `iq4rl-fisherman-none.png`, prompt "The same man standing on the
deck of a fishing boat at sea in heavy rain, holding a rope, grey waves behind him, photograph", seed
5: 840x1256, 8 steps, the edit stack (krea2_identity_edit_v2 1.0, rank 256, + openkrea2 0.9 +
realism 0.8), 19.9 s denoise. A sound picture: the same face, beard, hair and raincoat, restaged on
the boat in rain. It is the first identity edit run on a rotated container; it was not compared
with the same edit on MXFP4 or IQ8R.

## Unverified

- One seed a prompt, five prompts; PSNR only (no perceptual or human judgement beyond looking).
- The stack and the identity edit have no bf16 reference.
- The calibration set is twelve prompts at one size and no adapters; the fusion's Grams hold 9,492
  rows for K up to 6912 (1.4 K at the widest), thin for its 6912-wide down projection.
- Widths and trellis gains are the text model's pattern, not prices measured on this model.
- `dit.blk.27.ffn_down`'s 0.72 weight error: the pictures do not move when it is damped harder, but
  its output error against the Gram was not computed (no tool decodes the trellis on the host).
- Only one card (no tensor parallel); a trellis run crossing a column split at two ranks was not
  considered beyond choosing runs that keep each fused part whole.
- Edit stacks and generation at other sizes were not timed on IQ4R-L.

## Decision (2026-12-02)

Looking at the pictures, the owner judged IQ4R-L worse than MXFP4, against the PSNR ranking above.
Krea 2 serves MXFP4 again; the 8-bit container is the high-quality variant (`krea2-hq`, MCP
`quality: "high"`). PSNR against bf16 is not a quality measure for this model: it ranks how far a
picture drifted from one reference sample, not how good it looks.

The owner's objection is an artifact, not drift: IQ4R-L shows a grid-like pattern and less detail
than MXFP4. An earlier version of this note claimed extra energy at a 16-pixel lattice; that
measure followed picture content (bf16 scored as high on some prompts) and is withdrawn. Averaging
every 16-pixel tile finds no patch-locked pattern specific to any format (bf16 0.447, MXFP4 0.502,
IQ4R-L 0.493, IQ8R 0.463 grey levels). What does measure is detail by scale (band energy, median of
five prompts, no adapters; bf16 / MXFP4 / IQ4R-L / IQ8R): 8-16 px 8897 / 9400 / 8208 / 9038; 4-8 px
6044 / 6743 / 5698 / 6057; 2-4 px 4274 / 4257 / 4630 / 4288. IQ4R-L has 6 to 15% less texture than
MXFP4 at 4-16 px and about 8% more energy at the finest scale (11% with the adapter stack): a
pixel-scale speckle that reads as a screen. IQ8R matches bf16 at every scale. Cause not found: the
suspect on record is `dit.blk.27.ffn_down` (relative fit error 0.72 against 0.04 to 0.10
elsewhere); the single-layer test was not run (owner's call, 2026-12-02), and the IQ4R-L container
was deleted. Krea 2 serves MXFP4, with IQ8R as the high-quality variant.
