# MOSS-Image-SFT in four formats (2026-12-01)

The smallest image generator served here, as M2XFP4 (served), IQ4R-L (IQR-V4), IQ8R-256 and bf16.
One plugin (`arch/mossimage`) serves all four; the container's encoding selects the path. One
engine by hand from the test build, the card otherwise idle, 1024x1024, 50 guided steps, the
second request. Measured by the conversion run; the PSNRs were recomputed from the pictures.

| format | container | VRAM, engine idle | denoise | mean PSNR against bf16 |
|---|---|---|---|---|
| M2XFP4 (served) | 3.34 GB | 4.55 GB | 34.0 s | 12.0 dB |
| IQ4R-L, calibrated | 3.51 GB | 4.51 GB | 34.9 s | 18.7 dB |
| IQ8R-256 | 5.44 GB | 6.40 GB | 35.6 s | 22.5 dB |
| bf16 | 10.17 GB | 11.09 GB | 53.1 s | reference |

PSNR by prompt (lighthouse, fisherman, cafe, sign, market), dB: M2XFP4 11.0 10.6 12.4 12.7 13.5;
IQ4R-L 17.4 20.7 15.0 22.0 18.4; IQ8R 27.9 12.1 23.8 25.3 23.4. On the fisherman portrait IQ8R
drops the raincoat's hood, as M2XFP4 does, where IQ4R-L keeps bf16's composition.

How each was made (containers in `models/moss-image-sft/`):
- bf16: `rad-convert`, no recipe.
- IQ8R-256: `data/recipes/moss-image-sft-iq8r256.recipe`, round to nearest with a scale search, no
  calibration; on the host, 3 min 44 s (no GPU path for this quantiser).
- IQ4R-L: `data/recipes/moss-image-sft-iq4r-l.recipe`, GPTQ with the computed 2^16-state trellis
  against Grams recorded from the bf16 model (`RADIANCE_CALIB_DIR`; six prompts other than the
  test five, 50 steps, both guidance entries, 2.2M rows; 14.9 GiB of Grams, all finite), on the
  GPU, 15 min. About 4.76 bits a weight: q|k|v at 4 bits, the rest at 5; the widths follow the
  text model's recipe and were not tuned here. `dit.blk.0.ffn_down` needed damping 0.05 (its Gram
  has an eigenvalue of -166 against a 1% damping of 76).
- `moss-image-sft-iq4r-l-nocalib.rad`: the same encoding fitted without calibration; no pictures
  were made from it.

`img/` holds the 20 PNGs (not in git); `site/` is the comparison page.

Open: `rad-convert` crashes on a trellis rule with `tcq_order=1` and no `calib=`
(libquant/lq_registry.cpp:169); the f32 Gram can go indefinite on wide inputs; which kernel row
serves the IQR weights at these heights was inferred (`gemm_iqr_tiled`), not profiled; one seed a
prompt.
