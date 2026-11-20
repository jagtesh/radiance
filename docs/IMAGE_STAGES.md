# Staged resolution and local decode for large Krea 2 pictures

Measured 2026-11-20 on this machine (one Radeon AI PRO R9700, 32 GB), `krea2` with no LoRA,
8 steps, one engine started by hand with the manager stopped. Pictures and per-run JSON are in
`results/staged-resolution/`.

## What it does

A 2048×2048 picture is 16 384 image tokens a step. The opening steps only settle the
composition, so they can run on a smaller canvas:

1. The opening steps run at a smaller size (512×512 is 1 024 tokens).
2. At a boundary the driver reads the sampler's clean estimate, resizes it in latent space
   (bicubic) and puts it back on the flow interpolation at the next step's sigma with fresh
   noise: `x = (1 − σ)·resize(x0) + σ·noise` (`core/gen/latent_stage.h`).
3. The remaining steps run at the next size, and so on up to the request's own.

Resizing the noisy latent instead of the clean estimate leaves it under-noised and does not work.
Adding more noise than the schedule's sigma (so the model "has more to do") destroys the picture
once it is repeated over several boundaries.

## Using it

- A request: `"stages": [{"scale": 0.25, "steps": 1}, {"size": "1024x1024", "steps": 2}]`. The
  listed steps run on those canvases in order, the rest at the request's size. `"stages": []`
  turns a default plan off for that request.
- A model: `image-gen-stages = SCALE:PERCENT[,...]` in its `[model:NAME]` section, applied to
  requests of at least `image-gen-stages-min-pixels` (default 4 194 304, 2048×2048) that name no
  stages. Each entry ends at its cumulative share of the steps, so the plan holds at any step
  count. `krea2` runs `0.25:12.5,0.375:12.5,0.5:12.5,0.75:12.5`: at 8 steps, 512, 768, 1024, 1536,
  then four steps at 2048.
- Krea text to image with flow Euler only: one image, no mask, no references, no variations, no
  sampler switch. A default plan is skipped for requests it cannot serve; an explicit `stages`
  on one is refused.
- Previews are decoded at the request's size, so a staged request shows only those that fall in
  its full-size steps.
- A staged picture starts from small-canvas noise: the same seed gives a different picture from
  the unstaged one.

## Step cost

| Size | One step | 8 steps |
| --- | --- | --- |
| 512 | 0.17 s | 1.4 s |
| 768 | 0.40 s | 3.2 s |
| 1024 | 0.66 s | 5.3 s |
| 1280 | 1.13 s | 9.1 s |
| 1536 | 1.77 s | 14.1 s |
| 1792 | 2.68 s | 21.4 s |
| 2048 | 4.04 s | 32.3 s |

A full-size step costs as much as 23 steps at 512, so a plan's time is close to 4 s for each
full-size step it keeps.

## What was tried (2048×2048, five prompts)

| Plan (size of each step) | Denoise | Result |
| --- | --- | --- |
| 2048 ×8 (unstaged) | 32.3 s | reference |
| 512 ×3, 2048 ×5 | 20.7 s | as detailed as the reference |
| 512, 768, 1024, 2048 ×5 | 21.4 s | as detailed as the reference |
| **512, 768, 1024, 1536, 2048 ×4** | **19.1 s** | as detailed as the reference; the default |
| 512, 640, 832, 1088, 1440, 2048 ×3 | 15.3 s | slightly less crisp, spindly detail on one prompt |
| 512 ×2, 1024 ×2, 1536 ×2, 2048 ×2 | 13.3 s | clean but visibly softer at full zoom |
| 512 → 2048 in eight geometric steps | 9.8 s | soft, grainy streaks in fine texture |
| 512 ×4, 1024 ×2, 1536, 2048 | 7.8 s | soft, hatching in foliage |
| 512 ×5, 2048 ×3 and 512 ×6, 2048 ×2 | 13.0 s, 9.1 s | cross-hatching over the whole picture on some prompts |

Findings:

- Fine detail is made by the full-size steps. Four of eight is where the picture stops being
  told apart from the unstaged one at full zoom; two gives a clean picture at about the detail
  of a good upscale.
- A jump is safe while there is a lot of noise left. 512 → 2048 before the fourth step is clean;
  the same 4× jump with three or fewer steps left hatches. Late in the schedule a step may at
  most double the size, which is why a gradual ramp beats one late jump.
- The pace that works is early and steep, then flat: rise through the first half, hold the full
  size for the second. A ramp that reaches the full size only at the last step is the cheapest
  and the worst.
- The starting size (512, 768 or 1024) changes the composition the seed gives, not the quality:
  all three were clean. 512 is the cheapest, so the default starts there.

## Local decode

`image-decode = local` in a Krea model's section decodes text-to-image pictures on the card
instead of at the image-aux-config's VAE service. The container must carry the decoder:

```sh
scripts/add-vae-decoder.py models/krea2/krea2-edit-vae.rad \
    --vae models/vae-upscale2x/Wan2.1_VAE_upscale2x_imageonly_real_v1.safetensors
```

appends it in place (`build/bin/rad-add`; stop the worker first, `<file>.pre-append` keeps the
old header). `krea2` uses a copy of `krea2-edit.rad` with the Wan 2.1 upscale2x decoder, the same
weights the Mac serves (sha256 `2413554b…`), so pictures still come back at twice the request's
size. The same seed decoded both ways differs by JPEG noise only (45 dB PSNR).

| Size (picture out) | Mac decode | Local decode |
| --- | --- | --- |
| 1024 (2048²) | about 2 s | 0.12 s |
| 2048 (4096²) | about 9 s | 0.64 s |

Memory: the decoder's weights are 48 MiB. Its activations live in the image arena, which a
decode and a denoising step never use at the same time, and its buffers are declared for the
largest picture each arena level can hold. Every level's transients are unchanged (1.56 GiB at
the smallest, 3.87 GiB at 2048×2048); the fixed region grows from 4.27 to 4.31 GiB. The 2× head's
12 channels leave the card as bytes and are dealt out to pixels on the host, so nothing of the
doubled size is held in VRAM.

Identity edits, Kroma enhancement and every other model still decode at the Mac.
`image-decode = remote` (the default) and the old `model =` line are the rollback.

## Whole request, 2048×2048, warm

| Setup | Time |
| --- | --- |
| Before: unstaged, Mac decode | 43.3 s |
| Unstaged, local decode | 34.7 s |
| Staged (default plan), Mac decode | 30.0 s |
| Staged (default plan), local decode | 21.4 s |
| Staged 512 ×2, 1024 ×2, 1536 ×2, 2048 ×2, local decode | 16.0 s |

## Not done

- Other models (`kroma`, `qwen-image`), non-square sizes, and LoRA stacks were not part of the
  comparison. The plan is per model and off unless its section sets it.
- Step-to-step feature caching (TeaCache and relatives) was left out: it needs neighbouring steps
  to be alike, and an 8-step distilled model's are not. It remains the candidate for
  `qwen-image`'s 25 steps.

`scripts/staged-resolution.py` is the prototype harness (it drives the worker's experiment
advances and resizes in Python); `scripts/staged-resolution.py time` re-measures the step costs.
